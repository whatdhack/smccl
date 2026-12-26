"""GPT training step with tensor and data parallelism on smccl.

A nanoGPT-style decoder in two forms:

    UnshardedGPT  the reference: an ordinary single-device model, without parallelism.
    TPGPT         the same model as W virtual ranks, every tensor rank-batched [W, ...]:
                  attention and MLP use Megatron's tensor parallelism (smccl.tp) inside
                  each TP communicator; embeddings (tied to the LM head) and LayerNorms
                  are replicated on every rank.

Per layer, TPGPT does 2 all-reduces in forward (after the attention projection
and after the MLP) and 2 in backward (into the QKV and first MLP layers), each
one group call over all TP communicators. DPGroup averages the gradients over
the data-parallel communicators after backward, one group call per bucket.

TP layout: attention heads are split across a TP communicator's ranks; each
rank's slice of the fused QKV layer holds q, k and v of its own heads.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import smccl
from smccl.tp import ColumnParallelLinear, RowParallelLinear


@dataclass
class GPTConfig:
    vocab: int = 256
    block: int = 128     # maximum sequence length
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512


# ----------------------------------------------------------------------------- reference


class _UnshardedBlock(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.n_embd
        self.n_head = c.n_head
        self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.q, self.k, self.v = torch.nn.Linear(d, d), torch.nn.Linear(d, d), torch.nn.Linear(d, d)
        self.proj = torch.nn.Linear(d, d)
        self.fc1, self.fc2 = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)

    def mlp(self, h):
        return self.fc2(F.gelu(self.fc1(h)))

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = (m(h).view(B, T, self.n_head, -1).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.mlp(self.ln2(x))


class UnshardedGPT(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wte = torch.nn.Embedding(c.vocab, c.n_embd)
        self.wpe = torch.nn.Embedding(c.block, c.n_embd)
        self.blocks = torch.nn.ModuleList(_UnshardedBlock(c) for _ in range(c.n_layer))
        self.ln_f = torch.nn.LayerNorm(c.n_embd)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.02)
            torch.nn.init.zeros_(m.bias)
        elif isinstance(m, torch.nn.Embedding):
            torch.nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe.weight[:T]
        for b in self.blocks:
            x = b(x)
        logits = self.ln_f(x) @ self.wte.weight.t()       # LM head tied to the token embedding
        # Cross-entropy in fp32 whatever the model's dtype (as Megatron with bf16).
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


# ----------------------------------------------------------------------------- rank-batched TP model


def _ln(x, w, b):
    """LayerNorm over the last dimension with per-rank affine parameters w, b [W, D]."""
    shape = (x.shape[0],) + (1,) * (x.dim() - 2) + (-1,)
    return F.layer_norm(x, x.shape[-1:]) * w.reshape(shape) + b.reshape(shape)


def _rep(*shape):
    return torch.nn.Parameter(torch.empty(*shape, device="cuda"))


class _TPBlock(torch.nn.Module):
    def __init__(self, c, tp, sequence_parallel=False, async_chunks=1):
        super().__init__()
        W, d, sp, k = tp.world, c.n_embd, sequence_parallel, async_chunks
        assert c.n_head % tp.size == 0, "heads must divide evenly over the TP ranks"
        self.tp, self.local_heads = tp, c.n_head // tp.size
        self.ln1_w, self.ln1_b, self.ln2_w, self.ln2_b = _rep(W, d), _rep(W, d), _rep(W, d), _rep(W, d)
        # rank t's qkv slice: q, k, v of heads t*local_heads ...
        self.qkv = ColumnParallelLinear(tp, d, 3 * d, sequence_parallel=sp, async_chunks=k)
        self.proj = RowParallelLinear(tp, d, d, sequence_parallel=sp, async_chunks=k)
        self.fc1 = ColumnParallelLinear(tp, d, 4 * d, sequence_parallel=sp, async_chunks=k)
        self.fc2 = RowParallelLinear(tp, 4 * d, d, sequence_parallel=sp, async_chunks=k)

    def mlp(self, h):
        return self.fc2(F.gelu(self.fc1(h)))

    def forward(self, x):
        """x [W, B, T, D], or [W, B, T/size, D] with sequence parallelism (the qkv layer gathers T)."""
        W, B = x.shape[:2]
        q, k, v = self.qkv(_ln(x, self.ln1_w, self.ln1_b)).chunk(3, dim=-1)        # each [W, B, T, D/t]
        T = q.shape[2]
        q, k, v = (t.reshape(W * B, T, self.local_heads, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)                # [W*B, heads/t, T, hd]
        a = a.transpose(1, 2).reshape(W, B, T, -1)
        x = x + self.proj(a)
        return x + self.mlp(_ln(x, self.ln2_w, self.ln2_b))

    def sp_params(self):
        """Parameters that see only this rank's tokens under sequence parallelism."""
        return [self.ln1_w, self.ln1_b, self.ln2_w, self.ln2_b, self.proj.bias, self.fc2.bias]


class TPGPT(torch.nn.Module):
    """forward(idx, targets), both [W, B, T], returns the loss of every rank, [W].

    Plain TP: every rank of a TP communicator computes its node's whole loss.

    sequence_parallel: between the TP regions every activation is split
    along T over the TP communicator, TP rank t holding tokens t*T/size ...
    Rank r's loss is its tokens' share of the node's loss (their cross-entropy
    summed, divided by B*T), so a node's loss is the sum over its TP ranks.
    Parameters applied to the token parts (embeddings, LayerNorms, the
    row-parallel biases) get only their part's gradient: call reduce_sp_grads()
    after backward to sum them over the TP communicator, as Megatron does.

    async_chunks > 1 (implies sequence_parallel): every TP layer's
    collective is split into that many chunks along the batch, run on the TP
    group's communication stream while the other chunks' matmuls run
    (smccl.tp, "async TP"). The batch per rank must divide by it.
    """

    def __init__(self, c, tp, sequence_parallel=False, async_chunks=1):
        super().__init__()
        self.c, self.tp, W = c, tp, tp.world
        self.sequence_parallel = sequence_parallel or async_chunks > 1
        self.wte, self.wpe = _rep(W, c.vocab, c.n_embd), _rep(W, c.block, c.n_embd)
        self.blocks = torch.nn.ModuleList(_TPBlock(c, tp, self.sequence_parallel, async_chunks)
                                          for _ in range(c.n_layer))
        self.lnf_w, self.lnf_b = _rep(W, c.n_embd), _rep(W, c.n_embd)

    def forward(self, idx, targets):
        W, B, T = idx.shape
        if self.sequence_parallel:
            assert T % self.tp.size == 0, f"sequence length {T} not divisible by TP size {self.tp.size}"
            ts = T // self.tp.size
            if getattr(self, "_tp_rank", None) is None:     # cached: no host-to-device copy per step (graphs)
                self._tp_rank = torch.tensor(self.tp.rank, device=idx.device).view(W, 1)
            start = self._tp_rank * ts
            pos = start + torch.arange(ts, device=idx.device)                       # [W, T/size]: this rank's tokens
            idx = idx.gather(2, pos.unsqueeze(1).expand(W, B, ts))
            targets = targets.gather(2, pos.unsqueeze(1).expand(W, B, ts))
            wpe = self.wpe[torch.arange(W, device=idx.device).view(W, 1), pos]      # [W, T/size, D]
        else:
            ts, wpe = T, self.wpe[:, :T]
        rows = torch.arange(W, device=idx.device).view(W, 1, 1)
        x = self.wte[rows, idx] + wpe.unsqueeze(1)                                 # [W, B, ts, D]
        for b in self.blocks:
            x = b(x)
        x = _ln(x, self.lnf_w, self.lnf_b)
        logits = torch.bmm(x.reshape(W, B * ts, -1), self.wte.transpose(1, 2))   # [W, B*ts, V]
        loss = F.cross_entropy(logits.float().reshape(W * B * ts, -1), targets.reshape(-1), reduction="none")
        return loss.view(W, B * ts).sum(1) / (B * T)

    def sp_params(self):
        """Parameters whose gradient must be summed over the TP communicator under sequence parallelism."""
        out = [self.wte, self.wpe, self.lnf_w, self.lnf_b]
        for b in self.blocks:
            out += b.sp_params()
        return [p for p in out if p is not None]

    @torch.no_grad()
    def reduce_sp_grads(self):
        """Sum the gradients of sp_params() over each TP communicator: one all-reduce (one group call)."""
        if not self.sequence_parallel or self.tp.size == 1:
            return 0
        W = self.tp.world
        params = [p for p in self.sp_params() if p.grad is not None]
        flat = torch.cat([p.grad.reshape(W, -1) for p in params], 1)
        out = self.tp.all_reduce(flat)
        off = 0
        for p in params:
            n = p[0].numel()
            p.grad.copy_(out[:, off:off + n].reshape(p.grad.shape))
            off += n
        return 1

    # --- conversion to and from the unsharded model

    def _qkv_unsharded(self, blk):
        """Unsharded QKV weight [3D, D] and bias in TP order: TP rank t's rows are q_t, k_t, v_t."""
        t = self.tp.size
        w = torch.cat([torch.cat([m.weight.chunk(t, 0)[i] for m in (blk.q, blk.k, blk.v)]) for i in range(t)])
        b = torch.cat([torch.cat([m.bias.chunk(t, 0)[i] for m in (blk.q, blk.k, blk.v)]) for i in range(t)])
        return w, b

    @torch.no_grad()
    def load_unsharded(self, unsharded):
        W = self.tp.world
        rep = lambda p, src: p.copy_(src.expand(W, *src.shape))  # noqa: E731
        rep(self.wte, unsharded.wte.weight)
        rep(self.wpe, unsharded.wpe.weight)
        rep(self.lnf_w, unsharded.ln_f.weight)
        rep(self.lnf_b, unsharded.ln_f.bias)
        for tb, db in zip(self.blocks, unsharded.blocks):
            rep(tb.ln1_w, db.ln1.weight), rep(tb.ln1_b, db.ln1.bias)
            rep(tb.ln2_w, db.ln2.weight), rep(tb.ln2_b, db.ln2.bias)
            tb.qkv.load_unsharded(*self._qkv_unsharded(db))
            tb.proj.load_unsharded(db.proj.weight, db.proj.bias)
            tb.fc1.load_unsharded(db.fc1.weight, db.fc1.bias)
            tb.fc2.load_unsharded(db.fc2.weight, db.fc2.bias)

    def pairs(self, unsharded, grad=False):
        """(name, rank-batched tensor [W, ...], function mapping the unsharded tensor to the [W, ...] layout).

        With grad=True the tensors are the gradients. Comparing x with layout(unsharded x)
        checks every rank, including the DP copies and the replicated parameters.
        """
        W, tp = self.tp.world, self.tp
        g = (lambda p: p.grad) if grad else (lambda p: p)  # noqa: E731
        rep = lambda t: t.expand(W, *t.shape)  # noqa: E731
        out = [("wte", g(self.wte), lambda d: rep(g(d.wte.weight))),
               ("wpe", g(self.wpe), lambda d: rep(g(d.wpe.weight))),
               ("ln_f.w", g(self.lnf_w), lambda d: rep(g(d.ln_f.weight))),
               ("ln_f.b", g(self.lnf_b), lambda d: rep(g(d.ln_f.bias)))]
        for i, tb in enumerate(self.blocks):
            def blk(d, i=i):
                return d.blocks[i]

            def qkv_w(d, blk=blk):
                b = blk(d)
                t = tp.size
                return torch.cat([torch.cat([g(m.weight).chunk(t, 0)[j] for m in (b.q, b.k, b.v)]) for j in range(t)])

            def qkv_b(d, blk=blk):
                b = blk(d)
                t = tp.size
                return torch.cat([torch.cat([g(m.bias).chunk(t, 0)[j] for m in (b.q, b.k, b.v)]) for j in range(t)])

            out += [(f"h{i}.ln1.w", g(tb.ln1_w), lambda d, blk=blk: rep(g(blk(d).ln1.weight))),
                    (f"h{i}.ln1.b", g(tb.ln1_b), lambda d, blk=blk: rep(g(blk(d).ln1.bias))),
                    (f"h{i}.ln2.w", g(tb.ln2_w), lambda d, blk=blk: rep(g(blk(d).ln2.weight))),
                    (f"h{i}.ln2.b", g(tb.ln2_b), lambda d, blk=blk: rep(g(blk(d).ln2.bias))),
                    (f"h{i}.qkv.w", g(tb.qkv.weight), lambda d, f=qkv_w: tp.shard(f(d), 0)),
                    (f"h{i}.qkv.b", g(tb.qkv.bias), lambda d, f=qkv_b: tp.shard(f(d), 0)),
                    (f"h{i}.proj.w", g(tb.proj.weight), lambda d, blk=blk: tp.shard(g(blk(d).proj.weight), 1)),
                    (f"h{i}.proj.b", g(tb.proj.bias), lambda d, blk=blk: rep(g(blk(d).proj.bias)))]
            out += [(f"h{i}.fc1.w", g(tb.fc1.weight), lambda d, blk=blk: tp.shard(g(blk(d).fc1.weight), 0)),
                    (f"h{i}.fc1.b", g(tb.fc1.bias), lambda d, blk=blk: tp.shard(g(blk(d).fc1.bias), 0)),
                    (f"h{i}.fc2.w", g(tb.fc2.weight), lambda d, blk=blk: tp.shard(g(blk(d).fc2.weight), 1)),
                    (f"h{i}.fc2.b", g(tb.fc2.bias), lambda d, blk=blk: rep(g(blk(d).fc2.bias)))]
        return out


# ----------------------------------------------------------------------------- bf16


class MainParams:
    """fp32 main parameters for a model kept in bf16, as Megatron's bf16 training.

    The model's parameters, activations and TP collectives are bf16. After
    backward, grads_to_main() gives every main parameter its model
    parameter's gradient in fp32; the optimizer steps the main parameters and
    to_model() rounds them back into the model. Reduce the gradients over DP
    either before (bf16, on model.parameters()) or after grads_to_main (fp32,
    on main).
    """

    def __init__(self, model):
        self.model_params = [p for p in model.parameters()]
        self.main = [torch.nn.Parameter(p.detach().float().clone()) for p in self.model_params]

    def grads_to_main(self):
        for m, p in zip(self.main, self.model_params):
            m.grad = None if p.grad is None else p.grad.float()

    @torch.no_grad()
    def to_model(self):
        for m, p in zip(self.main, self.model_params):
            p.copy_(m)

    def zero_grad(self):
        for p in self.model_params:
            p.grad = None
        for m in self.main:
            m.grad = None


def train_step(model, loss_fn, opt, dp=None, main=None, grad_reduce="fp32"):
    """One training step: loss_fn() -> loss (summed over ranks), backward, DP gradient average, optimizer.

    main: MainParams for a bf16 model (opt then holds main.main), else None.
    grad_reduce: with main, the DP all-reduce's dtype: "fp32" (main gradients)
    or "bf16" (the model's gradients, before conversion).
    """
    sp = getattr(model, "reduce_sp_grads", None)    # sequence parallelism: sum the token-part gradients over TP
    if main is None:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        if sp:
            sp()
        if dp is not None:
            dp.all_reduce_grads(model.parameters())
        opt.step()
        return loss
    main.zero_grad()
    loss = loss_fn()
    loss.backward()
    if sp:
        sp()
    if dp is not None and grad_reduce == "bf16":
        dp.all_reduce_grads(model.parameters())
    main.grads_to_main()
    if dp is not None and grad_reduce == "fp32":
        dp.all_reduce_grads(main.main)
    opt.step()
    main.to_model()
    return loss


def capture_step(model, dp, idx, targets, warmup=3):
    """Forward, backward, the SP gradient sum and the DP all-reduce of model's gradients as one CUDA graph.

    idx, targets: the graph's static inputs (copy each step's batch into them
    before replay). Returns (graph, loss): after graph.replay() every
    parameter's .grad holds the step's reduced gradient and loss its loss; run
    the optimizer eagerly afterwards and do not reset the gradients to None (the
    graph writes into them). The collectives must be capturable: process per
    rank (smccl.nccl) with SMCCL_CAPTURE_ARGS set; see csrc/comm.cu.
    """
    params = list(model.parameters())

    def fwd_bwd():
        loss = model(idx, targets).sum()
        loss.backward()
        model.reduce_sp_grads()
        if dp is not None:
            dp.all_reduce_grads(params)
        return loss

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                     # PyTorch: warm up on a side stream before capture
        for _ in range(warmup):
            for p in params:
                p.grad = None
            fwd_bwd()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for p in params:
        p.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        loss = fwd_bwd()
    torch.cuda.synchronize()
    return graph, loss


# ----------------------------------------------------------------------------- data parallelism


class DPGroup:
    """The data-parallel communicators of one split (e.g. one per localRank), covering every rank.

    all_reduce_grads averages the gradients of rank-batched parameters [W, ...]
    over each DP communicator, in buckets of about bucket_bytes per rank, one
    group call (one launch) per bucket.
    """

    def __init__(self, comm, comms, algo="ring", proto="simple", timeout_ms=20000):
        self.world = comm.root_n_ranks
        self.comms = list(comms)
        sizes = {c.n_ranks for c in self.comms}
        assert len(sizes) == 1
        self.size = sizes.pop()
        assert sum(c.n_ranks for c in self.comms) == self.world, "the DP communicators must cover every rank"
        self.algo, self.proto, self.timeout_ms = algo, proto, timeout_ms

    def buckets(self, params, bucket_bytes):
        out, cur, size = [], [], 0
        for p in params:
            n = p[0].numel() * p.element_size()
            if cur and size + n > bucket_bytes:
                out.append(cur)
                cur, size = [], 0
            cur.append(p)
            size += n
        if cur:
            out.append(cur)
        return out

    @torch.no_grad()
    def all_reduce_grads(self, params, bucket_bytes=4 << 20):
        W = self.world
        params = [p for p in params if p.grad is not None]
        launches = 0
        for b in self.buckets(params, bucket_bytes):
            flat = torch.cat([p.grad.reshape(W, -1) for p in b], 1)
            out = torch.empty_like(flat)
            self._all_reduce(flat, out)
            out /= self.size
            off = 0
            for p in b:
                n = p[0].numel()
                p.grad.copy_(out[:, off:off + n].reshape(p.grad.shape))
                off += n
            launches += 1
        return launches

    def _all_reduce(self, flat, out):
        """Sum of flat [W, n] over each DP communicator into out (one group call)."""
        smccl.all_reduce(self.comms, flat, out, algo=self.algo, proto=self.proto)

    def wait(self):
        smccl.wait(self.comms, self.timeout_ms)

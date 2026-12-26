"""Pipeline parallelism: the GPT split into stages that pass activations and
gradients through smccl's point-to-point (NCCL's sendrecv.h, smccl.Comm.send_recv).

    PPGPT(unsharded, pp, n_micro, schedule="interleaved", chunks=2)

Layout, as Megatron's virtual pipeline: the transformer blocks are cut into V = pp * chunks
contiguous virtual stages; virtual stage j is model chunk j // pp of rank j % pp, so each rank
holds `chunks` slices, round-robin. Virtual stage 0 also holds the token and position
embeddings, virtual stage V - 1 the final LayerNorm and its own copy of the token embedding
for the tied LM head. As in Megatron, the two copies stay equal because their gradients are
all-reduced between the first and last rank (the embedding group, a 2-rank communicator split
from the pipeline's) after backward; with one rank they are one parameter.

Schedules (rank_ops gives each rank's order of forward and backward steps):
    "interleaved"  Megatron's interleaved 1F1B (chunks >= 2, n_micro a multiple of pp):
                   warm-up of (pp - rank - 1) * 2 + (chunks - 1) * pp forwards, then one
                   forward and one backward alternately, then the remaining backwards; the
                   model chunk and microbatch of the k-th step follow Megatron's
                   get_model_chunk_id / microbatch order.
    "1f1b"         non-interleaved 1F1B (PipeDream-Flush, Megatron's default without virtual
                   stages): pp - rank - 1 warm-up forwards, then alternate, then cool down.
    "gpipe"        every forward, then every backward.

Execution: plan() turns the ranks' orders into rounds. In each round, every rank whose next
step has its input (an activation or gradient that arrived in an earlier round) runs that
step, one step per rank per round; then every activation and gradient produced in the round
moves in one send_recv call (one cooperative launch for all ranks, or one launch per rank in green mode). On real NCCL
(bench/pp_bench.py) each rank runs the same rounds with ncclSend/ncclRecv in one group call
per round, so both compute in the same order. RankExecutor holds one rank's state and is
shared by the two.

The loss is the mean over microbatches of each microbatch's mean token loss, which equals the
full batch's mean loss for equal microbatches.
"""
import copy

import torch
import torch.nn.functional as F

import smccl


def _layer_slices(n_layer, parts):
    """Blocks of each part: as even as possible, earlier parts get the extra ones."""
    base, extra = divmod(n_layer, parts)
    out, start = [], 0
    for s in range(parts):
        k = base + (1 if s < extra else 0)
        out.append(range(start, start + k))
        start += k
    return out


# ----------------------------------------------------------------------------- schedules


def rank_ops(schedule, pp, chunks, n_micro, rank):
    """Rank `rank`'s steps in order: ("f" or "b", model chunk, microbatch)."""
    M, v = n_micro, chunks
    if schedule == "gpipe":
        assert v == 1, "gpipe has one chunk per rank"
        return [("f", 0, m) for m in range(M)] + [("b", 0, m) for m in range(M)]
    if schedule == "1f1b":
        assert v == 1, "1f1b has one chunk per rank (interleaved for more)"
        w = min(pp - rank - 1, M)
        ops = [("f", 0, m) for m in range(w)]
        for i in range(M - w):
            ops += [("f", 0, w + i), ("b", 0, i)]
        return ops + [("b", 0, m) for m in range(M - w, M)]
    if schedule == "interleaved":
        assert v >= 2 and M % pp == 0, "interleaved needs chunks >= 2 and n_micro a multiple of pp"
        total = M * v

        def step(k, forward):
            g = k % (pp * v)
            c = g // pp if forward else v - 1 - g // pp
            return ("f" if forward else "b", c, (k // (pp * v)) * pp + k % pp)
        w = min((pp - rank - 1) * 2 + (v - 1) * pp, total)
        ops = [step(k, True) for k in range(w)]
        for i in range(total - w):
            ops += [step(w + i, True), step(i, False)]
        return ops + [step(k, False) for k in range(total - w, total)]
    raise ValueError(f"unknown schedule {schedule}")


def plan(schedule, pp, chunks, n_micro):
    """Rounds: [(ops, transfers)], ops = {rank: (phase, chunk, microbatch)}, transfers =
    [(src, dst, "a" or "g", dst virtual stage, microbatch)] ("a": the input activation of that
    virtual stage; "g": the gradient of its output). One step per rank per round, as soon as
    its input has arrived in an earlier round."""
    V = pp * chunks
    ops = [rank_ops(schedule, pp, chunks, n_micro, r) for r in range(pp)]
    ptr, avail, rounds = [0] * pp, set(), []
    while any(ptr[r] < len(ops[r]) for r in range(pp)):
        now, transfers, new = {}, [], []
        for r in range(pp):
            if ptr[r] == len(ops[r]):
                continue
            ph, c, m = ops[r][ptr[r]]
            vs = c * pp + r
            if ph == "f":
                ready = vs == 0 or ("a", vs, m) in avail
            else:
                ready = ("f", vs, m) in avail if vs == V - 1 else ("g", vs, m) in avail
            if not ready:
                continue
            now[r] = (ph, c, m)
            ptr[r] += 1
            if ph == "f":
                new.append(("f", vs, m))
                if vs < V - 1:
                    transfers.append((r, (vs + 1) % pp, "a", vs + 1, m))
                    new.append(("a", vs + 1, m))
            elif vs > 0:
                transfers.append((r, (vs - 1) % pp, "g", vs - 1, m))
                new.append(("g", vs - 1, m))
        if not now:
            raise RuntimeError(f"{schedule}: no rank can proceed (pp {pp}, chunks {chunks}, micro {n_micro})")
        avail.update(new)
        rounds.append((now, transfers))
    return rounds


def predict(rounds, pp, chunks, times):
    """Step time from per-step durations times[(rank, phase, chunk, microbatch)] (ms): the
    critical path of the plan's dependencies, each rank running its steps in order, with
    transfers taking no time."""
    V = pp * chunks
    rank_end, ready = [0.0] * pp, {}
    for now, _ in rounds:
        for r, (ph, c, m) in now.items():
            vs = c * pp + r
            dep = 0.0 if (ph == "f" and vs == 0) else ready[("f", vs, m)] if (ph == "b" and vs == V - 1) \
                else ready[("a" if ph == "f" else "g", vs, m)]
            end = max(rank_end[r], dep) + times[(r, ph, c, m)]
            rank_end[r] = end
            if ph == "f":
                ready[("f", vs, m)] = end
                if vs < V - 1:
                    ready[("a", vs + 1, m)] = end
            elif vs > 0:
                ready[("g", vs - 1, m)] = end
    return max(rank_end)


# ----------------------------------------------------------------------------- model


class _Chunk(torch.nn.Module):
    """Virtual stage j of V: blocks `layers`, plus the embeddings (j == 0) or the head (j == V - 1)."""

    def __init__(self, unsharded, j, V, layers, head=None):
        super().__init__()
        self.first, self.last = j == 0, j == V - 1
        if self.first:
            self.wte = copy.deepcopy(unsharded.wte)
            self.wpe = copy.deepcopy(unsharded.wpe)
        self.blocks = torch.nn.ModuleList(copy.deepcopy(unsharded.blocks[i]) for i in layers)
        if self.last:
            self.ln_f = copy.deepcopy(unsharded.ln_f)
            # Tied LM head: this chunk's own embedding if it is also the first, the first chunk's on the
            # same rank (one rank), else a copy kept equal by the embedding group's all-reduce.
            self.head = self.wte if self.first else head if head is not None else copy.deepcopy(unsharded.wte)

    def forward(self, x):
        """x: token ids on virtual stage 0, else the previous virtual stage's activations [B, T, D]."""
        if self.first:
            x = self.wte(x) + self.wpe.weight[: x.shape[1]]
        for b in self.blocks:
            x = b(x)
        if self.last:
            x = self.ln_f(x) @ self.head.weight.t()
        return x


def build_rank(unsharded, pp, chunks, rank):
    """Rank `rank`'s model chunks (a ModuleList, chunk c = virtual stage c * pp + rank)."""
    V = pp * chunks
    slices = _layer_slices(unsharded.c.n_layer, V)
    mods, first = [], None
    for c in range(chunks):
        j = c * pp + rank
        head = first.wte if (j == V - 1 and first is not None) else None  # one rank: one tied parameter
        mods.append(_Chunk(unsharded, j, V, slices[j], head))
        if j == 0:
            first = mods[-1]
    return torch.nn.ModuleList(mods)


class RankExecutor:
    """One rank's steps of one forward-backward pass: computes a step and returns what it sends."""

    def __init__(self, chunks_mod, rank, pp, n_micro, xs, ys):
        self.mods, self.rank, self.pp, self.M = chunks_mod, rank, pp, n_micro
        self.V = pp * len(chunks_mod)
        self.xs, self.ys = xs, ys
        self.inp, self.out, self.gout, self.losses = {}, {}, {}, {}

    def receive(self, kind, vs, m, buf):
        if kind == "a":
            self.inp[(vs, m)] = buf.requires_grad_()
        else:
            self.gout[(vs, m)] = buf

    def compute(self, op):
        """Run one step; returns (dst rank, kind, dst virtual stage, microbatch, tensor) or None."""
        ph, c, m = op
        vs, pp = c * self.pp + self.rank, self.pp
        if ph == "f":
            x = self.xs[m] if vs == 0 else self.inp[(vs, m)]
            y = self.mods[c](x)
            if vs == self.V - 1:
                self.losses[m] = F.cross_entropy(y.float().reshape(-1, y.shape[-1]), self.ys[m].reshape(-1)) / self.M
                return None
            self.out[(vs, m)] = y
            return ((vs + 1) % pp, "a", vs + 1, m, y.detach().contiguous())
        if vs == self.V - 1:
            self.losses[m].backward()
        else:
            self.out.pop((vs, m)).backward(self.gout.pop((vs, m)))
        if vs == 0:
            return None
        g = self.inp.pop((vs, m)).grad.contiguous()
        return ((vs - 1) % pp, "g", vs - 1, m, g)

    def loss(self):
        return sum(self.losses[m].detach() for m in sorted(self.losses)) if self.losses else None


class PPGPT:
    """The parameters of an UnshardedGPT, copied into pp ranks of `chunks` model chunks each."""

    def __init__(self, unsharded, pp, n_micro, schedule="1f1b", chunks=1, n_channels=1, comm=None):
        self.c, self.pp, self.n_micro, self.schedule, self.chunks = unsharded.c, pp, n_micro, schedule, chunks
        assert unsharded.c.n_layer >= pp * chunks, "fewer blocks than virtual stages"
        self.comm = comm or smccl.Comm(pp, n_channels=n_channels)
        assert self.comm.n_ranks == pp
        self.stages = [build_rank(unsharded, pp, chunks, r) for r in range(pp)]  # stages[r][c]
        self.rounds = plan(schedule, pp, chunks, n_micro)
        self.slices = _layer_slices(unsharded.c.n_layer, pp * chunks)
        self.emb_comm = None
        if pp > 1:
            color = [0 if s in (0, pp - 1) else smccl.SPLIT_NOCOLOR for s in range(pp)]
            self.emb_comm = self.comm.split(color)[0]

    @property
    def first_chunk(self):
        return self.stages[0][0]

    @property
    def last_chunk(self):
        return self.stages[-1][-1]

    def parameters(self):
        return [p for st in self.stages for p in st.parameters()]

    def pairs(self, unsharded):
        """(stage parameter, unsharded parameter) for every parameter (the head's copy maps to wte)."""
        out = []
        for r, st in enumerate(self.stages):
            for c, ch in enumerate(st):
                j = c * self.pp + r
                if ch.first:
                    out += [(ch.wte.weight, unsharded.wte.weight), (ch.wpe.weight, unsharded.wpe.weight)]
                for k, i in enumerate(self.slices[j]):
                    out += list(zip(ch.blocks[k].parameters(), unsharded.blocks[i].parameters()))
                if ch.last:
                    out += list(zip(ch.ln_f.parameters(), unsharded.ln_f.parameters()))
                    if ch.head is not self.first_chunk.wte:
                        out.append((ch.head.weight, unsharded.wte.weight))
        return out

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def forward_backward(self, idx, targets, op_times=None):
        """One step of the schedule: forward and backward of every microbatch; returns the loss.
        Gradients accumulate in the parameters; the tied embedding's are all-reduced at the end.
        op_times: a dict to fill with each step's GPU time in ms, {(rank, phase, chunk, micro):
        ms} (CUDA events around every step; synchronizes at the end)."""
        pp, M = self.pp, self.n_micro
        xs, ys = idx.chunk(M), targets.chunk(M)
        ex = [RankExecutor(self.stages[r], r, pp, M, xs, ys) for r in range(pp)]
        events = []
        for now, _ in self.rounds:
            transfers = []
            for r, op in now.items():
                if op_times is not None:
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                sent = ex[r].compute(op)
                if op_times is not None:
                    b.record()
                    events.append(((r,) + op, a, b))
                if sent is not None:
                    dst, kind, vs, m, t = sent
                    buf = torch.empty_like(t)
                    transfers.append((r, dst, t, buf))
                    ex[dst].receive(kind, vs, m, buf)
            if transfers:
                self.comm.send_recv(transfers)
        if self.emb_comm is not None:
            g = [self.first_chunk.wte.weight.grad, self.last_chunk.head.weight.grad]
            self.emb_comm.all_reduce(g, g)
        if events:
            torch.cuda.synchronize()
            for k, a, b in events:
                op_times[k] = a.elapsed_time(b)
        return ex[-1].loss()

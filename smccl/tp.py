"""Tensor parallelism on smccl: Megatron-style collectives as autograd functions, and
column- and row-parallel linear layers.

All tensors are rank-batched: dimension 0 is the rank of the root communicator,
so a tensor of shape [W, ...] holds one slice per virtual rank. The TP
communicators are the ones from one split of the root (for example one per
node, `comm.split(color=comm.node)`); their collectives run as one group call,
one launch for all of them.

    comm = smccl.Comm(16, local_ranks=8)
    tp = TPGroup(comm, comm.split(color=comm.node))       # 2 TP groups of 8
    fc1 = ColumnParallelLinear(tp, 64, 256)                # weight [16, 32, 64]
    fc2 = RowParallelLinear(tp, 256, 64)                   # weight [16, 64, 32]
    y = fc2(torch.nn.functional.gelu(fc1(x)))              # x, y: [16, B, 64]

Operators (Megatron-LM's f and g):
    copy_to_tp      identity in forward, all-reduce of the gradient in backward
    reduce_from_tp  all-reduce in forward, identity in backward
"""
import torch

import smccl


class TPGroup:
    """The TP communicators of one split, covering every rank of the root communicator.

    rank[r] is root rank r's rank within its TP communicator (its TP rank);
    size is the number of ranks per TP communicator.
    """

    def __init__(self, comm, comms, algo="ring", proto="simple", timeout_ms=20000):
        self.world = comm.root_n_ranks
        self.comms = list(comms)
        sizes = {c.n_ranks for c in self.comms}
        assert len(sizes) == 1, f"TP communicators of different sizes: {sorted(sizes)}"
        self.size = sizes.pop()
        self.rank = [None] * self.world
        for c in self.comms:
            for i, r in enumerate(c.root_ranks):
                self.rank[r] = i
        assert None not in self.rank, "the TP communicators must cover every rank"
        self.algo, self.proto, self.timeout_ms = algo, proto, timeout_ms

    def all_reduce(self, x):
        """Sum over each TP communicator of x [W, ...]; returns a new tensor."""
        assert x.shape[0] == self.world
        x = x.contiguous()
        out = torch.empty_like(x)
        smccl.all_reduce(self.comms, x, out, algo=self.algo, proto=self.proto)
        return out

    def all_gather(self, x, stream=None):
        """x [W, ...] -> [W, size, ...]: row r holds the x of every rank of r's TP communicator, in TP rank order.

        stream: the stream to run on (default: the current one); x must be ready on it.
        """
        assert x.shape[0] == self.world
        x = x.contiguous()
        out = torch.empty(self.world, self.size, *x.shape[1:], dtype=x.dtype, device=x.device)
        smccl.all_gather(self.comms, x.view(self.world, -1), out.view(self.world, -1),
                         algo=self.algo, proto=self.proto, stream=stream)
        return out

    def reduce_scatter(self, x, stream=None):
        """x [W, size, ...] -> [W, ...]: row r gets the sum over its TP communicator of part rank[r]."""
        assert x.shape[0] == self.world and x.shape[1] == self.size
        x = x.contiguous()
        out = torch.empty(self.world, *x.shape[2:], dtype=x.dtype, device=x.device)
        smccl.reduce_scatter(self.comms, x.view(self.world, -1), out.view(self.world, -1),
                             algo=self.algo, proto=self.proto, stream=stream)
        return out

    @property
    def comm_stream(self):
        """The communication stream of async TP, created on first use."""
        if getattr(self, "_comm_stream", None) is None:
            self._comm_stream = torch.cuda.Stream()
        return self._comm_stream

    def wait(self):
        """Wait for the collectives issued so far (raises if they don't finish within timeout_ms)."""
        smccl.wait(self.comms, self.timeout_ms)

    def shard(self, unsharded, dim):
        """[W, ...] tensor whose row r is TP rank rank[r]'s slice of `unsharded` along `dim`."""
        assert unsharded.shape[dim] % self.size == 0, f"dim {dim} ({unsharded.shape[dim]}) not divisible by {self.size}"
        parts = unsharded.chunk(self.size, dim)
        return torch.stack([parts[t] for t in self.rank]).contiguous()


class _CopyToTP(torch.autograd.Function):
    """f: identity forward, all-reduce of the gradient backward."""

    @staticmethod
    def forward(ctx, x, tp):
        ctx.tp = tp
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return ctx.tp.all_reduce(grad), None


class _ReduceFromTP(torch.autograd.Function):
    """g: all-reduce forward, identity backward."""

    @staticmethod
    def forward(ctx, x, tp):
        return tp.all_reduce(x)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def copy_to_tp(x, tp):
    return _CopyToTP.apply(x, tp)


def reduce_from_tp(x, tp):
    return _ReduceFromTP.apply(x, tp)


# ----------------------------------------------------------------------------- sequence parallelism
#
# Megatron's sequence parallelism: between the TP regions, activations are split
# along the sequence over the TP communicator, so LayerNorm, dropout and the
# residual adds work on 1/size of the tokens. The all-reduce of plain TP becomes
#   all-gather along the sequence before a ColumnParallelLinear (reduce-scatter of the gradient), and
#   reduce-scatter along the sequence after a RowParallelLinear (all-gather of the gradient).
# TP rank t holds sequence part t. The sequence dimension is moved next to the
# rank dimension for the collective, so NCCL's rank-ordered concatenation is the
# concatenation along the sequence.


def _gather_seq(x, tp, dim):
    """x [W, ..., T/size, ...] -> [W, ..., T, ...] along dim, in TP rank order."""
    g = tp.all_gather(x.movedim(dim, 1))                     # [W, size, T/size, ...]
    return g.flatten(1, 2).movedim(1, dim)


def _reduce_scatter_seq(x, tp, dim):
    """x [W, ..., T, ...] partial sums -> [W, ..., T/size, ...]: the sum of TP rank rank[r]'s part."""
    xs = x.movedim(dim, 1)
    assert xs.shape[1] % tp.size == 0, f"sequence length {xs.shape[1]} not divisible by {tp.size}"
    xs = xs.reshape(xs.shape[0], tp.size, xs.shape[1] // tp.size, *xs.shape[2:])
    return tp.reduce_scatter(xs).movedim(1, dim)


class _GatherFromSP(torch.autograd.Function):
    """All-gather along the sequence forward, reduce-scatter of the gradient backward."""

    @staticmethod
    def forward(ctx, x, tp, dim):
        ctx.tp, ctx.dim = tp, dim
        return _gather_seq(x, tp, dim)

    @staticmethod
    def backward(ctx, grad):
        return _reduce_scatter_seq(grad, ctx.tp, ctx.dim), None, None


class _ReduceScatterToSP(torch.autograd.Function):
    """Reduce-scatter along the sequence forward, all-gather of the gradient backward."""

    @staticmethod
    def forward(ctx, x, tp, dim):
        ctx.tp, ctx.dim = tp, dim
        return _reduce_scatter_seq(x, tp, dim)

    @staticmethod
    def backward(ctx, grad):
        return _gather_seq(grad, ctx.tp, ctx.dim), None, None


def gather_from_sp(x, tp, dim=-2):
    return _GatherFromSP.apply(x, tp, dim)


def reduce_scatter_to_sp(x, tp, dim=-2):
    return _ReduceScatterToSP.apply(x, tp, dim)


# ----------------------------------------------------------------------------- async TP, decomposed
#
# The sequence-parallel all-gather + matmul (column-parallel) and matmul +
# reduce-scatter (row-parallel) split into k chunks along dimension 1 (the
# batch), so that chunk j's collective runs on the TP group's communication
# stream while chunk j-1's (or j+1's) matmul runs on the compute stream:
#
#   column forward   all-gather chunk j          || matmul chunk j-1
#   column backward  matmul (input grad) chunk j || reduce-scatter chunk j-1
#   row forward      matmul chunk j              || reduce-scatter chunk j-1
#   row backward     all-gather (grad) chunk j   || matmul (input grad) chunk j-1
#
# Weight gradients use the whole gathered input or gradient, one matmul each.
# Every rank issues the chunks' collectives in the same order. A tensor that
# the communication stream reads is marked with record_stream, so that the
# caching allocator does not hand its memory to the compute stream before the
# collective has read it; results are used on the compute stream only after
# waiting for the collective's event.


def _event(stream):
    e = torch.cuda.Event()
    e.record(stream)
    return e


def _on_comm(tp, fn, x):
    """Run collective fn(x, stream) on tp.comm_stream after the compute stream's work so far; returns (out, event)."""
    comm = tp.comm_stream
    comm.wait_event(_event(torch.cuda.current_stream()))
    out = fn(x, stream=comm)
    x.record_stream(comm)
    return out, _event(comm)


def _seq_first(x, dim):
    """[W, ..., T, ...] -> contiguous [W, T, ...] (sequence next to the rank dimension)."""
    return x.movedim(dim, 1).contiguous()


def _split_parts(x, tp, dim):
    """Partial sums [W, ..., T, ...] -> contiguous [W, size, T/size, ...] for reduce-scatter."""
    xs = x.movedim(dim, 1)
    return xs.reshape(xs.shape[0], tp.size, xs.shape[1] // tp.size, *xs.shape[2:]).contiguous()


def _mm_t(x, w):
    """x [W, ..., in] @ w[W, out, in]^T -> [W, ..., out]."""
    return _bmm(x, w)


def _mm(x, w):
    """x [W, ..., out] @ w [W, out, in] -> [W, ..., in]."""
    W = x.shape[0]
    return torch.bmm(x.reshape(W, -1, x.shape[-1]), w).reshape(*x.shape[:-1], w.shape[2])


def _wgrad(dy, x):
    """dW [W, out, in] = sum over tokens of dy [W, ..., out] x [W, ..., in]."""
    W = dy.shape[0]
    return torch.bmm(dy.reshape(W, -1, dy.shape[-1]).transpose(1, 2), x.reshape(W, -1, x.shape[-1]))


def _bias(y, b):
    return y if b is None else y + b.reshape(b.shape[0], *([1] * (y.dim() - 2)), -1)


def _bgrad(dy, b):
    return None if b is None else dy.sum(tuple(range(1, dy.dim() - 1)))


class _AsyncColumn(torch.autograd.Function):
    """y = all_gather_seq(x) @ W^T + b, in k chunks along dim 1, collectives overlapping matmuls."""

    @staticmethod
    def forward(ctx, x, w, b, tp, dim, k):
        chunks = x.chunk(k, 1)
        issued = [_on_comm(tp, tp.all_gather, _seq_first(c, dim)) for c in chunks]   # all gathers queued first
        cur = torch.cuda.current_stream()
        gathered, ys = [], []
        for g, ev in issued:
            cur.wait_event(ev)
            gj = g.flatten(1, 2).movedim(1, dim)                                     # [W, B/k, T, in]
            gathered.append(gj)
            ys.append(_bias(_mm_t(gj, w), b))
        ctx.save_for_backward(torch.cat(gathered, 1), w, b)
        ctx.tp, ctx.dim, ctx.k = tp, dim, k
        return torch.cat(ys, 1)

    @staticmethod
    def backward(ctx, dy):
        g, w, b = ctx.saved_tensors
        tp, dim = ctx.tp, ctx.dim
        dy = dy.contiguous()
        issued = []
        for dyj in dy.chunk(ctx.k, 1):                                               # input grad chunk j ...
            issued.append(_on_comm(tp, tp.reduce_scatter, _split_parts(_mm(dyj, w), tp, dim)))  # ... || RS j-1
        dw, db = _wgrad(dy, g), _bgrad(dy, b)
        cur = torch.cuda.current_stream()
        dx = []
        for out, ev in issued:
            cur.wait_event(ev)
            dx.append(out.movedim(1, dim))
        return torch.cat(dx, 1), dw, db, None, None, None


class _AsyncRow(torch.autograd.Function):
    """y = reduce_scatter_seq(x @ W^T) + b, in k chunks along dim 1, collectives overlapping matmuls."""

    @staticmethod
    def forward(ctx, x, w, b, tp, dim, k):
        issued = [_on_comm(tp, tp.reduce_scatter, _split_parts(_mm_t(xj, w), tp, dim)) for xj in x.chunk(k, 1)]
        cur = torch.cuda.current_stream()
        ys = []
        for out, ev in issued:
            cur.wait_event(ev)
            ys.append(out.movedim(1, dim))
        ctx.save_for_backward(x, w, b)
        ctx.tp, ctx.dim, ctx.k = tp, dim, k
        return _bias(torch.cat(ys, 1), b)

    @staticmethod
    def backward(ctx, dy):
        x, w, b = ctx.saved_tensors
        tp, dim = ctx.tp, ctx.dim
        issued = [_on_comm(tp, tp.all_gather, _seq_first(c, dim)) for c in dy.chunk(ctx.k, 1)]
        cur = torch.cuda.current_stream()
        full, dx = [], []
        for g, ev in issued:
            cur.wait_event(ev)
            gj = g.flatten(1, 2).movedim(1, dim)                                     # [W, B/k, T, out]
            full.append(gj)
            dx.append(_mm(gj, w))
        dfull = torch.cat(full, 1)
        return torch.cat(dx, 1), _wgrad(dfull, x), _bgrad(dy, b), None, None, None


def _bmm(x, w):
    """x [W, ..., in] times w [W, out, in] transposed, batched over the rank dimension: [W, ..., out]."""
    W = x.shape[0]
    y = torch.bmm(x.reshape(W, -1, x.shape[-1]), w.transpose(1, 2))
    return y.reshape(*x.shape[:-1], w.shape[1])


class ColumnParallelLinear(torch.nn.Module):
    """y = x A^T + b with A split by output columns: TP rank t holds rows t of A's out_features.

    Input [W, ..., in_features], the same on every rank of a TP group. Output
    [W, ..., out_features / size], split across the TP group (not gathered).

    sequence_parallel: the input is instead split along seq_dim across the TP
    group (rank t holds part t) and is all-gathered along it first.
    async_chunks (with sequence_parallel): gather and multiply in that many
    chunks along dimension 1, the gathers on tp.comm_stream overlapping the matmuls.
    """

    def __init__(self, tp, in_features, out_features, bias=True, sequence_parallel=False, seq_dim=-2,
                 async_chunks=1):
        super().__init__()
        assert out_features % tp.size == 0
        self.tp, self.in_features, self.out_features = tp, in_features, out_features
        self.sequence_parallel, self.seq_dim = sequence_parallel, seq_dim
        self.async_chunks = async_chunks if sequence_parallel else 1
        n = out_features // tp.size
        self.weight = torch.nn.Parameter(torch.empty(tp.world, n, in_features, device="cuda"))
        self.bias = torch.nn.Parameter(torch.zeros(tp.world, n, device="cuda")) if bias else None
        torch.nn.init.normal_(self.weight, std=in_features ** -0.5)

    @torch.no_grad()
    def load_unsharded(self, weight, bias=None):
        """Set every rank's shard from an unsharded weight [out, in] and bias [out]."""
        self.weight.copy_(self.tp.shard(weight, 0))
        if self.bias is not None and bias is not None:
            self.bias.copy_(self.tp.shard(bias, 0))

    def forward(self, x):
        if self.async_chunks > 1:
            return _AsyncColumn.apply(x, self.weight, self.bias, self.tp, self.seq_dim, self.async_chunks)
        if self.sequence_parallel:
            x = gather_from_sp(x, self.tp, self.seq_dim)
        else:
            x = copy_to_tp(x, self.tp)
        y = _bmm(x, self.weight)
        if self.bias is not None:
            y = y + self.bias.reshape(self.tp.world, *([1] * (y.dim() - 2)), -1)
        return y


class RowParallelLinear(torch.nn.Module):
    """y = x A^T + b with A split by input rows: TP rank t holds columns t of A's in_features.

    Input [W, ..., in_features / size], split across the TP group (as a
    ColumnParallelLinear produces it). Output [W, ..., out_features], the same
    on every rank of a TP group after the all-reduce. The bias is added after
    the all-reduce, once.

    sequence_parallel: the partial sums are reduce-scattered along seq_dim
    instead, so the output is split along it across the TP group (rank t holds
    part t), and the bias is added to each part. The bias then gets only its
    part's gradient: sum it over the TP communicator (TPGPT.reduce_sp_grads).
    async_chunks (with sequence_parallel): multiply and reduce-scatter in that
    many chunks along dimension 1, the reduce-scatters on tp.comm_stream
    overlapping the matmuls.
    """

    def __init__(self, tp, in_features, out_features, bias=True, sequence_parallel=False, seq_dim=-2,
                 async_chunks=1):
        super().__init__()
        assert in_features % tp.size == 0
        self.tp, self.in_features, self.out_features = tp, in_features, out_features
        self.sequence_parallel, self.seq_dim = sequence_parallel, seq_dim
        self.async_chunks = async_chunks if sequence_parallel else 1
        n = in_features // tp.size
        self.weight = torch.nn.Parameter(torch.empty(tp.world, out_features, n, device="cuda"))
        self.bias = torch.nn.Parameter(torch.zeros(tp.world, out_features, device="cuda")) if bias else None
        torch.nn.init.normal_(self.weight, std=in_features ** -0.5)

    @torch.no_grad()
    def load_unsharded(self, weight, bias=None):
        """Set every rank's shard from an unsharded weight [out, in] and bias [out]."""
        self.weight.copy_(self.tp.shard(weight, 1))
        if self.bias is not None and bias is not None:
            self.bias.copy_(bias.expand(self.tp.world, -1))

    def forward(self, x):
        if self.async_chunks > 1:
            return _AsyncRow.apply(x, self.weight, self.bias, self.tp, self.seq_dim, self.async_chunks)
        y = _bmm(x, self.weight)
        if self.sequence_parallel:
            y = reduce_scatter_to_sp(y, self.tp, self.seq_dim)
        else:
            y = reduce_from_tp(y, self.tp)
        if self.bias is not None:
            y = y + self.bias.reshape(self.tp.world, *([1] * (y.dim() - 2)), -1)
        return y

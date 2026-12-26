"""Megatron-style tensor-parallel layers on smccl against references without parallelism.

16 ranks in 2 nodes of 8 by default (SMCCL_TEST_RANKS, SMCCL_TEST_LOCAL); TP inside each node
(one TP communicator per node). SMCCL_TEST_MODE=green runs every rank in its own green context.
The two nodes are two data-parallel replicas and get different inputs, so a
collective that mixed the TP groups would show. For each layer, and for a
column -> GELU -> row MLP, the forward output and the gradients of the input,
weights and biases must match a single-device computation without parallelism, per node.

    python tests/test_tp.py            # all checks, table output
    python -m pytest tests/test_tp.py  # same checks under pytest
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402
from smccl.tp import ColumnParallelLinear, RowParallelLinear, TPGroup  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

W = int(os.environ.get("SMCCL_TEST_RANKS", 16))      # ranks
LOCAL = int(os.environ.get("SMCCL_TEST_LOCAL", 8))   # ranks per node (= TP size)
MODE = os.environ.get("SMCCL_TEST_MODE", "coop")      # coop or green (smccl.Comm mode)
B, T = 4, 8               # batch, sequence: activations [W, B, T, features]
D, H = 64, 256            # model width, MLP hidden width
REL_TOL = 1e-5            # max |got - ref| / max |ref|, fp32 with a different summation order
CONFIGS = [("ring", "simple"), ("ring", "ll"), ("ring", "ll128"), ("tree", "simple")]

_comm = None


def setup(algo, proto):
    global _comm
    if _comm is None:
        _comm = smccl.Comm(W, local_ranks=LOCAL, mode=MODE)
    return TPGroup(_comm, _comm.split(color=_comm.node), algo=algo, proto=proto)


def rnd(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).cuda()


def node_of(r):
    return r // LOCAL


def per_rank(f):
    """[W, ...] tensor whose row r is f(r)."""
    return torch.stack([f(r) for r in range(W)]).contiguous()


def rel_err(got, ref):
    return ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def unsharded_linear(x, w, b):
    return torch.nn.functional.linear(x, w, b)


def leaf(t):
    return t.detach().clone().requires_grad_(True)


def check_column(tp):
    """ColumnParallelLinear D -> H: output split by columns, input replicated in a TP group."""
    w, b = rnd(H, D, seed=1), rnd(H, seed=2)
    xs = [rnd(B, T, D, seed=10 + n) for n in range(W // LOCAL)]   # one input per node
    gs = [rnd(B, T, H, seed=20 + n) for n in range(W // LOCAL)]   # upstream gradient per node
    n = H // LOCAL

    layer = ColumnParallelLinear(tp, D, H)
    layer.load_unsharded(w, b)
    x = leaf(per_rank(lambda r: xs[node_of(r)]))
    y = layer(x)
    g = per_rank(lambda r: gs[node_of(r)][..., tp.rank[r] * n:(tp.rank[r] + 1) * n])
    (y * g).sum().backward()
    tp.wait()

    errs = {}
    for d in range(W // LOCAL):
        wd, bd, xd = leaf(w), leaf(b), leaf(xs[d])
        yd = unsharded_linear(xd, wd, bd)
        (yd * gs[d]).sum().backward()
        for r in range(d * LOCAL, (d + 1) * LOCAL):
            s = slice(tp.rank[r] * n, (tp.rank[r] + 1) * n)
            for name, got, ref in [("y", y[r], yd[..., s]), ("dx", x.grad[r], xd.grad),
                                   ("dW", layer.weight.grad[r], wd.grad[s]), ("db", layer.bias.grad[r], bd.grad[s])]:
                errs[name] = max(errs.get(name, 0), rel_err(got, ref))
    return errs


def check_row(tp):
    """RowParallelLinear H -> D: input split by columns, output all-reduced in a TP group."""
    w, b = rnd(D, H, seed=3), rnd(D, seed=4)
    xs = [rnd(B, T, H, seed=30 + n) for n in range(W // LOCAL)]
    gs = [rnd(B, T, D, seed=40 + n) for n in range(W // LOCAL)]
    n = H // LOCAL

    layer = RowParallelLinear(tp, H, D)
    layer.load_unsharded(w, b)
    x = leaf(per_rank(lambda r: xs[node_of(r)][..., tp.rank[r] * n:(tp.rank[r] + 1) * n]))
    y = layer(x)
    g = per_rank(lambda r: gs[node_of(r)])
    (y * g).sum().backward()
    tp.wait()

    errs = {}
    for d in range(W // LOCAL):
        wd, bd, xd = leaf(w), leaf(b), leaf(xs[d])
        yd = unsharded_linear(xd, wd, bd)
        (yd * gs[d]).sum().backward()
        for r in range(d * LOCAL, (d + 1) * LOCAL):
            s = slice(tp.rank[r] * n, (tp.rank[r] + 1) * n)
            for name, got, ref in [("y", y[r], yd), ("dx", x.grad[r], xd.grad[..., s]),
                                   ("dW", layer.weight.grad[r], wd.grad[:, s]), ("db", layer.bias.grad[r], bd.grad)]:
                errs[name] = max(errs.get(name, 0), rel_err(got, ref))
    return errs


def check_mlp(tp):
    """Column D -> H, GELU, row H -> D (Megatron's MLP block): one all-reduce forward, one backward."""
    w1, b1, w2, b2 = rnd(H, D, seed=5), rnd(H, seed=6), rnd(D, H, seed=7), rnd(D, seed=8)
    xs = [rnd(B, T, D, seed=50 + n) for n in range(W // LOCAL)]
    gs = [rnd(B, T, D, seed=60 + n) for n in range(W // LOCAL)]
    n = H // LOCAL

    fc1, fc2 = ColumnParallelLinear(tp, D, H), RowParallelLinear(tp, H, D)
    fc1.load_unsharded(w1, b1)
    fc2.load_unsharded(w2, b2)
    x = leaf(per_rank(lambda r: xs[node_of(r)]))
    y = fc2(torch.nn.functional.gelu(fc1(x)))
    (y * per_rank(lambda r: gs[node_of(r)])).sum().backward()
    tp.wait()

    errs = {}
    for d in range(W // LOCAL):
        w1d, b1d, w2d, b2d, xd = leaf(w1), leaf(b1), leaf(w2), leaf(b2), leaf(xs[d])
        yd = unsharded_linear(torch.nn.functional.gelu(unsharded_linear(xd, w1d, b1d)), w2d, b2d)
        (yd * gs[d]).sum().backward()
        for r in range(d * LOCAL, (d + 1) * LOCAL):
            s = slice(tp.rank[r] * n, (tp.rank[r] + 1) * n)
            for name, got, ref in [("y", y[r], yd), ("dx", x.grad[r], xd.grad),
                                   ("dW1", fc1.weight.grad[r], w1d.grad[s]), ("db1", fc1.bias.grad[r], b1d.grad[s]),
                                   ("dW2", fc2.weight.grad[r], w2d.grad[:, s]), ("db2", fc2.bias.grad[r], b2d.grad)]:
                errs[name] = max(errs.get(name, 0), rel_err(got, ref))
    return errs


def check_mlp_sp(tp, chunks=1):
    """The MLP with sequence parallelism. Input and output split along T (TP rank t holds part t):
    all-gather before fc1, reduce-scatter after fc2; the reverse for the gradients.
    chunks > 1 (async TP): the same in that many chunks along the batch, the collectives on the
    TP group's communication stream."""
    w1, b1, w2, b2 = rnd(H, D, seed=5), rnd(H, seed=6), rnd(D, H, seed=7), rnd(D, seed=8)
    xs = [rnd(B, T, D, seed=50 + n) for n in range(W // LOCAL)]
    gs = [rnd(B, T, D, seed=60 + n) for n in range(W // LOCAL)]
    n, ts = H // LOCAL, T // LOCAL
    part = lambda r: slice(tp.rank[r] * ts, (tp.rank[r] + 1) * ts)  # noqa: E731  this rank's tokens

    fc1 = ColumnParallelLinear(tp, D, H, sequence_parallel=True, async_chunks=chunks)
    fc2 = RowParallelLinear(tp, H, D, sequence_parallel=True, async_chunks=chunks)
    fc1.load_unsharded(w1, b1)
    fc2.load_unsharded(w2, b2)
    x = leaf(per_rank(lambda r: xs[node_of(r)][:, part(r)]))
    y = fc2(torch.nn.functional.gelu(fc1(x)))
    (y * per_rank(lambda r: gs[node_of(r)][:, part(r)])).sum().backward()
    torch.cuda.synchronize()
    tp.wait()

    errs = {}
    for d in range(W // LOCAL):
        w1d, b1d, w2d, b2d, xd = leaf(w1), leaf(b1), leaf(w2), leaf(b2), leaf(xs[d])
        yd = unsharded_linear(torch.nn.functional.gelu(unsharded_linear(xd, w1d, b1d)), w2d, b2d)
        (yd * gs[d]).sum().backward()
        for r in range(d * LOCAL, (d + 1) * LOCAL):
            s, p = slice(tp.rank[r] * n, (tp.rank[r] + 1) * n), part(r)
            # fc2's bias is added to each rank's tokens only: its gradient is that part's share.
            for name, got, ref in [("y", y[r], yd[:, p]), ("dx", x.grad[r], xd.grad[:, p]),
                                   ("dW1", fc1.weight.grad[r], w1d.grad[s]), ("db1", fc1.bias.grad[r], b1d.grad[s]),
                                   ("dW2", fc2.weight.grad[r], w2d.grad[:, s]),
                                   ("db2", fc2.bias.grad[r], gs[d][:, p].sum((0, 1)))]:
                errs[name] = max(errs.get(name, 0), rel_err(got, ref))
    return errs


CHECKS = [("column", check_column), ("row", check_row), ("mlp", check_mlp), ("mlp-sp", check_mlp_sp),
          ("mlp-sp-async", lambda tp: check_mlp_sp(tp, chunks=2))]
SP_ALGOS = ("ring",)      # all-gather and reduce-scatter: Ring (PAT needs one rank per node); no Tree


def checks(algo):
    return [(n, f) for n, f in CHECKS if "-sp" not in n or algo in SP_ALGOS]


def run(name, fn, algo, proto):
    tp = setup(algo, proto)
    errs = fn(tp)
    # coop: one fused launch of every rank (smcclLastLaunch); green launches each rank on its own and
    # does not record a fused launch, so the count applies to coop only.
    ranks = tp.comms[0].last_launch()["ranks"] if MODE == "coop" else "per rank"
    worst = max(errs.values())
    ok = worst <= REL_TOL and (MODE != "coop" or ranks == W)
    return ok, errs, ranks


def test_tp_layers():
    fails = []
    for algo, proto in CONFIGS:
        for name, fn in checks(algo):
            ok, errs, ranks = run(name, fn, algo, proto)
            if not ok:
                fails.append((algo, proto, name, errs, ranks))
    assert not fails, fails


if __name__ == "__main__":
    fails = 0
    print(f"mode {MODE}: {W} ranks, {W // LOCAL} nodes of {LOCAL}, TP inside a node; activations [W, {B}, {T}, d], d = {D}, "
          f"hidden {H}; tolerance {REL_TOL:g} relative")
    for algo, proto in CONFIGS:
        for name, fn in checks(algo):
            ok, errs, ranks = run(name, fn, algo, proto)
            fails += not ok
            detail = "  ".join(f"{k} {v:.1e}" for k, v in errs.items())
            print(f"{algo:>5}/{proto:<6} {name:<6} ranks per launch {ranks:>8}  {detail}  {'ok' if ok else 'FAIL'}")
    print(f"\n{fails} failures")
    sys.exit(1 if fails else 0)

"""Communicator split (cf. ncclCommSplit) and fused group calls.

    python tests/test_split.py            # all checks, table output
    python -m pytest tests/test_split.py  # same checks under pytest

Inputs are small integers stored as float32, so results are exact.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

TIMEOUT_MS = 20000
COUNTS = [1, 1000, 65536 + 3, 1 << 20]


def make(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, shape, generator=gen, dtype=torch.float32).cuda()


def root_ref(coll, comms, x, root=0):
    """Reference output of `coll` on every communicator, by rank of the root communicator."""
    outs = {}
    for g in comms:
        rows = x[g.root_ranks]
        n = g.n_ranks
        if coll == "all_reduce":
            out = rows.sum(0, keepdim=True).expand(n, -1)
        elif coll == "all_gather":
            out = rows.reshape(1, -1).expand(n, -1)
        elif coll == "reduce_scatter":
            out = rows.sum(0).reshape(n, -1)
        elif coll == "broadcast":
            out = rows[root:root + 1].expand(n, -1)
        for i, r in enumerate(g.root_ranks):
            outs[r] = out[i]
    return outs


def run_grouped(coll, comms, count, algo, proto, seed, root=0):
    """Run `coll` on all communicators in one group call; return (ok, detail, ranks_in_launch)."""
    W = comms[0].root_n_ranks
    n = comms[0].n_ranks
    if coll == "all_gather":
        x, y = make((W, count), seed), torch.full((W, n * count), float("nan"), device="cuda")
    elif coll == "reduce_scatter":
        x, y = make((W, n * count), seed), torch.full((W, count), float("nan"), device="cuda")
    else:
        x = make((W, count), seed)
        y = torch.full_like(x, float("nan"))
    kw = dict(algo=algo, proto=proto)
    if coll == "broadcast":
        kw["root"] = root
    getattr(smccl, coll)(comms, x, y, **kw)
    smccl.wait(comms, TIMEOUT_MS)
    ref = root_ref(coll, comms, x, root)
    for g in comms:
        for r in g.root_ranks:
            bad = y[r] != ref[r]
            if bad.any():
                i = int(bad.nonzero()[0])
                return False, f"root rank {r}: {int(bad.sum())} mismatches, first at {i}", 0
    return True, "", comms[0].last_launch()["ranks"]


def combos(coll, local_ranks):
    algos = ["ring", "tree"] if coll == "all_reduce" else ["ring"]
    out = [(a, p) for a in algos for p in ("simple", "ll", "ll128")]
    if coll in ("all_gather", "reduce_scatter") and local_ranks == 1:
        out.append(("pat", "simple"))
    return out


def check_node_local(log):
    """nRanks=8, localRanks=4, split by node and by localRank: every collective, fused across communicators."""
    fails = []
    comm = smccl.Comm(8, n_channels=1, local_ranks=4)
    by_node = comm.split(color=comm.node)
    by_local = comm.split(color=comm.local_rank)
    assert [g.root_ranks for g in by_node] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert [g.root_ranks for g in by_local] == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert [g.local_ranks for g in by_node] == [4, 4] and [g.local_ranks for g in by_local] == [1] * 4
    for name, comms in (("by node", by_node), ("by localRank", by_local)):
        for coll in ("all_reduce", "all_gather", "reduce_scatter", "broadcast"):
            for algo, proto in combos(coll, comms[0].local_ranks):
                res = []
                for count in COUNTS:
                    root = count % comms[0].n_ranks if coll == "broadcast" else 0
                    ok, detail, ranks = run_grouped(coll, comms, count, algo, proto, seed=count, root=root)
                    if ok and ranks != 8:
                        ok, detail = False, f"expected one launch over 8 ranks, got {ranks}"
                    res.append("ok" if ok else "FAIL")
                    if not ok:
                        fails.append(f"{name} {coll} {algo}/{proto} count={count}: {detail}")
                log(f"{name:12s}  {coll:14s} {algo:4s}/{proto:6s}  " + " ".join(res))
    return fails


def check_same_comm_ordered(log):
    """Two collectives on the same communicator inside one group call run in order."""
    comm = smccl.Comm(8, local_ranks=4)
    by_node = comm.split(color=comm.node)
    x = make((8, 4096), 1)
    y, z = torch.empty_like(x), torch.empty_like(x)
    with smccl.group():
        for g in by_node:
            g.all_reduce(g.rows(x), g.rows(y))
        for g in by_node:
            g.all_reduce(g.rows(y), g.rows(z))
    smccl.wait(by_node, TIMEOUT_MS)
    ref = torch.cat([x[:4].sum(0, keepdim=True).expand(4, -1), x[4:].sum(0, keepdim=True).expand(4, -1)]) * 4
    ok = torch.equal(z, ref)
    log(f"same communicator twice in one group call: {'ok' if ok else 'FAIL'}")
    return [] if ok else ["same communicator twice: second all-reduce did not see the first one's output"]


def check_capacity_split(log):
    """Communicators that do not fit in one cooperative launch are spread over several."""
    comm = smccl.Comm(24, n_channels=4, local_ranks=4)
    comms = comm.split(color=comm.node)  # 6 communicators x 4 ranks x 4 channels
    ok, detail, ranks = run_grouped("all_reduce", comms, 1 << 22, "ring", "simple", seed=3)
    launch = comms[0].last_launch()
    ok = ok and launch["channels"] == 4 and ranks < 24
    log(f"capacity split (96 CTAs > 48 SMs): {'ok' if ok else 'FAIL'}  last launch {launch}")
    return [] if ok else [f"capacity split: {detail or launch}"]


def check_mixed(log):
    """Different collectives and streams in one group call; split of a split; key and SPLIT_NOCOLOR."""
    fails = []
    comm = smccl.Comm(8, local_ranks=4)
    by_node = comm.split(color=comm.node)
    by_local = comm.split(color=comm.local_rank)
    s2 = torch.cuda.Stream()
    a, b = make((8, 5000), 4), make((8, 3000), 5)
    ya, yb = torch.empty_like(a), torch.empty(8, 2 * 3000, device="cuda")
    torch.cuda.synchronize()
    with smccl.group():
        for g in by_node:
            g.all_reduce(g.rows(a), g.rows(ya))
        for g in by_local:
            g.all_gather(g.rows(b), g.rows(yb), stream=s2)
    smccl.wait(by_node, TIMEOUT_MS)
    smccl.wait(by_local, TIMEOUT_MS, stream=s2)
    ra, rb = root_ref("all_reduce", by_node, a), root_ref("all_gather", by_local, b)
    ok = all(torch.equal(ya[r], ra[r]) and torch.equal(yb[r], rb[r]) for r in range(8))
    log(f"all_reduce by node + all_gather by localRank (second stream), one group call: {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("mixed group call gave wrong results")
    # Split of a split: node 1's communicator into pairs; root ranks follow through.
    pairs = by_node[1].split(color=[0, 0, 1, 1])
    ok = [p.root_ranks for p in pairs] == [[4, 5], [6, 7]]
    x = make((8, 777), 6)
    y = torch.zeros_like(x)
    smccl.all_reduce(pairs, x, y)
    smccl.wait(pairs, TIMEOUT_MS)
    ref = root_ref("all_reduce", pairs, x)
    ok = ok and all(torch.equal(y[r], ref[r]) for r in range(4, 8)) and not y[:4].any()
    log(f"split of a split, node 1 into pairs: {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("split of a split gave wrong ranks or results")
    # key reverses rank order inside each node; SPLIT_NOCOLOR leaves ranks 3 and 7 out.
    color = [n if l != 3 else smccl.SPLIT_NOCOLOR for n, l in zip(comm.node, comm.local_rank)]
    rev = comm.split(color=color, key=[-r for r in range(8)])
    ok = [g.root_ranks for g in rev] == [[2, 1, 0], [6, 5, 4]]
    x = make((8, 1000), 7)
    y = torch.zeros_like(x)
    smccl.broadcast(rev, x, y, root=0)
    smccl.wait(rev, TIMEOUT_MS)
    ok = ok and all(torch.equal(y[r], x[2]) for r in (0, 1, 2)) and all(torch.equal(y[r], x[6]) for r in (4, 5, 6))
    ok = ok and not y[3].any() and not y[7].any()
    log(f"split with key (reversed order) and SPLIT_NOCOLOR: {'ok' if ok else 'FAIL'}")
    if not ok:
        fails.append("split with key / SPLIT_NOCOLOR gave wrong ranks or results")
    return fails


def check_errors(log):
    comm = smccl.Comm(8, local_ranks=4)
    fails = []
    # Ranks 0, 1 (node 0) and 4 (node 1) in one communicator.
    sel = [0, 0, -1, -1, 0, -1, -1, -1]
    for key, why in (([0, 2, 0, 0, 1, 0, 0, 0], "key interleaves nodes: order 0, 4, 1"),
                     (None, "uneven nodes: 2 ranks from node 0, 1 from node 1")):
        try:
            comm.split(color=sel, key=key)
            fails.append(f"split ({why}) did not fail")
        except smccl.SmcclError as e:
            log(f"split, {why}: rejected ({e})")
    return fails


CHECKS = [check_node_local, check_same_comm_ordered, check_capacity_split, check_mixed, check_errors]


def _run(check):
    return check(lambda *_: None)


def test_node_local():
    assert not _run(check_node_local)


def test_same_comm_ordered():
    assert not _run(check_same_comm_ordered)


def test_capacity_split():
    assert not _run(check_capacity_split)


def test_mixed():
    assert not _run(check_mixed)


def test_errors():
    assert not _run(check_errors)


if __name__ == "__main__":
    fails = []
    for c in CHECKS:
        fails += c(lambda s: print(s, flush=True))
    print(f"\n{len(fails)} failures")
    for f in fails:
        print(f)
    sys.exit(1 if fails else 0)

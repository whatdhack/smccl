"""Correctness of smccl collectives against torch references.

Inputs are small integers stored as float32, so sums are exact for any
reduction order and results are compared for equality.

    python tests/test_collectives.py                                  # full sweep, table output
    python tests/test_collectives.py --coll all_reduce                # one collective
    python tests/test_collectives.py --coll all_gather reduce_scatter # several
    python -m pytest tests/test_collectives.py                        # full sweep under pytest
"""
import argparse
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

COLLS = ["all_reduce", "all_gather", "reduce_scatter", "broadcast", "reduce"]
COUNTS = [1, 7, 1000, 65536 + 3, 1 << 20, (1 << 22) + 5]
PROTOS = ["simple", "ll", "ll128"]
TIMEOUT_MS = 20000


def make(shape, gen):
    return torch.randint(-8, 8, shape, generator=gen, dtype=torch.float32).cuda()


def run_case(comm, coll, algo, proto, count, n_channels=0, root=0, seed=0):
    """Run one collective; return (ok, detail)."""
    N = comm.n_ranks
    gen = torch.Generator().manual_seed(seed)
    kw = dict(algo=algo, proto=proto, n_channels=n_channels)
    if coll == "all_reduce":
        x = make((N, count), gen)
        y = torch.full_like(x, float("nan"))
        comm.all_reduce(x, y, **kw)
        ref = x.sum(0, keepdim=True).expand(N, -1)
    elif coll == "all_gather":
        x = make((N, count), gen)
        y = torch.full((N, N * count), float("nan"), device="cuda")
        comm.all_gather(x, y, **kw)
        ref = x.reshape(1, -1).expand(N, -1)
    elif coll == "reduce_scatter":
        x = make((N, N * count), gen)
        y = torch.full((N, count), float("nan"), device="cuda")
        comm.reduce_scatter(x, y, **kw)
        ref = x.sum(0).reshape(N, count)
    elif coll == "broadcast":
        x = make((N, count), gen)
        y = torch.full_like(x, float("nan"))
        comm.broadcast(x, y, root=root, **kw)
        ref = x[root:root + 1].expand(N, -1)
    elif coll == "reduce":
        x = make((N, count), gen)
        y = torch.full_like(x, float("nan"))
        comm.reduce(x, y, root=root, **kw)
        y, ref = y[root:root + 1], x.sum(0, keepdim=True)  # only root's output is defined
    else:
        raise ValueError(coll)
    comm.wait(TIMEOUT_MS)
    bad = (y != ref)
    if bad.any():
        idx = bad.nonzero()[0].tolist()
        return False, f"{int(bad.sum())} mismatches, first at {idx}: got {y[tuple(idx)].item()} want {ref[tuple(idx)].item()}"
    return True, ""


def cases(local_ranks, colls=COLLS):
    for coll in colls:
        algos = ["ring", "tree"] if coll == "all_reduce" else ["ring"]
        for algo, proto in itertools.product(algos, PROTOS):
            yield coll, algo, proto
        # PAT: AllGather/ReduceScatter, Simple only, one rank per node.
        if coll in ("all_gather", "reduce_scatter") and local_ranks == 1:
            yield coll, "pat", "simple"


# Communicator shapes: (nRanks, nChannels, localRanks)
SHAPES = [(1, 1, 1), (2, 1, 2), (4, 1, 4), (8, 1, 8), (8, 2, 4), (12, 4, 4), (24, 2, 6), (48, 1, 8),
          (8, 1, 1), (13, 1, 1), (16, 2, 1)]


def test_sweep():
    failures = sweep(verbose=False)
    assert not failures, "\n".join(failures)


def sweep(verbose=True, colls=COLLS):
    failures = []
    for (n_ranks, n_channels, local_ranks) in SHAPES:
        comm = smccl.Comm(n_ranks, n_channels=n_channels, local_ranks=local_ranks)
        shape = f"nRanks={n_ranks:2d} nChannels={n_channels} localRanks={local_ranks}"
        for coll, algo, proto in cases(local_ranks, colls):
            counts = COUNTS if n_ranks <= 8 else COUNTS[:5]
            results = []
            for count in counts:
                root = (count % n_ranks) if coll in ("broadcast", "reduce") else 0
                ok, detail = run_case(comm, coll, algo, proto, count, root=root, seed=count)
                results.append("ok" if ok else "FAIL")
                if not ok:
                    failures.append(f"{shape}  {coll} {algo}/{proto} count={count}: {detail}")
            if verbose:
                print(f"{shape}  {coll:14s} {algo:4s}/{proto:6s}  " + " ".join(results), flush=True)
        comm.close()
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Correctness of smccl collectives against torch.")
    ap.add_argument("--coll", nargs="+", choices=COLLS, default=COLLS, metavar="COLL",
                    help="collectives to test (default: all): " + ", ".join(COLLS))
    args = ap.parse_args()
    colls = [c for c in COLLS if c in args.coll]  # standard order, no duplicates
    fails = sweep(colls=colls)
    print(f"\n{len(fails)} failures")
    for f in fails:
        print(f)
    sys.exit(1 if fails else 0)

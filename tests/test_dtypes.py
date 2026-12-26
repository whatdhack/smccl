"""Every data type and reduction operator of smccl, against numpy references.

Inputs are chosen so that the result does not depend on the reduction order,
and results are compared for equality:
  - integers: sum and prod wrap modulo 2^bits (prod on odd values, which stay
    odd), min and max on the full range, avg on values whose sum does not wrap
    (truncated toward zero, as NCCL's SumPostDiv);
  - floating point: small integers (sum, min, max), powers of two (prod), and
    small integers divided by a power-of-two nRanks (avg: NCCL multiplies each
    input by 1/nRanks, then sums). With nRanks not a power of two, avg is
    compared within a tolerance.
AllGather and Broadcast move bytes, so they are checked once per data type.

    python tests/test_dtypes.py                     # full sweep, table output
    python tests/test_dtypes.py --dtype bfloat16    # one data type
    python -m pytest tests/test_dtypes.py
"""
import argparse
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

TIMEOUT_MS = 20000
DTYPES = {"int8": torch.int8, "uint8": torch.uint8, "int32": torch.int32, "uint32": torch.uint32,
          "int64": torch.int64, "uint64": torch.uint64, "float16": torch.float16, "float32": torch.float32,
          "float64": torch.float64, "bfloat16": torch.bfloat16, "float8_e4m3": torch.float8_e4m3fn,
          "float8_e5m2": torch.float8_e5m2}
NP_INT = {torch.int8: np.int8, torch.uint8: np.uint8, torch.int32: np.int32, torch.uint32: np.uint32,
          torch.int64: np.int64, torch.uint64: np.uint64}
OPS = ["sum", "prod", "max", "min", "avg"]
PROTOS = ["simple", "ll", "ll128"]
COUNTS = [1, 7, 1000, 65536 + 3]
# Communicator shapes (nRanks, nChannels, localRanks); localRanks == 1 adds PAT.
SHAPES = [(2, 1, 2), (8, 2, 4), (4, 1, 1), (6, 1, 3)]


def fp8_supported():
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor >= 90


def is_int(dt):
    return dt in NP_INT


def inputs(dt, op, shape, n, rng):
    """Inputs as a numpy array: integers in the type itself, floats as float64 values exact in dt."""
    if is_int(dt):
        npt = NP_INT[dt]
        info = np.iinfo(npt)
        if op == "avg":
            lo, hi = (info.min // n, info.max // n) if info.min < 0 else (0, info.max // n)
            lo, hi = max(lo, -1000), min(hi, 1000)
            return rng.integers(lo, hi + 1, shape, dtype=np.int64).astype(npt)
        x = rng.integers(info.min, info.max, shape, dtype=npt, endpoint=True)
        return x | npt(1) if op == "prod" else x
    small = 1 if dt in (torch.float8_e4m3fn, torch.float8_e5m2) else 8
    if op == "prod":
        return rng.choice([-1.0, 1.0, 2.0, 0.5], shape)
    if op == "avg":
        return rng.integers(-small, small + 1, shape).astype(np.float64)
    return rng.integers(-small, small, shape, endpoint=True).astype(np.float64)


def to_gpu(a, dt):
    if is_int(dt):
        return torch.from_numpy(np.ascontiguousarray(a)).cuda()
    return torch.from_numpy(a).to(torch.float64).to(dt).cuda()


def from_gpu(t):
    if is_int(t.dtype):
        return t.cpu().numpy()
    return t.to(torch.float64).cpu().numpy()


def reduce_ref(x, dt, op, n):
    """Reduction over axis 0 of the numpy inputs, as the result in dt (floats returned as float64)."""
    if is_int(dt):
        npt = NP_INT[dt]
        w = x.astype(np.int64) if np.iinfo(npt).min < 0 or np.dtype(npt).itemsize < 8 else x.astype(np.uint64)
        if op == "sum":
            r = w.sum(0, dtype=w.dtype)
        elif op == "prod":
            r = w.prod(0, dtype=w.dtype)
        elif op == "max":
            r = x.max(0)
        elif op == "min":
            r = x.min(0)
        else:  # avg: truncated toward zero
            s = x.astype(np.int64).sum(0)
            r = np.sign(s) * (np.abs(s) // n)
        return r.astype(npt)
    if op == "sum":
        return x.sum(0)
    if op == "prod":
        return x.prod(0)
    if op == "max":
        return x.max(0)
    if op == "min":
        return x.min(0)
    return (x / n).sum(0)  # avg


def compare(y, ref, dt, op, n):
    if not is_int(dt):
        ref = torch.from_numpy(ref).to(dt).to(torch.float64).numpy()  # rounding of an exact result to dt
        if op == "avg" and n & (n - 1):
            eps = float(torch.finfo(dt).eps)
            bad = np.abs(y - ref) > 4 * n * eps * np.maximum(np.abs(ref), 1)
            return bad
    return y != ref


def run_case(comm, coll, dt, op, algo, proto, count, root, seed):
    n = comm.n_ranks
    rng = np.random.default_rng(seed)
    kw = dict(algo=algo, proto=proto)
    if coll in ("all_reduce", "reduce"):
        x = inputs(dt, op, (n, count), n, rng)
        ref = np.broadcast_to(reduce_ref(x, dt, op, n), (n, count))
        xs, ys = to_gpu(x, dt), torch.zeros((n, count), dtype=dt, device="cuda")
        getattr(comm, coll)(xs, ys, op=op, **({"root": root} if coll == "reduce" else {}), **kw)
        if coll == "reduce":
            ref = ref[root:root + 1]
    elif coll == "reduce_scatter":
        x = inputs(dt, op, (n, n * count), n, rng)
        ref = reduce_ref(x, dt, op, n).reshape(n, count)
        xs, ys = to_gpu(x, dt), torch.zeros((n, count), dtype=dt, device="cuda")
        comm.reduce_scatter(xs, ys, op=op, **kw)
    elif coll == "all_gather":
        x = inputs(dt, "max", (n, count), n, rng)
        ref = np.broadcast_to(x.reshape(1, -1), (n, n * count))
        xs, ys = to_gpu(x, dt), torch.zeros((n, n * count), dtype=dt, device="cuda")
        comm.all_gather(xs, ys, **kw)
    elif coll == "broadcast":
        x = inputs(dt, "max", (n, count), n, rng)
        ref = np.broadcast_to(x[root:root + 1], (n, count))
        xs, ys = to_gpu(x, dt), torch.zeros((n, count), dtype=dt, device="cuda")
        comm.broadcast(xs, ys, root=root, **kw)
    comm.wait(TIMEOUT_MS)
    y = from_gpu(ys)
    if coll == "reduce":
        y = y[root:root + 1]
    if not is_int(dt) and coll in ("all_gather", "broadcast"):
        ref = torch.from_numpy(np.ascontiguousarray(ref)).to(dt).to(torch.float64).numpy()
    bad = compare(y, ref, dt, op, n)
    if bad.any():
        idx = tuple(np.argwhere(bad)[0])
        return False, f"{int(bad.sum())} mismatches, first at {list(idx)}: got {y[idx]} want {ref[idx]}"
    return True, ""


def cases(local_ranks, dtypes):
    for name in dtypes:
        dt = DTYPES[name]
        for coll in ("all_reduce", "reduce_scatter", "reduce"):
            algos = ["ring", "tree"] if coll == "all_reduce" else ["ring"]
            pairs = list(itertools.product(algos, PROTOS))
            if coll == "reduce_scatter" and local_ranks == 1:
                pairs.append(("pat", "simple"))
            for op in OPS:
                for algo, proto in pairs:
                    if algo == "pat" and op == "avg":
                        continue  # rejected: NCCL's PAT reduce-scatter does not apply avg (test_pat_avg_rejected)
                    yield name, dt, coll, op, algo, proto
        for coll in ("all_gather", "broadcast"):
            pairs = [("ring", p) for p in PROTOS] + ([("pat", "simple")] if coll == "all_gather" and local_ranks == 1 else [])
            for algo, proto in pairs:
                yield name, dt, coll, "-", algo, proto


def sweep(dtypes, verbose=True):
    if not fp8_supported():
        dtypes = [d for d in dtypes if not d.startswith("float8")]
    failures = []
    for n_ranks, n_channels, local_ranks in SHAPES:
        comm = smccl.Comm(n_ranks, n_channels=n_channels, local_ranks=local_ranks)
        shape = f"nRanks={n_ranks} nChannels={n_channels} localRanks={local_ranks}"
        for name, dt, coll, op, algo, proto in cases(local_ranks, dtypes):
            results = []
            for count in COUNTS:
                root = count % n_ranks
                ok, detail = run_case(comm, coll, dt, op, algo, proto, count, root, seed=count)
                results.append("ok" if ok else "FAIL")
                if not ok:
                    failures.append(f"{shape}  {name} {coll} {op} {algo}/{proto} count={count}: {detail}")
            if verbose:
                print(f"{shape}  {name:11s} {coll:14s} {op:4s} {algo:4s}/{proto:6s}  " + " ".join(results),
                      flush=True)
        comm.close()
    return failures


def test_pat_avg_rejected():
    comm = smccl.Comm(4, local_ranks=1)
    x = torch.ones(4, 4 * 8, device="cuda")
    y = torch.zeros(4, 8, device="cuda")
    try:
        comm.reduce_scatter(x, y, algo="pat", op="avg")
    except smccl.SmcclError as e:
        assert "PAT does not apply ncclAvg" in str(e)
    else:
        raise AssertionError("PAT reduce-scatter with avg was accepted")
    comm.close()


def test_dtypes():
    failures = sweep(list(DTYPES), verbose=False)
    assert not failures, "\n".join(failures[:50])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="smccl data types and reduction operators against numpy.")
    ap.add_argument("--dtype", nargs="+", choices=list(DTYPES), default=list(DTYPES), metavar="DTYPE",
                    help="data types (default: all): " + ", ".join(DTYPES))
    args = ap.parse_args()
    test_pat_avg_rejected()
    fails = sweep([d for d in DTYPES if d in args.dtype])
    print(f"\n{len(fails)} failures")
    for f in fails[:100]:
        print(f)
    sys.exit(1 if fails else 0)

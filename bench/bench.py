"""Bandwidth/latency sweep in the format of nccl-tests.

    python bench/bench.py --ranks 8 --channels 1 --local-ranks 8 --coll all_reduce

Size is bytes per rank as nccl-tests defines it: count*4 for all_reduce,
broadcast and reduce; the full receive buffer for all_gather; the full send
buffer for reduce_scatter. busbw uses the nccl-tests factors.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

BUS_FACTOR = {
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "all_gather": lambda n: (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
    "broadcast": lambda n: 1.0,
    "reduce": lambda n: 1.0,
}


def buffers(coll, N, size_bytes):
    """Allocate send/recv for a given nccl-tests size; return (send, recv, count)."""
    elems = max(1, size_bytes // 4)
    if coll in ("all_gather", "reduce_scatter"):
        per = max(1, elems // N)
        big, small = torch.ones(N, N * per, device="cuda"), torch.ones(N, per, device="cuda")
        return (small, big) if coll == "all_gather" else (big, small)
    return torch.ones(N, elems, device="cuda"), torch.ones(N, elems, device="cuda")


def time_one(comm, coll, send, recv, algo, proto, iters, warmup):
    fn = getattr(comm, coll)
    for _ in range(warmup):
        fn(send, recv, algo=algo, proto=proto)
    comm.wait(60000)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(send, recv, algo=algo, proto=proto)
    end.record()
    comm.wait(60000)
    return start.elapsed_time(end) * 1e3 / iters  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--local-ranks", type=int, default=None, help="ranks per node (NCCL localRanks); default: all")
    ap.add_argument("--coll", default="all_reduce", choices=list(BUS_FACTOR))
    ap.add_argument("--min-bytes", type=int, default=8)
    ap.add_argument("--max-bytes", type=int, default=1 << 27)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    N = args.ranks
    comm = smccl.Comm(N, n_channels=args.channels, local_ranks=args.local_ranks)
    combos = [("ring", p) for p in ("ll", "ll128", "simple")]
    if args.coll == "all_reduce":
        combos += [("tree", p) for p in ("ll", "ll128", "simple")]
    if args.coll in ("all_gather", "reduce_scatter") and args.local_ranks == 1:
        combos += [("pat", "simple")]
    print(f"# {args.coll}  nRanks={N} nChannels={args.channels} localRanks={args.local_ranks or N}")
    print(f"# {'size(B)':>11s} " + " ".join(f"{a + '/' + p:>22s}" for a, p in combos))
    print(f"# {'':>11s} " + " ".join(f"{'time(us)  busbw(GB/s)':>22s}" for _ in combos))
    size = args.min_bytes
    while size <= args.max_bytes:
        send, recv = buffers(args.coll, N, size)
        row = []
        for algo, proto in combos:
            t = time_one(comm, args.coll, send, recv, algo, proto, args.iters, args.warmup)
            busbw = size / (t * 1e-6) / 1e9 * BUS_FACTOR[args.coll](N)
            row.append(f"{t:10.1f} {busbw:11.2f}")
        print(f"  {size:11d} " + " ".join(f"{c:>22s}" for c in row), flush=True)
        size *= 4
    comm.close()


if __name__ == "__main__":
    main()

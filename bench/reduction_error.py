"""bf16 all-reduce error per algorithm and protocol, against the exact sum.

    python bench/reduction_error.py                    # 8 ranks (one node) and 16 (2 nodes of 8)
    python bench/reduction_error.py --dtype float16 --json out.json

Every rank contributes count values drawn from N(0, 1) and rounded to the data
type; the exact sum of those values is computed in float64. NCCL reduces in
the data type: each rank adds its value to the partial sum it receives and
rounds before passing it on, so the error depends on how many roundings an
element sees and in which order (ring: a chain over all ranks; tree: a chain
inside each node, then the tree across nodes). Reported per algorithm and
protocol, over all elements:

  rms rel   RMS of (result - exact) / RMS of exact
  ulp mean  mean |result - exact| in units of the last place, in the data
  ulp max   type, of max(|exact|, RMS of exact) (so that sums that cancel to
            near zero are not measured in their own tiny ulp); rounding the
            exact sum once gives at most 0.5

Baselines on the same inputs: "round once" (the exact sum rounded to the data
type: the best any reduction can do), "fp32 then round" (smccl's fp32
all-reduce, ring/simple, of the same values, then rounded) and "sequential"
(rank 0 + rank 1 + ... in the data type, rounding after every add).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

PAIRS = [("ring", "simple"), ("ring", "ll"), ("ring", "ll128"), ("tree", "simple"), ("tree", "ll"), ("tree", "ll128")]
MANTISSA = {torch.bfloat16: 8, torch.float16: 11, torch.float32: 24}  # significand bits, implicit bit included


def ulp(x, dt):
    """Spacing of dt at |x| (float64), for normal numbers."""
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - (MANTISSA[dt] - 1))


def stats(y, exact, dt):
    e = y.double() - exact
    # ulp at max(|exact|, RMS of exact): near-zero sums (cancellation) would otherwise
    # be measured in their own tiny ulp.
    rms = exact.pow(2).mean().sqrt()
    u = e.abs() / ulp(torch.maximum(exact.abs(), rms), dt)
    return dict(rms_rel=(e.pow(2).mean().sqrt() / exact.pow(2).mean().sqrt()).item(),
                ulp_mean=u.mean().item(), ulp_max=u.max().item())


def run(n, local, count, dt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, count, device="cuda", generator=g).to(dt)
    exact = x.double().sum(0)
    rows = [dict(method="round once", **stats(exact.to(dt), exact, dt)),
            dict(method="sequential", **stats(_sequential(x), exact, dt))]
    comm = smccl.Comm(n, local_ranks=local)
    y32 = torch.empty(n, count, device="cuda")
    comm.all_reduce(x.float(), y32)
    comm.wait()
    rows.append(dict(method="fp32 then round", **stats(y32[0].to(dt), exact, dt)))
    for algo, proto in PAIRS:
        y = torch.empty_like(x)
        comm.all_reduce(x, y, algo=algo, proto=proto)
        comm.wait()
        same = bool((y == y[0]).all().item())  # every rank gets the same bits
        rows.append(dict(method=f"{algo}/{proto}", ranks_agree=same, **stats(y[0], exact, dt)))
    comm.close()
    return rows


def _sequential(x):
    acc = x[0].clone()
    for r in range(1, x.shape[0]):
        acc = acc + x[r]          # rounds to x's dtype after every add
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--count", type=int, default=1 << 22)
    ap.add_argument("--shapes", nargs="+", default=["8x8", "16x8"], help="nRanks x localRanks")
    ap.add_argument("--json")
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    out = []
    for s in a.shapes:
        n, local = map(int, s.split("x"))
        rows = run(n, local, a.count, dt)
        print(f"\n{a.dtype} all-reduce, {n} ranks, {n // local} node(s) of {local}, {a.count} elements of N(0, 1) per rank")
        print("| method | rms rel | ulp mean | ulp max | ranks agree |")
        print("|---|---|---|---|---|")
        for r in rows:
            agree = "" if "ranks_agree" not in r else ("yes" if r["ranks_agree"] else "NO")
            print(f"| {r['method']} | {r['rms_rel']:.2e} | {r['ulp_mean']:.3f} | {r['ulp_max']:.2f} | {agree} |")
            out.append(dict(dtype=a.dtype, ranks=n, local_ranks=local, count=a.count, **r))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

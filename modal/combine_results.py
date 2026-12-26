"""Combine NCCL and smccl runs from a nccl_perf_modal.py results file into one table.

    python modal/combine_results.py modal/results/nccl_perf_B200_<stamp>.txt

Writes <stem>_combined.csv, <stem>_combined.md and <stem>_combined.json next to
the input: one row per (collective, ranks, protocol, channels, size) with
NCCL's and smccl's time and busbw and their ratios, and the SMs each uses.

SMs: one NCCL CTA occupies a whole SM (registers and shared memory), and smccl
enforces one CTA per SM, so SMs per GPU = CTAs per GPU. NCCL runs `channels`
CTAs on each of `ranks` GPUs; smccl runs ranks x channels CTAs on one GPU.
These are the pinned counts. all_channels_est says whether a call of that size
uses all of them on both sides: NCCL's tuner drops channels while
nBytes < channels x threads x (64 B Simple, 8 B LL x nRanks, 8 B LL128), and both
sides drop them below 32 KB of traffic per channel (nccl_notes.md, section 3).
The tuner rule is from NCCL's tuning code, which is not vendored, so this is
an estimate.
"""
import csv
import json
import pathlib
import re
import sys

NT = {"Simple": 544, "LL": 512, "LL128": 640}  # threads per CTA, ring
THR = {"Simple": 64, "LL": 8, "LL128": 8}       # tuner bytes per thread


def all_channels_est(coll, ranks, proto, channels, size, count):
    thr = THR[proto] * (ranks if proto == "LL" else 1)
    traffic = count * 4 * (2 if coll == "all_reduce" else ranks)
    return size >= channels * NT[proto] * thr and traffic >= channels * (32 << 10)


RUN = re.compile(r"^==== (NCCL|smccl)\b.*?(\d+) (?:GPUs|ranks), (\w+)/(\w+), (\d+) channels")


def parse(path):
    """{(impl, ranks, algo, proto, channels): {(coll, size): (count, time_us, algbw, busbw)}}"""
    runs, cur = {}, None
    for line in pathlib.Path(path).read_text().splitlines():
        m = RUN.match(line)
        if m:
            impl, ranks, algo, proto, ch = m.groups()
            cur = runs.setdefault((impl, int(ranks), algo, proto, int(ch)), {})
        elif line.startswith("# Comparison"):
            cur = None
        elif cur is not None and line.startswith("csv,"):
            _, coll, size, count, t, algbw, busbw = line.split(",")
            cur[(coll, int(size))] = (int(count), float(t), float(algbw), float(busbw))
    return runs


def combine(runs):
    rows = []
    for (impl, ranks, algo, proto, ch), data in sorted(runs.items()):
        if impl != "NCCL":
            continue
        other = runs.get(("smccl", ranks, algo, proto, ch), {})
        for (coll, size), (count, t, algbw, busbw) in sorted(data.items()):
            o = other.get((coll, size))
            rows.append({
                "collective": coll, "ranks": ranks, "algo": algo, "proto": proto, "channels": ch,
                "size_bytes": size, "count": count,
                "nccl_time_us": t, "smccl_time_us": o[1] if o else None,
                "nccl_busbw_gbs": busbw, "smccl_busbw_gbs": o[3] if o else None,
                "time_ratio": round(o[1] / t, 3) if o and t else None,          # smccl / NCCL; > 1 is slower
                "busbw_ratio": round(o[3] / busbw, 3) if o and busbw else None,  # smccl / NCCL; < 1 is slower
                "nccl_gpus": ranks, "nccl_sms_per_gpu": ch,
                "smccl_gpus": 1, "smccl_sms_per_gpu": ranks * ch,
                "all_channels_est": all_channels_est(coll, ranks, proto, ch, size, count),
            })
    order = {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 2, "broadcast": 3}
    rows.sort(key=lambda r: (order.get(r["collective"], 9), r["ranks"], r["proto"], r["channels"], r["size_bytes"]))
    return rows


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main(path):
    rows = combine(parse(path))
    stem = pathlib.Path(path).with_suffix("")
    out = pathlib.Path(f"{stem}_combined")
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| collective | ranks | proto | channels | size (B) | NCCL time (us) | smccl time (us) | time smccl/NCCL "
          "| NCCL busbw (GB/s) | smccl busbw (GB/s) | busbw smccl/NCCL | NCCL SMs per GPU | smccl SMs per GPU "
          "| every channel (est.) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['collective']} | {r['ranks']} | {r['proto']} | {r['channels']} | {r['size_bytes']} | "
                  f"{fmt(r['nccl_time_us'], 1)} | {fmt(r['smccl_time_us'], 1)} | {fmt(r['time_ratio'])} | "
                  f"{fmt(r['nccl_busbw_gbs'])} | {fmt(r['smccl_busbw_gbs'])} | {fmt(r['busbw_ratio'])} | "
                  f"{r['nccl_sms_per_gpu']} x {r['nccl_gpus']} GPUs | {r['smccl_sms_per_gpu']} x 1 GPU | "
                  f"{'yes' if r['all_channels_est'] else 'no'} |")
    pathlib.Path(f"{out}.md").write_text("\n".join(md) + "\n")
    pathlib.Path(f"{out}.json").write_text(json.dumps(rows))
    missing = sum(1 for r in rows if r["smccl_time_us"] is None)
    print(f"{len(rows)} rows ({missing} without a smccl result) -> {out}.csv, .md, .json")


if __name__ == "__main__":
    main(sys.argv[1])

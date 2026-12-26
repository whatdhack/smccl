"""Figures for the SMCCL paper, from the raw results in modal/results/.

python -I paper/figures/make_figures.py [RESULTS_DIR]   (default: ../../modal/results next to this repo checkout)

Writes latency.pdf and calibration.pdf next to this script.
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "modal", "results")

# Categorical slots 1-5 of the dataviz reference palette (light mode), fixed order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARK = ["o", "s", "^", "D", "v"]            # secondary encoding: shape per series
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.4, "lines.markersize": 3.5, "pdf.fonttype": 42,
})


def sections(path):
    """{section title: {coll: [(bytes, time_us, busbw)]}} from an nccl_perf output."""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"^==== (.*) ====", line)
        if m:
            cur = out.setdefault(m.group(1), {})
        elif line.startswith("csv,") and cur is not None:
            _, coll, size, _, t, _, bw = line.strip().split(",")
            cur.setdefault(coll, []).append((int(size), float(t), float(bw)))
    return out


def latency():
    s = sections(os.path.join(RES, "nccl_perf_B200_20261117_024055.txt"))
    series = [
        ("NCCL, 2 GPUs", "NCCL B200, 2 GPUs, Ring/LL, 8 channels, NVLS 0"),
        ("SMCCL, cooperative", "smccl, 1 B200, 2 ranks, Ring/LL, 8 channels"),
        ("SMCCL, green contexts", "smccl (green contexts), 1 B200, 2 ranks, Ring/LL, 8 channels"),
        ("SMCCL, process per rank", "smccl (process per rank, MPS), 1 B200, 2 ranks, Ring/LL, 8 channels"),
        ("SMCCL, process per rank + green",
         "smccl (process per rank, MPS, green contexts), 1 B200, 2 ranks, Ring/LL, 8 channels"),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    for i, (label, key) in enumerate(series):
        pts = [p for p in s[key]["all_reduce"] if p[0] <= 1 << 20]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C[i], marker=MARK[i],
                label=label, zorder=3 + (i == 0))
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 21)
    ax.set_xlabel("bytes per rank")
    ax.set_ylabel("time per call (µs)")
    ax.set_xticks([8, 128, 2048, 32768, 1 << 20])
    ax.set_xticklabels(["8", "128", "2K", "32K", "1M"])
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2,
              handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "latency.pdf"))


def probe(path):
    """{op: [(ctas, reads+writes GB/s per CTA)]} for the local path at unroll 8."""
    out = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 6 and f[0] == "local" and f[1] in ("load-u8", "store-u8", "copy-u8", "reduce-u8"):
            ctas, mem = int(f[2]), float(f[5])
            out.setdefault(f[1][:-3], []).append((ctas, mem / ctas))
    return out


def calibration():
    gpus = [("B200 (HBM3e, 148 SMs)", "membw_B200_20261126_153627.txt"),
            ("GB10 (LPDDR5x, 48 SMs)", "membw_GB10_20261126_153540.txt")]
    ops = [("load", "loads alone"), ("store", "stores alone"), ("copy", "copy"), ("reduce", "reduce")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, (title, fname) in zip(axes, gpus):
        d = probe(os.path.join(RES, fname))
        for i, (op, label) in enumerate(ops):
            pts = sorted(d[op])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C[i], marker=MARK[i], label=label)
        ax.set_xscale("log", base=2)
        ticks = [1, 2, 4, 8, 16, 32, 64, 128] if "B200" in title else [1, 2, 4, 8, 16, 32, 48]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("CTAs (one per SM)")
    axes[0].set_ylabel("reads + writes per CTA (GB/s)")
    axes[0].set_ylim(0, 135)
    axes[1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "calibration.pdf"))


latency()
calibration()

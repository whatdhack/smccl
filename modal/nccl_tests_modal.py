"""nccl-tests on Modal: NCCL on 8 B200s (one node, NVL8) against smccl with 8 ranks on 1 B200.

    pip install modal       # and log in: modal setup
    modal run modal/nccl_tests_modal.py
    modal run modal/nccl_tests_modal.py --channels 16 --protos Simple --colls all_reduce --max-bytes 256M

Both sides run the same nccl-tests source (NCCL_TESTS, default ../nccl-tests),
compiled with the same flags, against NCCL 2.32.3: the nvidia-nccl-cu13 wheel
for NCCL, smccl's libsmccl_nccl.so (NCCL 2.32.3's device code) for smccl. Each
rank is a process, started in nccl-tests' launcher-free mode (NCCL_COMM_ID,
NCCL_TESTS_COMM_RANK / NCCL_TESTS_COMM_NRANKS, -t 1 -g 1): NCCL with one
process per GPU, smccl with all eight on device 0 (NCCL_TESTS_DEVICE=0) under
an MPS daemon.

The cost model is out of the picture, as in nccl_perf_modal.py: every pinned
run fixes the algorithm (NCCL_ALGO), the protocol (NCCL_PROTO) and the
channels per rank (NCCL_MIN_CTAS = NCCL_MAX_CTAS and NCCL_MIN/MAX_NCHANNELS
for NCCL, SMCCL_NCHANNELS for smccl), the same for both, with NVLink SHARP off
(NCCL_NVLS_ENABLE=0). Buffers are not registered (-R 0), so NCCL uses neither
symmetric nor copy-engine kernels. Every result is checked (-c 1).

NCCL also runs once unpinned (its tuner, NVLS allowed) at 8 GB, as NVIDIA's
published reference (NCCL docs/perf/v2.32.3-1.md: all_reduce 846,
all_gather 710, reduce_scatter 689 GB/s busbw on B200 NVL8).

What is not the same, by construction: NCCL's eight ranks each have a B200
(148 SMs, its own HBM, NVLink between them); smccl's eight share one B200's
SMs and HBM, and connectors are in that HBM.

Output: per run, rank 0's nccl-tests output; a side-by-side table per
(collective, protocol, channels); a summary; all in modal/results/.
"""
import os
import pathlib
import re
import subprocess
import time

import modal

GPU = "B200"
ARCH = "sm_100"
N = 8
REPO = pathlib.Path(__file__).resolve().parents[1]
NCCL_TESTS = pathlib.Path(os.environ.get("NCCL_TESTS", REPO.parent / "nccl-tests"))
NCCL_VERSION = "2.32.3"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("make", "g++")
    .pip_install(f"nvidia-nccl-cu13=={NCCL_VERSION}")
    .add_local_dir(REPO, "/root/smccl", ignore=["build", ".git", "**/__pycache__", "modal/results"])
    .add_local_dir(NCCL_TESTS, "/root/nccl-tests", ignore=["build", ".git"])
)
app = modal.App("smccl-nccl-tests", image=image)

SRC, TESTS, WORK = "/root/smccl", "/root/nccl-tests", "/tmp"
GIN_OFF = "-DNCCL_GIN_GDAKI_ENABLE=0 -DNCCL_GIN_EFA_GDA_ENABLE=0 -DNCCL_GIN_GPI_ENABLE=0"  # as smccl's Makefile
COLLS = {"all_reduce": "all_reduce_perf", "all_gather": "all_gather_perf", "reduce_scatter": "reduce_scatter_perf",
         "broadcast": "broadcast_perf", "reduce": "reduce_perf"}
TIMEOUT = 1800


def _run(cmd, env=None, cwd=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed ({r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")
    return r.stdout


def _build_tests(nccl_home, builddir):
    """nccl-tests against nccl_home (include/, lib/libnccl.so), the same flags for NCCL and smccl."""
    env = {**os.environ, "NVCUFLAGS": GIN_OFF, "NVLDFLAGS": f"-Xlinker -rpath={nccl_home}/lib"}
    _run(["make", "-C", f"{TESTS}/src", f"-j{os.cpu_count()}", f"BUILDDIR={builddir}", f"NCCL_HOME={nccl_home}",
          f"NVCC_GENCODE=-gencode=arch=compute_100,code=sm_100"], env=env)
    return builddir


def _nccl_home():
    """The wheel's NCCL as an NCCL_HOME: include/ (with NCCL's device API headers: the wheel's if it has
    them, else smccl's verbatim 2.32.3 copy) and lib/libnccl.so."""
    import nvidia.nccl
    wheel = list(nvidia.nccl.__path__)[0]
    home = f"{WORK}/nccl-home"
    os.makedirs(f"{home}/include", exist_ok=True)
    os.makedirs(f"{home}/lib", exist_ok=True)
    for name in os.listdir(f"{wheel}/include"):
        _link(f"{wheel}/include/{name}", f"{home}/include/{name}")
    for name in ("nccl_device.h", "nccl_device"):
        if not os.path.exists(f"{home}/include/{name}"):
            _link(f"{SRC}/third_party/nccl/src/include/{name}", f"{home}/include/{name}")
    _link(f"{wheel}/lib/libnccl.so.2", f"{home}/lib/libnccl.so")
    _link(f"{wheel}/lib/libnccl.so.2", f"{home}/lib/libnccl.so.2")
    return home


def _link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def _ranks(binary, args, env, n_ranks, device_of):
    """n_ranks processes in nccl-tests' launcher-free mode; rank 0's output, or the failure."""
    procs = []
    for r in range(n_ranks):
        e = {**env, "NCCL_TESTS_COMM_RANK": str(r), "NCCL_TESTS_COMM_NRANKS": str(n_ranks), "LOCAL_RANK": str(r),
             "NCCL_TESTS_DEVICE": str(device_of(r))}
        procs.append(subprocess.Popen([binary, "-t", "1", "-g", "1"] + args, env=e, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    outs = [p.communicate(timeout=TIMEOUT)[0] for p in procs]
    bad = [r for r, p in enumerate(procs) if p.returncode]
    if bad:
        return f"# FAILED: ranks {bad}\n" + "\n".join(f"--- rank {r}\n{outs[r][-3000:]}" for r in bad[:2])
    return outs[0]


def _pinned(algo, proto, channels):
    return {"NCCL_ALGO": algo, "NCCL_PROTO": proto, "NCCL_NVLS_ENABLE": "0", "NCCL_MIN_CTAS": str(channels),
            "NCCL_MAX_CTAS": str(channels), "NCCL_MIN_NCHANNELS": str(channels), "NCCL_MAX_NCHANNELS": str(channels)}


def _args(size_args):
    return size_args + ["-c", "1", "-w", "5", "-n", "20", "-d", "float", "-R", "0"]


@app.function(gpu=f"{GPU}:{N}", cpu=4 * N, timeout=3600)
def nccl_8gpu(runs: list, size_args: list) -> dict:
    builddir = _build_tests(_nccl_home(), f"{WORK}/nccl-tests-nccl")
    out = {}
    port = 29500
    for coll, algo, proto, ch in runs:
        port += 1
        env = {**os.environ, "NCCL_COMM_ID": f"127.0.0.1:{port}", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,ENV",
               **_pinned(algo, proto, ch)}
        out[f"{coll},{algo},{proto},{ch}"] = _ranks(f"{builddir}/{COLLS[coll]}", _args(size_args), env, N, lambda r: r)
    # Unpinned, NVIDIA's reference command line (docs/perf), 8 GB.
    for coll in ("all_reduce", "all_gather", "reduce_scatter"):
        port += 1
        env = {**os.environ, "NCCL_COMM_ID": f"127.0.0.1:{port}"}
        out[f"{coll},default,default,0"] = _ranks(f"{builddir}/{COLLS[coll]}",
                                                  ["-b", "8G", "-e", "8G", "-f", "2", "-w", "5", "-n", "20",
                                                   "-d", "float", "-R", "0", "-c", "1"], env, N, lambda r: r)
    out["_info"] = _run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,memory.total",
                         "--format=csv,noheader"])
    return out


class _Mps:
    """A private MPS daemon for the container's GPU while in the block."""

    def __enter__(self):
        self.env = {"CUDA_MPS_PIPE_DIRECTORY": f"{WORK}/mps/p", "CUDA_MPS_LOG_DIRECTORY": f"{WORK}/mps/l"}
        for d in self.env.values():
            os.makedirs(d, exist_ok=True)
        _run(["nvidia-cuda-mps-control", "-d"], env={**os.environ, **self.env})
        time.sleep(1)
        return self

    def __exit__(self, *exc):
        subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, capture_output=True,
                       env={**os.environ, **self.env})
        time.sleep(1)
        return False


@app.function(gpu=GPU, cpu=4 * N, timeout=3600)
def smccl_1gpu(runs: list, size_args: list) -> dict:
    work = f"{WORK}/smccl"
    _run(["cp", "-r", SRC, work])
    _run(["make", "-C", work, f"ARCH={ARCH}", f"-j{os.cpu_count()}", "build/libsmccl_nccl.so"])
    _run(["make", "-C", work, f"ARCH={ARCH}", f"-j{os.cpu_count()}", "nccl-tests", f"NCCL_TESTS={TESTS}"])
    builddir = f"{work}/build/nccl-tests"
    out = {}
    with _Mps() as mps:
        for i, (coll, algo, proto, ch) in enumerate(runs):
            env = {**os.environ, **mps.env, "SMCCL_PROCS": "1", "NCCL_COMM_ID": f"smccl:mt{i}",
                   "LOCAL_WORLD_SIZE": str(N), "NCCL_ALGO": algo, "NCCL_PROTO": proto, "SMCCL_NCHANNELS": str(ch)}
            out[f"{coll},{algo},{proto},{ch}"] = _ranks(f"{builddir}/{COLLS[coll]}", _args(size_args), env, N,
                                                       lambda r: 0)
    for name in os.listdir("/dev/shm"):
        if name.startswith("smccl_"):
            os.unlink(f"/dev/shm/{name}")
    return out


# ----------------------------------------------------------------------------- report

ROW = re.compile(r"^\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(-?\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)"
                 r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)")


def parse(text):
    """{size: (time_us, busbw, wrong)} out-of-place, from nccl-tests' table."""
    res = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            res[int(m.group(1))] = (float(m.group(6)), float(m.group(8)), m.group(9))
    return res


def _counts(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return [(l, lines.count(l)) for l in dict.fromkeys(lines)]


def side_by_side(nccl, smccl, runs):
    lines = []
    for coll, algo, proto, ch in runs:
        key = f"{coll},{algo},{proto},{ch}"
        a, b = parse(nccl.get(key, "")), parse(smccl.get(key, ""))
        lines.append(f"\n## {coll}, {algo}/{proto}, {ch} channels per rank: time (us) / busbw (GB/s), out-of-place")
        lines.append(f"{'size (B)':>12} {'NCCL 8 x B200':>22} {'smccl 8 ranks, 1 B200':>24} {'smccl/NCCL busbw':>17}")
        for s in sorted(set(a) | set(b)):
            ca = f"{a[s][0]:>10.1f} / {a[s][1]:>8.2f}" if s in a else "-"
            cb = f"{b[s][0]:>10.1f} / {b[s][1]:>8.2f}" if s in b else "-"
            ratio = f"{b[s][1] / a[s][1]:.3f}" if s in a and s in b and a[s][1] else "-"
            lines.append(f"{s:>12} {ca:>22} {cb:>24} {ratio:>17}")
    return "\n".join(lines)


def summary(nccl, smccl, runs):
    lines = [f"{'coll':>15} {'algo/proto':>12} {'ch':>3} | {'small: NCCL us':>14} {'smccl us':>9} | "
             f"{'large: NCCL GB/s':>16} {'smccl GB/s':>10} {'ratio':>6} | wrong (NCCL, smccl)"]
    for coll, algo, proto, ch in runs:
        key = f"{coll},{algo},{proto},{ch}"
        a, b = parse(nccl.get(key, "")), parse(smccl.get(key, ""))
        head = f"{coll:>15} {algo + '/' + proto:>12} {ch:>3} | "
        common = sorted(set(a) & set(b))
        if not common:
            lines.append(head + "missing (see the run's output)")
            continue
        lo, hi = common[0], common[-1]
        wa = sum(int(v[2]) for v in a.values() if v[2].isdigit())
        wb = sum(int(v[2]) for v in b.values() if v[2].isdigit())
        lines.append(head + f"{a[lo][0]:>14.1f} {b[lo][0]:>9.1f} | {a[hi][1]:>16.1f} {b[hi][1]:>10.1f} "
                     f"{b[hi][1] / a[hi][1] if a[hi][1] else 0:>6.3f} | {wa}, {wb}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(channels: str = "4,16", protos: str = "Simple,LL,LL128",
         colls: str = "all_reduce,all_gather,reduce_scatter,broadcast,reduce", min_bytes: str = "8",
         max_bytes: str = "1G", factor: int = 4, tree: bool = True, what: str = "both"):
    """--tree: also all_reduce with Tree. --what: both, nccl or smccl."""
    runs = []
    for coll in colls.split(","):
        algos = ["Ring"] + (["Tree"] if tree and coll == "all_reduce" else [])
        for algo in algos:
            for proto in protos.split(","):
                for ch in (int(c) for c in channels.split(",")):
                    if N * ch > 148:
                        raise SystemExit(f"{N} ranks x {ch} channels exceed the B200's 148 SMs for smccl")
                    runs.append((coll, algo, proto, ch))
    size_args = ["-b", min_bytes, "-e", max_bytes, "-f", str(factor)]
    calls = {}
    if what in ("both", "nccl"):
        calls["nccl"] = nccl_8gpu.spawn(runs, size_args)
    if what in ("both", "smccl"):
        calls["smccl"] = smccl_1gpu.spawn(runs, size_args)
    res = {}
    for k, c in calls.items():
        try:
            res[k] = c.get()
        except Exception as e:  # keep the other side's results
            res[k] = {"_error": str(e)}
    nccl, smccl = res.get("nccl", {}), res.get("smccl", {})
    report = [f"# nccl-tests on Modal: NCCL {NCCL_VERSION} on {N} x {GPU} vs smccl with {N} ranks on 1 {GPU}",
              f"# sizes {' '.join(size_args)}, -c 1 -w 5 -n 20 -d float -R 0; NVLS off for pinned runs",
              "# GPUs (NCCL container): " + "; ".join(f"{n} x {l}" for l, n in _counts(nccl.get("_info", "?")))]
    for k in ("nccl", "smccl"):
        if "_error" in res.get(k, {}):
            report.append(f"# {k} FAILED: {res[k]['_error'][-3000:]}")
    report.append("\n# Summary (small: the smallest size's time; large: the largest size's busbw)\n")
    report.append(summary(nccl, smccl, runs))
    ref = [f"{c}: {parse(nccl.get(f'{c},default,default,0', '')).get(8 << 30, (0, 0))[1]:.0f}"
           for c in ("all_reduce", "all_gather", "reduce_scatter")]
    report.append(f"\n# NCCL unpinned (tuner, NVLS allowed), 8 GB busbw GB/s: {', '.join(ref)}"
                  f"  (NVIDIA's published B200 NVL8: all_reduce 846, all_gather 710, reduce_scatter 689)")
    report.append(side_by_side(nccl, smccl, runs))
    for k, d in (("NCCL", nccl), ("smccl", smccl)):
        for key, text in d.items():
            if not key.startswith("_"):
                report.append(f"\n==== {k}: {key} ====\n{text}")
    text = "\n".join(report)
    out_dir = REPO / "modal" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nccl_tests_{GPU}_{time.strftime('%Y%m%d-%H%M%S')}.txt"
    path.write_text(text + "\n")
    print("\n".join(report[:4 + len(runs) + 8]))
    print(f"\nfull report: {path}")

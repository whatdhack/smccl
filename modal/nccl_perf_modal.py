"""Run examples/nccl_perf.cu with NCCL on 2 and 4 GPUs and with smccl on 1 GPU,
on Modal, and compare.

The benchmark is one NCCL source file. With NCCL it runs as one process per
GPU, each given RANK, WORLD_SIZE, LOCAL_RANK, LOCAL_WORLD_SIZE and
NCCL_COMM_ID, as a launcher would. With smccl the same file is linked with
csrc/nccl_api.cu and csrc/launcher.cu and runs every rank on one GPU.
NCCL is the 2.32.3 wheel (nvidia-nccl-cu13), the version whose device code
smccl compiles.

The cost model is out of the picture: every run fixes the algorithm
(NCCL_ALGO) and the protocol (NCCL_PROTO), the same for NCCL and smccl, and
pins the channel count: NCCL_MIN_CTAS = NCCL_MAX_CTAS (and the older
NCCL_MIN/MAX_NCHANNELS) for NCCL, SMCCL_NCHANNELS for smccl. NVLink SHARP is
off by default (NCCL_NVLS_ENABLE=0). Each (channels, protocol) pair is one
run; a container builds once and runs them in turn.

    pip install modal       # and log in: modal setup
    modal run modal/nccl_perf_modal.py::main
    modal run modal/nccl_perf_modal.py::main --gpus 4 --channels 8 --protos LL128 --colls all_reduce
    SMCCL_MODAL_GPU=H100 modal run modal/nccl_perf_modal.py::main
    modal run modal/nccl_perf_modal.py::profile   # Nsight Systems, one case (see profile())
    modal run modal/nccl_perf_modal.py::profile --max-bytes 8 --partition both   # CPUs per rank, off and on

Options (all optional):
    --gpus       NCCL GPU counts, and smccl rank counts: "2,4"
    --channels   channels per rank, for both: "8,32"
    --algo       NCCL_ALGO for both: "Ring"
    --protos     one run per protocol, NCCL_PROTO for both: "Simple,LL,LL128"
    --nvls       NCCL_NVLS_ENABLE for NCCL: "0"
    --colls      PERF_COLLS: "all_reduce,all_gather,reduce_scatter"
    --max-bytes  PERF_MAX_BYTES: 134217728
    --iters      PERF_ITERS: 20
    --what       both, nccl or smccl

Output: per-run tables, a comparison per protocol, a summary, and a copy of
everything in modal/results/.
"""
import json
import os
import pathlib
import shutil
import subprocess
import time

import modal

GPU = os.environ.get("SMCCL_MODAL_GPU", "B200")
ARCH = {"B200": "sm_100", "B300": "sm_103", "H100": "sm_90", "H200": "sm_90", "A100": "sm_80"}[GPU]
REPO = pathlib.Path(__file__).resolve().parents[1]
NCCL_VERSION = "2.32.3"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("make", "g++", "git")
    # Nsight Systems CLI, for the profile entry point.
    .run_commands("apt-get update && (apt-get install -y --no-install-recommends cuda-nsight-systems-13-0"
                  " || apt-get install -y --no-install-recommends nsight-systems-cli)")
    .pip_install(f"nvidia-nccl-cu13=={NCCL_VERSION}")
    # PyTorch, for the Python tests (tests/test_tp.py, tests/test_gpt.py).
    .pip_install("torch==2.13.0", extra_index_url="https://download.pytorch.org/whl/cu130")
    # PyTorch pins its own NCCL (2.29.7); put back the NCCL whose device code smccl runs, so that
    # real-NCCL runs (and the device API headers smccl vendors) match it.
    .pip_install(f"nvidia-nccl-cu13=={NCCL_VERSION}")
    .add_local_dir(REPO, "/root/smccl", ignore=["build", ".git", "**/__pycache__", "modal/results"])
)
# NVIDIA's nccl-extensions (NCCL EP) for the nccl_ep entry point, if there is a local clone, without its bundled
# NCCL and googletest (third_party): smccl's or the wheel's NCCL is used instead.
NCCL_EXT_LOCAL = pathlib.Path(os.environ.get("NCCL_EXT", REPO.parent / "nccl-extensions"))
if NCCL_EXT_LOCAL.exists():
    image = image.add_local_dir(NCCL_EXT_LOCAL, "/opt/nccl-extensions",
                                ignore=[".git", "build", "third_party", "**/__pycache__"])

app = modal.App("smccl-nccl-perf", image=image)

SRC = os.environ.get("SMCCL_SRC", "/root/smccl")    # where the image puts the repo
WORK = os.environ.get("SMCCL_WORK", "/tmp")         # scratch directory for builds
BIN_TIMEOUT = 1800

# CPU cores reserved per rank (Modal's cpu= is per container, so each function
# reserves ranks x CPUS_PER_RANK). NCCL runs one process per rank and smccl one
# thread per rank; reserving per rank gives both the same CPU per rank.
CPUS_PER_RANK = 4


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed ({r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}")
    return r.stdout


def _nccl_home():
    if os.environ.get("NCCL_HOME"):
        return os.environ["NCCL_HOME"]
    import nvidia.nccl

    return list(nvidia.nccl.__path__)[0]


def _perf_env(colls, max_bytes, iters):
    return {"PERF_COLLS": colls, "PERF_MAX_BYTES": str(max_bytes), "PERF_ITERS": str(iters)}


def _label(channels, proto):
    return f"{channels},{proto}"


def _build_nccl(arch):
    home = _nccl_home()
    exe = f"{WORK}/nccl_perf_nccl"
    _run(["nvcc", "-std=c++17", "-O2", f"-arch={arch}", f"-I{home}/include", f"{SRC}/examples/nccl_perf.cu",
          "-o", exe, f"-L{home}/lib", "-l:libnccl.so.2", "-Xlinker", f"-rpath={home}/lib"])
    return exe


def _run_nccl_once(exe, n, env_extra, keep=()):
    """One process per GPU; returns rank 0's output with NCCL's init report first.
    keep: further substrings of NCCL INFO lines to report (e.g. "via P2P")."""
    base = {**os.environ, **env_extra, "WORLD_SIZE": str(n), "LOCAL_WORLD_SIZE": str(n),
            "NCCL_COMM_ID": "127.0.0.1:29500", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,ENV"}
    procs = []
    for r in range(n):
        env = {**base, "RANK": str(r), "LOCAL_RANK": str(r)}
        procs.append(subprocess.Popen([exe], env=env, stdout=subprocess.PIPE if r == 0 else subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, text=True))
    out, err0 = procs[0].communicate(timeout=BIN_TIMEOUT)
    errs = [err0] + [p.communicate(timeout=BIN_TIMEOUT)[1] for p in procs[1:]]
    if any(p.returncode for p in procs):
        return f"# FAILED\n" + "\n".join(e[-3000:] for e in errs) + "\n" + out[-3000:]
    # NCCL_DEBUG lines go to stdout. Keep NCCL's report of what it set up
    # (channels, settings it read from the environment), then the benchmark.
    lines = out.splitlines()
    info = [l.split("NCCL INFO ")[-1] for l in lines
            if "NCCL INFO" in l and ("Init COMPLETE" in l or "channels" in l or " set by environment" in l
                                     or any(k in l for k in keep))]
    info = list(dict.fromkeys(info))  # each line once, in order
    bench = [l for l in lines if "NCCL INFO" not in l and "NCCL WARN" not in l]
    return "\n".join(f"# NCCL_DEBUG: {l}" for l in info) + "\n" + "\n".join(bench) + "\n"


def run_nccl(n, configs, perf_env, algo, nvls, arch=ARCH, keep=()):
    """NCCL on n GPUs for each (channels, protocol). Returns {label: output}."""
    exe = _build_nccl(arch)
    outs = {}
    for g, proto in configs:
        env = {**perf_env, "NCCL_ALGO": algo, "NCCL_PROTO": proto, "NCCL_NVLS_ENABLE": str(nvls),
               "NCCL_MIN_CTAS": str(g), "NCCL_MAX_CTAS": str(g),
               "NCCL_MIN_NCHANNELS": str(g), "NCCL_MAX_NCHANNELS": str(g)}
        outs[_label(g, proto)] = _run_nccl_once(exe, n, env, keep)
    return outs


# smccl's ways to run ranks on one GPU (environment of csrc/launcher.cu and csrc/nccl_api.cu):
#   smccl              one process, a thread per rank, one cooperative launch for all ranks
#   smccl_green        one process, a thread per rank, each rank's kernel on its own green context
#   smccl_procs        a process per rank under MPS, each rank's kernel on its own stream
#   smccl_procs_green  a process per rank under MPS, each on its own green context
SMCCL_MODES = {"smccl": {}, "smccl_green": {"SMCCL_GREEN_CTX": "1"}, "smccl_procs": {"SMCCL_PROCS": "1"},
               "smccl_procs_green": {"SMCCL_PROCS": "1", "SMCCL_GREEN_CTX": "1"}}
SMCCL_MODE_TEXT = {"smccl": "", "smccl_green": " (green contexts)", "smccl_procs": " (process per rank, MPS)",
                   "smccl_procs_green": " (process per rank, MPS, green contexts)"}


class _Mps:
    """An MPS daemon for the container's GPUs while in the block (for the smccl_procs modes),
    with its own pipe and log directories, exported to the processes started inside."""

    def __init__(self, on):
        self.on = on

    def __enter__(self):
        if self.on:
            self.dir = f"{WORK}/mps"
            for d in ("p", "l"):
                os.makedirs(f"{self.dir}/{d}", exist_ok=True)
            os.environ["CUDA_MPS_PIPE_DIRECTORY"] = f"{self.dir}/p"
            os.environ["CUDA_MPS_LOG_DIRECTORY"] = f"{self.dir}/l"
            _run(["nvidia-cuda-mps-control", "-d"])
            time.sleep(1)
        return self

    def __exit__(self, *exc):
        if self.on:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, capture_output=True)
            time.sleep(1)
            os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)
        return False


def run_smccl(ranks, configs, perf_env, algo, arch=ARCH, src=SRC):
    """smccl on one GPU with `ranks` ranks for each (channels, protocol). Returns {label: output}."""
    work = f"{WORK}/smccl"
    if src != work and not os.path.exists(f"{work}/build/nccl_perf"):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(src, work, ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "results"))
    _run(["make", "-C", work, f"ARCH={arch}", "-j8", "build/nccl_perf"])
    outs = {}
    for g, proto in configs:
        env = {**os.environ, **perf_env, "NCCL_ALGO": algo, "NCCL_PROTO": proto, "SMCCL_NCHANNELS": str(g)}
        r = subprocess.run([f"{work}/build/nccl_perf", "--ranks", str(ranks), "--local-ranks", str(ranks)], env=env,
                           capture_output=True, text=True, timeout=BIN_TIMEOUT)
        outs[_label(g, proto)] = r.stdout if r.returncode == 0 else f"# FAILED ({r.returncode})\n{r.stderr[-3000:]}"
    return outs


@app.function(gpu=f"{GPU}:2", cpu=2 * CPUS_PER_RANK, timeout=3600)
def nccl_2gpu(configs: list, perf_env: dict, algo: str, nvls: int) -> dict:
    return run_nccl(2, configs, perf_env, algo, nvls)


@app.function(gpu=f"{GPU}:4", cpu=4 * CPUS_PER_RANK, timeout=3600)
def nccl_4gpu(configs: list, perf_env: dict, algo: str, nvls: int) -> dict:
    return run_nccl(4, configs, perf_env, algo, nvls)


@app.function(gpu=GPU, cpu=4 * CPUS_PER_RANK, timeout=3600)  # up to 4 ranks
def smccl_1gpu(ranks: list, configs: list, perf_env: dict, algo: str, modes: list = None) -> dict:
    """Every mode (a key of SMCCL_MODES) in turn, in this one container: {"mode,ranks,channels,proto": output}."""
    out = {}
    for mode in modes or ["smccl"]:
        env = {**perf_env, "SMCCL_GREEN_CTX": "0", "SMCCL_PROCS": "0", **SMCCL_MODES[mode]}
        with _Mps(mode.startswith("smccl_procs")):
            for n in ranks:
                for label, text in run_smccl(n, configs, env, algo).items():
                    out[f"{mode},{n},{label}"] = text
    return out


NCCL_FUNCS = {2: nccl_2gpu, 4: nccl_4gpu}


def parse_csv(text):
    """{(coll, size): (time_us, busbw)} from nccl_perf's csv lines."""
    res = {}
    for line in text.splitlines():
        if line.startswith("csv,"):
            _, coll, size, _count, t, _algbw, busbw = line.split(",")
            res[(coll, int(size))] = (float(t), float(busbw))
    return res


MODE_SHORT = {"smccl": "smccl", "smccl_green": "green", "smccl_procs": "procs", "smccl_procs_green": "procs+green"}


def compare(results, gpus, channels, protos, colls, modes=("smccl",)):
    """Per (ranks, protocol, collective): time (us) / busbw (GB/s) by size, NCCL vs each smccl mode per channel count."""
    lines = []
    for n in gpus:
        for proto in protos:
            cols = []
            for g in channels:
                cols.append((f"NCCL {n}x{GPU} {g}ch", results.get(("nccl", n, g, proto))))
                for m in modes:
                    cols.append((f"{MODE_SHORT[m]} {n}r {g}ch", results.get((m, n, g, proto))))
            cols = [(name, parse_csv(t)) for name, t in cols if t]
            for coll in colls.split(","):
                sizes = sorted({s for _, d in cols for (c, s) in d if c == coll})
                if not sizes:
                    continue
                lines.append(f"\n## {coll}, {n} ranks, {proto}: time (us) / busbw (GB/s)")
                lines.append(f"{'size(B)':>12} " + " ".join(f"{name:>22}" for name, _ in cols))
                for s in sizes:
                    cells = []
                    for _, d in cols:
                        v = d.get((coll, s))
                        cells.append(f"{v[0]:>10.1f} / {v[1]:>8.2f}" if v else "-")
                    lines.append(f"{s:>12} " + " ".join(f"{c:>22}" for c in cells))
    return "\n".join(lines)


def summary(results, gpus, channels, protos, colls, modes=("smccl",)):
    """Smallest-size time and largest-size busbw, NCCL vs each smccl mode, one line per run pair."""
    lines = [f"{'coll':>15} {'ranks':>5} {'proto':>6} {'ch':>3} {'mode':>11} | {'small: NCCL us':>14} {'smccl us':>9} | "
             f"{'large: NCCL GB/s':>16} {'smccl GB/s':>10} {'smccl/NCCL':>10}"]
    for coll in colls.split(","):
        for n in gpus:
            for proto in protos:
                for g in channels:
                    for m in modes:
                        a = parse_csv(results.get(("nccl", n, g, proto), ""))
                        b = parse_csv(results.get((m, n, g, proto), ""))
                        sa = sorted(s for (c, s) in a if c == coll)
                        sb = sorted(s for (c, s) in b if c == coll)
                        head = f"{coll:>15} {n:>5} {proto:>6} {g:>3} {MODE_SHORT[m]:>11} | "
                        if not sa or not sb:
                            lines.append(head + "missing")
                            continue
                        lo, hi = max(sa[0], sb[0]), min(sa[-1], sb[-1])
                        ta, tb = a[(coll, lo)][0], b[(coll, lo)][0]
                        ba, bb = a[(coll, hi)][1], b[(coll, hi)][1]
                        lines.append(head + f"{ta:>14.1f} {tb:>9.1f} | {ba:>16.1f} {bb:>10.1f} {bb / ba if ba else 0:>10.2f}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(gpus: str = "2,4", channels: str = "8,32", algo: str = "Ring", protos: str = "Simple,LL,LL128",
         nvls: int = 0, colls: str = "all_reduce,all_gather,reduce_scatter", max_bytes: int = 128 << 20,
         iters: int = 20, what: str = "both", modes: str = "smccl"):
    """--modes: smccl's ways to run ranks (keys of SMCCL_MODES), all in one smccl container:
    smccl, smccl_green, smccl_procs, smccl_procs_green."""
    gpu_list = [int(x) for x in gpus.split(",")]
    mode_list = [x for x in modes.split(",") if x]
    for m in mode_list:
        if m not in SMCCL_MODES:
            raise SystemExit(f"--modes: unknown '{m}'")
    ch_list = [int(x) for x in channels.split(",")]
    proto_list = protos.split(",")
    for n in gpu_list:
        if n not in NCCL_FUNCS:
            raise SystemExit(f"--gpus: {n} not supported; add a function with gpu='{GPU}:{n}'")
    configs = [(g, p) for g in ch_list for p in proto_list]
    perf_env = _perf_env(colls, max_bytes, iters)

    calls = {}
    if what in ("both", "nccl"):
        for n in gpu_list:
            calls[("nccl", n)] = NCCL_FUNCS[n].spawn(configs, perf_env, algo, nvls)
    if what in ("both", "smccl"):
        calls[("smccl",)] = smccl_1gpu.spawn(gpu_list, configs, perf_env, algo, mode_list)

    results, report = {}, []
    for key, call in calls.items():
        try:
            value = call.get()
        except Exception as e:  # report and keep the other runs
            report.append(f"# {key}: FAILED\n{e}")
            continue
        for label, text in value.items():
            if key[0] == "nccl":
                g, proto = label.split(",")
                n = key[1]
                results[("nccl", n, int(g), proto)] = text
                report.append(f"\n==== NCCL {GPU}, {n} GPUs, {algo}/{proto}, {g} channels, NVLS {nvls} ====\n{text}")
            else:
                m, n, g, proto = label.split(",")
                results[(m, int(n), int(g), proto)] = text
                report.append(f"\n==== smccl{SMCCL_MODE_TEXT[m]}, 1 {GPU}, {n} ranks, {algo}/{proto}, {g} channels ====\n{text}")

    header = (f"# nccl_perf on Modal {GPU} ({ARCH}), NCCL {NCCL_VERSION}; gpus={gpus} channels={channels} "
              f"algo={algo} protos={protos} NCCL_NVLS_ENABLE={nvls} colls={colls} max_bytes={max_bytes} iters={iters} "
              f"smccl modes={modes}")
    text = (header + "\n" + "\n".join(report) + "\n\n# Comparison" + compare(results, gpu_list, ch_list, proto_list, colls, mode_list)
            + "\n\n# Summary: time at the smallest size, busbw at the largest\n"
            + summary(results, gpu_list, ch_list, proto_list, colls, mode_list) + "\n")
    print(text)
    out_dir = REPO / "modal" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nccl_perf_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text(text)
    print(f"saved {path}")


# ---- Nsight Systems profile of one case -------------------------------------


@app.function(gpu=f"{GPU}:4", cpu=4 * CPUS_PER_RANK, timeout=3600)
def same_machine_4gpu(channels: list, proto: str, algo: str, perf_env: dict, rounds: int, mode: str) -> str:
    """NCCL on GPUs 0-1 and 0-3, smccl with 2 and 4 ranks on GPU 0, all in this one container, for each
    channel count, rotating the order of the four cases each round. Also the GPUs and their NVLink speeds."""
    def smi(*a):
        return subprocess.run(["nvidia-smi", *a], capture_output=True, text=True).stdout
    parts = ["# GPUs\n" + smi("--query-gpu=index,name,uuid,pci.bus_id,driver_version", "--format=csv,noheader"),
             "# nvidia-smi topo -m\n" + smi("topo", "-m"),
             "# nvidia-smi nvlink -s -i 0\n" + smi("nvlink", "-s", "-i", "0")]
    cfg = [(g, proto) for g in channels]
    cases = [("nccl", 2, "0,1"), ("nccl", 4, "0,1,2,3"), ("smccl", 2, "0"), ("smccl", 4, "0")]
    env_mode = {"SMCCL_GREEN_CTX": "0", "SMCCL_PROCS": "0", **SMCCL_MODES[mode]}
    for r in range(rounds):
        order = cases[r % len(cases):] + cases[:r % len(cases)]
        for side, n, devs in order:
            env = {**perf_env, "CUDA_VISIBLE_DEVICES": devs}
            if side == "nccl":
                outs = run_nccl(n, cfg, env, algo, 0, keep=("via P2P", "via SHM", "P2P"))
                title = f"NCCL, {n} GPUs ({devs})"
            else:
                with _Mps(mode.startswith("smccl_procs")):
                    outs = run_smccl(n, cfg, {**env, **env_mode}, algo)
                title = f"smccl{SMCCL_MODE_TEXT[mode]}, {n} ranks on GPU {devs}"
            for g, _ in cfg:
                parts.append(f"==== round {r + 1}: {title}, {algo}/{proto}, {g} channels ====\n{outs[_label(g, proto)]}")
    return "\n".join(parts)


@app.local_entrypoint()
def same_machine(channels: str = "8,32", proto: str = "Simple", algo: str = "Ring",
                 colls: str = "all_reduce,all_gather,reduce_scatter", max_bytes: int = 128 << 20, iters: int = 20,
                 rounds: int = 3, mode: str = "smccl"):
    """NCCL on 2 and 4 GPUs and smccl with 2 and 4 ranks on one of them, all on the same machine."""
    if mode not in SMCCL_MODES:
        raise SystemExit(f"--mode: unknown '{mode}'")
    ch_list = [int(x) for x in channels.split(",")]
    text = same_machine_4gpu.remote(ch_list, proto, algo, _perf_env(colls, max_bytes, iters), rounds, mode)
    rows = []
    for block in text.split("==== ")[1:]:
        title, body = block.split(" ====", 1)
        d = parse_csv(body)
        for (coll, size), (t, bw) in sorted(d.items()):
            if size == max(s for c, s in d if c == coll):
                rows.append(f"{title.replace(', ' + algo + '/' + proto, ''):<70} {coll:<15} {size:>10} "
                            f"{t:>9.1f} us {bw:>8.1f} GB/s")
        if not d:
            rows.append(f"{title}: no results")
    head = (f"# same machine, Modal {GPU} x4, NCCL {NCCL_VERSION}; {algo}/{proto} channels={channels}, "
            f"NVLS off, colls={colls} max_bytes={max_bytes} iters={iters} rounds={rounds} smccl mode={mode}")
    out = head + "\n" + text + "\n\n# Largest size per run\n" + "\n".join(rows) + "\n"
    print(out)
    out_dir = REPO / "modal" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"same_machine_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text(out)
    print(f"saved {path}")


@app.function(gpu=f"{GPU}:4", cpu=8, timeout=1800)
def membw_4gpu(gib: float, iters: int, args: str = "") -> str:
    """tests/membw_probe.cu on 4 GPUs: local, peer and ring bandwidth by CTA count. args: probe options
    (key=value, space-separated); several runs separated by ';'."""
    exe = f"{WORK}/membw_probe"
    _run(["nvcc", "-std=c++17", "-O3", f"-arch={ARCH}", f"{SRC}/tests/membw_probe.cu", "-o", exe])
    smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,clocks.max.memory,clocks.max.sm",
                          "--format=csv"], capture_output=True, text=True).stdout
    out = ["# nvidia-smi\n" + smi]
    for run in (args.split(";") if args else [""]):
        opts = run.split()
        r = subprocess.run([exe, str(gib), str(iters), *opts], capture_output=True, text=True, timeout=1500)
        out.append(f"# run: {' '.join(opts) or '(defaults)'}\n" + r.stdout
                   + (f"\n# FAILED ({r.returncode})\n{r.stderr}" if r.returncode else ""))
    return "\n".join(out)


@app.local_entrypoint()
def membw(gib: float = 1.0, iters: int = 10, args: str = ""):
    """Memory and NVLink bandwidth ceilings by number of CTAs (tests/membw_probe.cu), on 4 GPUs.
    --args: probe options, e.g. "paths=peer_write ops=copy,copy-pipe,copy-ws ws=8:8:3"; ';' between runs."""
    text = membw_4gpu.remote(gib, iters, args)
    print(text)
    out = REPO / "modal" / "results" / f"membw_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"saved {out}")



@app.function(gpu=GPU, cpu=8, timeout=3600)
def pytests_1gpu(tests: list, modes: list, ranks: int, local: int) -> str:
    """The application tests (tests/test_tp.py, tests/test_gpt.py) on one GPU, in each launch mode."""
    work = f"{WORK}/smccl"
    if not os.path.exists(f"{work}/build/libsmccl_nccl.so"):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "results"))
        _run(["make", "-C", work, f"ARCH={ARCH}", "-j8", "build/libsmccl.so", "build/libsmccl_nccl.so"])
    out = []
    for mode in modes:
        for t in tests:
            env = {**os.environ, "SMCCL_TEST_MODE": mode, "SMCCL_TEST_RANKS": str(ranks),
                   "SMCCL_TEST_LOCAL": str(local)}
            r = subprocess.run(["python", f"{work}/tests/{t}"], capture_output=True, text=True, env=env,
                               timeout=1800, cwd=work)
            out.append(f"==== {t}, mode {mode}, {ranks} ranks, {local} per node (exit {r.returncode})\n"
                       + r.stdout + (r.stderr[-3000:] if r.returncode else ""))
    return "\n".join(out)


@app.local_entrypoint()
def pytests(tests: str = "test_tp.py,test_gpt.py", modes: str = "coop,green", ranks: int = 16, local: int = 8):
    """Application tests on one GPU of Modal, every launch mode."""
    text = pytests_1gpu.remote(tests.split(","), modes.split(","), ranks, local)
    print(text)
    out = REPO / "modal" / "results" / f"pytests_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"saved {out}")


def _bench(cmds, outputs, cmd_timeout=3 * 3600):
    """Run shell commands in a fresh build of the repo; return their log and the files `outputs`."""
    work = f"{WORK}/smccl"
    if not os.path.exists(f"{work}/build/libsmccl_nccl.so"):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "results"))
        os.makedirs(f"{work}/bench/results", exist_ok=True)
        _run(["make", "-C", work, f"ARCH={ARCH}", "-j16", "build/libsmccl.so", "build/libsmccl_nccl.so"])
    log = []
    for c in cmds:
        t0 = time.time()
        try:
            r = subprocess.run(["bash", "-c", c], capture_output=True, text=True, cwd=work, timeout=cmd_timeout)
        except subprocess.TimeoutExpired as e:  # keep the log of the other commands
            out = e.stdout or b""
            out = out.decode(errors="replace") if isinstance(out, bytes) else out
            log.append(f"==== {c}  (TIMEOUT after {cmd_timeout} s)\n{out[-4000:]}")
            continue
        log.append(f"==== {c}  (exit {r.returncode}, {time.time() - t0:.0f} s)\n{r.stdout}"
                   + (r.stderr[-4000:] if r.returncode else ""))
    files = {o: open(f"{work}/{o}").read() for o in outputs if os.path.exists(f"{work}/{o}")}
    return {"log": "\n".join(log), "files": files}


@app.function(gpu=GPU, cpu=16, timeout=6 * 3600)
def bench_1gpu(cmds: list, outputs: list, cmd_timeout: int = 3 * 3600) -> dict:
    return _bench(cmds, outputs, cmd_timeout)


@app.function(gpu=f"{GPU}:8", cpu=32, timeout=6 * 3600)
def bench_8gpu(cmds: list, outputs: list, cmd_timeout: int = 3 * 3600) -> dict:
    return _bench(cmds, outputs, cmd_timeout)


@app.function(gpu=f"{GPU}:4", cpu=16, timeout=6 * 3600)
def bench_4gpu(cmds: list, outputs: list, cmd_timeout: int = 3 * 3600) -> dict:
    return _bench(cmds, outputs, cmd_timeout)


@app.function(gpu=f"{GPU}:2", cpu=8, timeout=6 * 3600)
def bench_2gpu(cmds: list, outputs: list, cmd_timeout: int = 3 * 3600) -> dict:
    return _bench(cmds, outputs, cmd_timeout)


@app.local_entrypoint()
def step():
    """The GPT training step in bf16 (bench/step_bench.py) on one GPU: no parallelism and TP x DP, cooperative mode.

    Rows: bench/results/step_<gpu>.json; log: modal/results/step_<GPU>_<time>.txt.
    """
    name = f"bench/results/step_{GPU.lower()}.json"
    res = bench_1gpu.remote([f"python bench/step_bench.py --dtype bf16 --variants unsharded tp_allreduce --json {name}"],
                            [name], 1800)
    out = REPO / "modal" / "results" / f"step_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res["log"])
    for f, text in res["files"].items():
        (REPO / f).write_text(text)
    print(f"{res['log']}\nsaved {out}, {', '.join(res['files'])}")


@app.local_entrypoint()
def nccl_ep(ranks: str = "2,4,8", tokens: int = 128):
    """NVIDIA's NCCL EP correctness test (ep_test, LL and HT) on smccl: one GPU, a process per rank under MPS.

    Needs a local clone of nccl-extensions (NCCL_EXT). Log: modal/results/nccl_ep_<GPU>_<time>.txt.
    """
    cmds = [f"make -j16 ARCH={ARCH} NCCL_EXT=/opt/nccl-extensions nccl-ep 2>&1 | grep -E 'error|Error' | head; true"]
    cmds += [f"NCCL_EP_JIT_CACHE_DIR=/tmp/nccl_ep_jit timeout 900 scripts/nccl_ep.sh {n} ep_test -a {a} -t {tokens} 2>&1 "
             "| grep -E 'PASSED|passed|Success|Failed|Error' | sort | uniq -c"
             for n in ranks.split(",") for a in ("ll", "ht")]
    log = bench_1gpu.remote(cmds, [], 900)["log"]
    out = REPO / "modal" / "results" / f"nccl_ep_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(log)
    print(f"{log}\nsaved {out}")


PP_PROBE = "--layers 8 --embd 256 --heads 4 --block 128 --batch 8 --warmup 2 --steps 3"
PP_FULL = "--layers 16 --embd 1024 --heads 16 --block 512 --batch 16 --warmup 3 --steps 10"


def _pp_plan(tps, micros, model, max_bytes, channels, cap, schedules="interleaved:2,1f1b:1", procs=1, green=1):
    """Commands and container sizes for pp (kept separate so it can be checked without Modal)."""
    ranks = [int(t) for t in tps.split(",")]
    gpus = 2 if max(ranks) <= 2 else 4 if max(ranks) <= 4 else 8
    perf = f"PERF_COLLS=sendrecv,alltoall PERF_MAX_BYTES={max_bytes} PERF_ITERS=20"
    nccl_lib = "$(python -c 'import nvidia.nccl;print(list(nvidia.nccl.__path__)[0])')/lib/libnccl.so.2"
    nccl_home = "$(python -c 'import nvidia.nccl;print(list(nvidia.nccl.__path__)[0])')"
    smccl_cmds = [f"make -j16 ARCH={ARCH} build/nccl_perf 2>&1 | grep -E 'error|Error' | head; true",
                  f"timeout {cap} python tests/test_sendrecv.py 2>&1 | tail -8",
                  f"timeout {cap} python tests/test_gpt_pp.py 2>&1 | tail -9"]
    if green:
        smccl_cmds += [f"make -j16 ARCH={ARCH} build/test_nccl_api 2>&1 | grep -E 'error|Error' | head; true",
                       f"SMCCL_TEST_MODE=green timeout {cap} python tests/test_sendrecv.py 2>&1 | tail -8",
                       f"SMCCL_TEST_MODE=green timeout {cap} python tests/test_gpt_pp.py 2>&1 | tail -9"]
        # Repeated: a hang here is a race between the rank threads.
        smccl_cmds += [f"for i in 1 2 3 4 5 6 7 8; do SMCCL_GREEN_CTX=1 timeout 30 ./build/test_nccl_api --ranks {n} "
                       f"--local-ranks {n // 2} 2>&1 | tail -1; done" for n in ranks]
    nccl_cmds = [f"nvcc -std=c++17 -O2 -arch={ARCH} -I{nccl_home}/include examples/nccl_perf.cu -o build/nccl_perf_nccl "
                 f"-L{nccl_home}/lib -l:libnccl.so.2 -Xlinker -rpath={nccl_home}/lib 2>&1 | grep -E 'error' | head; true"]
    for n in ranks:
        smccl_cmds.append(f"SMCCL_NCHANNELS={channels} {perf} timeout {cap} ./build/nccl_perf --ranks {n} "
                          f"--local-ranks {n} 2>&1 | grep -v '^csv'")
        ranks_cmd = " ".join(f"RANK={r} LOCAL_RANK={r} WORLD_SIZE={n} LOCAL_WORLD_SIZE={n} NCCL_COMM_ID=127.0.0.1:{29600 + n} "
                         f"{perf} timeout {cap} ./build/nccl_perf_nccl {'| grep -v ^csv' if r == 0 else '> /dev/null'} & "
                         for r in range(n))
        nccl_cmds.append(f"({ranks_cmd} wait) 2>&1")
        for sched, chunks in (x.split(":") for x in schedules.split(",")):
          for m in [int(x) for x in micros.split(",")]:
            if sched == "interleaved" and m % n:
                continue  # Megatron's interleaved schedule needs micro a multiple of pp
            args = f"--pp {n} --micro {m} --schedule {sched} --chunks {chunks} {model} --channels {channels}"
            smccl_cmds.append(f"timeout {cap} python bench/pp_bench.py {args} 2>&1 | grep -E 'RESULT|rror' | tail -3")
            if green:  # one process, each rank's transfers in its own green context
                smccl_cmds.append(f"timeout {cap} python bench/pp_bench.py {args} --green 2>&1 | grep -E 'RESULT|rror' | tail -3")
            if procs:
                # A process per rank under MPS: timed with 100/pp % of the SMs each; bits checked with 100 %
                # (cuBLAS chooses kernels by the SMs it sees, so a share changes the backward's rounding).
                smccl_cmds.append(f"timeout {cap} python bench/pp_bench.py {args} --smccl-procs --timeout {cap} 2>&1 "
                                  f"| grep -E 'RESULT|rror' | tail -3")
                smccl_cmds.append(f"timeout {cap} python bench/pp_bench.py {args} --smccl-procs --mps-pct 100 --warmup 0 "
                                  f"--steps 1 --timeout {cap} 2>&1 | grep -E 'RESULT|rror' | tail -3")
            nccl_cmds.append(f"timeout {cap} python bench/pp_bench.py {args} --timeout {cap} --nccl {nccl_lib} 2>&1 "
                             f"| grep -E 'RESULT|rror' | tail -3")
    container_timeout = cap * max(len(smccl_cmds), len(nccl_cmds)) + 900
    return gpus, smccl_cmds, nccl_cmds, container_timeout


@app.local_entrypoint()
def pp(tps: str = "2", micros: str = "2,4", full: int = 0, max_bytes: int = 1 << 20, channels: int = 8,
       cap: int = 300, dry: int = 0, schedules: str = "interleaved:2,1f1b:1", procs: int = 1, perf: int = 1, green: int = 1, nccl: int = 1):
    """Point-to-point and pipeline parallelism on smccl (one B200) and real NCCL (one GPU per
    rank, the smallest container that fits the largest rank count): tests/test_sendrecv.py and
    tests/test_gpt_pp.py on smccl; nccl_perf sendrecv and alltoall on both (smccl at `channels`
    channels); bench/pp_bench.py for every rank count in tps, schedule:chunks in schedules (interleaved
    1F1B and 1F1B by default; interleaved only where micro is a multiple of pp) and microbatch count in micros, whose
    loss and gradient digests must be equal on both. The default is the small probe (PP_PROBE model,
    1 MB) to run before full=1 (PP_FULL model; pass max_bytes too). procs=1 also runs smccl with a process
    per rank under MPS (pp_bench --smccl-procs), timed and bit-checked; green=1 also runs the tests and
    pp_bench with green contexts; perf=0 skips nccl_perf; nccl=0 skips real NCCL (one B200 only). dry=1 prints the plan.

    Logs: modal/results/pp_<GPU>_<time>_{smccl,nccl}.txt.
    """
    gpus, smccl_cmds, nccl_cmds, container_timeout = _pp_plan(tps, micros, PP_FULL if full else PP_PROBE, max_bytes,
                                                              channels, cap, schedules, procs, green)
    if not perf:  # skip the nccl_perf sweeps (e.g. when re-running the pipeline only)
        smccl_cmds = [c for c in smccl_cmds if "nccl_perf --ranks" not in c]
        nccl_cmds = [c for c in nccl_cmds if "nccl_perf_nccl &" not in c and "nccl_perf_nccl |" not in c]
    if not nccl:
        gpus, nccl_cmds, container_timeout = 0, [], cap * len(smccl_cmds) + 900
    print(f"real NCCL: {gpus}x{GPU}; smccl: 1x{GPU}; {len(nccl_cmds)} + {len(smccl_cmds)} commands, "
          f"{cap} s cap each, container timeout {container_timeout} s", flush=True)
    if dry:
        print("\n".join(["smccl:"] + smccl_cmds + ["nccl:"] + nccl_cmds))
        return
    nccl_fn = nccl and {2: bench_2gpu, 4: bench_4gpu, 8: bench_8gpu}[gpus].with_options(timeout=container_timeout)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    calls = {"smccl": bench_1gpu.with_options(timeout=container_timeout).spawn(smccl_cmds, [], cap)}
    if nccl:
        calls["nccl"] = nccl_fn.spawn(nccl_cmds, [], cap)
    for name, call in calls.items():
        res = call.get()
        path = REPO / "modal" / "results" / f"pp_{GPU}_{stamp}_{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(res["log"])
        print(f"==== {name}: saved {path}\n{res['log'][-12000:]}", flush=True)


PPI_PROBE = "PPI_LAYERS=4 PPI_D=256 PPI_HEADS=4 PPI_T=128 PPI_B=8 PPI_WARMUP=2 PPI_ITERS=5"
PPI_FULL = "PPI_LAYERS=16 PPI_D=1024 PPI_HEADS=16 PPI_T=512 PPI_B=16 PPI_WARMUP=3 PPI_ITERS=10"


def _ppi_plan(tps, micros, model, cap, procs=1, green=1):
    """Commands and container sizes for ppi (kept separate so it can be checked without Modal)."""
    ranks = [int(t) for t in tps.split(",")]
    gpus = 2 if max(ranks) <= 2 else 4 if max(ranks) <= 4 else 8
    nccl_home = "$(python -c 'import nvidia.nccl;print(list(nvidia.nccl.__path__)[0])')"
    smccl_cmds = [f"make -j16 ARCH={ARCH} build/pp_infer 2>&1 | grep -E 'error|Error' | head; true"]
    nccl_cmds = [f"nvcc -std=c++17 -O2 -arch={ARCH} -I{nccl_home}/include bench/pp_infer.cu -o build/pp_infer_nccl "
                 f"-L{nccl_home}/lib -l:libnccl.so.2 -lcublas -Xlinker -rpath={nccl_home}/lib 2>&1 | grep error | head; true"]
    show = "grep -E 'RESULT|rank [0-9]+:|fail'"
    for m in [int(x) for x in micros.split(",")]:
        env = f"{model} PPI_MICRO={m}"
        smccl_cmds.append(f"{env} timeout {cap} ./build/pp_infer --ranks 1 2>&1 | {show}")  # reference + block times
        for n in ranks:
            if green:  # one process, each rank's transfers in its own green context
                smccl_cmds.append(f"{env} SMCCL_GREEN_CTX=1 timeout {cap} ./build/pp_infer --ranks {n} 2>&1 | {show}")
            if procs:
                # A process per rank under MPS: bits with 100 % of the SMs each, time with 100/n %.
                smccl_cmds.append(f"{env} timeout {cap} python scripts/run_mps.py ./build/pp_infer --ranks {n} 2>&1 | {show}")
                smccl_cmds.append(f"{env} CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={max(1, 100 // n)} timeout {cap} "
                                  f"python scripts/run_mps.py ./build/pp_infer --ranks {n} 2>&1 | {show}")
            ranks_cmd = " ".join(f"RANK={r} WORLD_SIZE={n} LOCAL_RANK={r} NCCL_COMM_ID=127.0.0.1:{29700 + n} {env} "
                             f"timeout {cap} ./build/pp_infer_nccl & " for r in range(n))
            nccl_cmds.append(f"({ranks_cmd} wait) 2>&1 | {show}")
    container_timeout = cap * max(len(smccl_cmds), len(nccl_cmds)) + 900
    return gpus, smccl_cmds, nccl_cmds, container_timeout


@app.local_entrypoint()
def ppi(tps: str = "2", micros: str = "4", full: int = 0, cap: int = 300, dry: int = 0, procs: int = 1,
        green: int = 1, nccl: int = 1):
    """Pipeline-parallel inference of GPT blocks without a framework (bench/pp_infer.cu): the
    one-rank reference and, for every rank count in tps, smccl with a process per rank under MPS (100 % of
    the SMs each for the output hash, 100/n % for the time) on one B200, and real NCCL with one process per
    GPU. green=1 also runs smccl with green contexts; procs=0 skips MPS; nccl=0 skips real NCCL (one B200
    only). Every output hash must equal the reference's.
    Default: the small probe (PPI_PROBE); full=1: PPI_FULL. dry=1 prints the plan.

    Logs: modal/results/ppi_<GPU>_<time>_{smccl,nccl}.txt.
    """
    gpus, smccl_cmds, nccl_cmds, container_timeout = _ppi_plan(tps, micros, PPI_FULL if full else PPI_PROBE, cap, procs, green)
    if not nccl:
        gpus, nccl_cmds, container_timeout = 0, [], cap * len(smccl_cmds) + 900
    print(f"real NCCL: {gpus}x{GPU}; smccl: 1x{GPU}; {len(nccl_cmds)} + {len(smccl_cmds)} commands, "
          f"{cap} s cap each, container timeout {container_timeout} s", flush=True)
    if dry:
        print("\n".join(["smccl:"] + smccl_cmds + ["nccl:"] + nccl_cmds))
        return
    nccl_fn = nccl and {2: bench_2gpu, 4: bench_4gpu, 8: bench_8gpu}[gpus].with_options(timeout=container_timeout)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    calls = {"smccl": bench_1gpu.with_options(timeout=container_timeout).spawn(smccl_cmds, [], cap)}
    if nccl:
        calls["nccl"] = nccl_fn.spawn(nccl_cmds, [], cap)
    for name, call in calls.items():
        res = call.get()
        path = REPO / "modal" / "results" / f"ppi_{GPU}_{stamp}_{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(res["log"])
        print(f"==== {name}: saved {path}\n{res['log'][-12000:]}", flush=True)


@app.function(gpu=GPU, cpu=2, timeout=600)
def green_split_1gpu() -> str:
    """tests/green_split_probe.cu: how the driver splits the SMs into green-context groups."""
    exe = f"{WORK}/green_split_probe"
    _run(["nvcc", "-std=c++17", f"{SRC}/tests/green_split_probe.cu", "-lcuda", "-o", exe])
    return subprocess.run([exe], capture_output=True, text=True).stdout


@app.local_entrypoint()
def green_split():
    """How the GPU's SMs split into green-context groups, with and without ignoring SM co-scheduling."""
    text = green_split_1gpu.remote()
    print(text)
    out = REPO / "modal" / "results" / f"green_split_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)

def _nsys():
    import glob
    for c in [shutil.which("nsys"), "/usr/local/cuda/bin/nsys", *sorted(glob.glob("/opt/nvidia/nsight-systems*/*/bin/nsys")),
              *sorted(glob.glob("/usr/local/cuda*/nsight-systems*/bin/nsys"))]:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("nsys not found in the image")


NSYS_FLAGS = ["--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true"]


def _stats(nsys, rep, out_dir, name):
    """Export the reports this analysis uses as CSV; return {report: path}."""
    paths = {}
    for report in ("cuda_gpu_trace", "cuda_api_sum", "nvtx_sum"):
        base = f"{out_dir}/{name}"
        subprocess.run([nsys, "stats", "--report", report, "--format", "csv", "--force-export=true", "-o", base, rep],
                       capture_output=True, text=True)
        path = f"{base}_{report}.csv"
        if os.path.exists(path):
            paths[report] = path
    return paths


def analyze_trace(csv_path, sizes, per_size):
    """Per GPU and size: grid, median kernel time, start-to-start and idle time of the timed calls.

    nccl_perf launches, per size: warm-up calls, one small all-reduce to line the
    ranks up, the timed calls, then one all-gather of the times; per_size is
    their count, and the timed calls are the ones after warm-up + 1.
    """
    import csv
    import statistics as st

    rows = list(csv.DictReader(open(csv_path)))
    kern = [r for r in rows if r["Name"].startswith(("ncclDevKernel", "smccl_")) and "struct_sizes" not in r["Name"]]
    by_dev = {}
    for r in kern:
        by_dev.setdefault(r["Device"], []).append(r)
    out = []
    for dev, ks in sorted(by_dev.items()):
        ks.sort(key=lambda r: int(r["Start (ns)"]))
        out.append(f"## {dev}: {len(ks)} kernels; names: {sorted({k['Name'].split('(')[0] for k in ks})}")
        if len(ks) != per_size * len(sizes):
            out.append(f"   expected {per_size * len(sizes)} kernels ({per_size} per size); grouping skipped")
            continue
        out.append(f"{'size(B)':>10} {'grid':>6} {'kernel us':>10} {'start-to-start us':>18} {'idle us':>8}")
        for i, size in enumerate(sizes):
            g = ks[i * per_size:(i + 1) * per_size]
            timed = g[WARMUP + 1:WARMUP + 1 + ITERS]
            d = [int(r["Duration (ns)"]) / 1e3 for r in timed]
            t0 = [int(r["Start (ns)"]) / 1e3 for r in timed]
            gaps = [t0[j + 1] - t0[j] for j in range(len(t0) - 1)]
            idle = [t0[j + 1] - (t0[j] + d[j]) for j in range(len(t0) - 1)]
            grid = f"{timed[0]['GrdX']}x{timed[0]['GrdY']}"
            out.append(f"{size:>10} {grid:>6} {st.median(d):>10.1f} {st.median(gaps):>18.1f} {st.median(idle):>8.1f}")
    return "\n".join(out)


def _summaries(paths, top=12):
    import csv

    out = []
    for report, cols in (("cuda_api_sum", ("Name", "Num Calls", "Med (ns)", "Total Time (ns)")),
                         ("nvtx_sum", ("Range", "Instances", "Med (ns)", "Total Time (ns)"))):
        if report not in paths:
            continue
        rows = list(csv.DictReader(open(paths[report])))
        if not rows:
            continue
        name_col = cols[0] if cols[0] in rows[0] else list(rows[0])[-1]
        out.append(f"## {report} (median per call in us)")
        for r in rows[:top]:
            out.append(f"  {r.get(name_col, '?')[:60]:<60} {r.get(cols[1], ''):>8} {float(r.get(cols[2]) or 0) / 1e3:>10.2f}")
    return "\n".join(out)


WARMUP, ITERS = 5, 20
def _profile_sizes(max_bytes):
    """nccl_perf's sizes: 8 B, x4 per step, up to max_bytes."""
    sizes, b = [], 8
    while b <= max_bytes:
        sizes.append(b)
        b *= 4
    return sizes


PROFILE_ENV = {"PERF_COLLS": "all_reduce", "PERF_MIN_BYTES": "8",
               "PERF_WARMUP": str(WARMUP), "PERF_ITERS": str(ITERS), "NCCL_ALGO": "Ring", "NCCL_PROTO": "LL"}


def _parse_cpus(text):
    """"0-3,8" -> [0, 1, 2, 3, 8]"""
    cpus = []
    for item in text.strip().split(","):
        if item:
            a, _, b = item.partition("-")
            cpus.extend(range(int(a), int(b or a) + 1))
    return cpus


def _cpu_str(cpus):
    """[0, 1, 2, 3, 8] -> "0-3,8"."""
    out, cpus = [], sorted(cpus)
    i = 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def _read(path):
    try:
        return open(path).read().strip()
    except OSError as e:
        return f"n/a ({e.strerror})"


def _gpu_local_cpus(gpu):
    """CPUs local to the GPU (its NUMA node), from sysfs; None if unknown."""
    try:
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", str(gpu)],
                             capture_output=True, text=True).stdout.strip()
        return _parse_cpus(open(f"/sys/bus/pci/devices/{bus[-12:].lower()}/local_cpulist").read())
    except (OSError, ValueError):
        return None


def _cpu_info(ngpus):
    """What CPU the container actually has: count, allowed set, cgroup limits, CPUs local to each GPU."""
    model = [l.split(":", 1)[1].strip() for l in _read("/proc/cpuinfo").splitlines() if l.startswith("model name")]
    lines = [f"cpu model: {model[0] if model else 'n/a'}",
             f"os.cpu_count: {os.cpu_count()}",
             f"allowed cpus (sched_getaffinity): {_cpu_str(os.sched_getaffinity(0))}",
             f"cgroup cpu.max: {_read('/sys/fs/cgroup/cpu.max')}",
             f"cgroup cpu.weight: {_read('/sys/fs/cgroup/cpu.weight')}",
             f"cgroup cpuset.cpus.effective: {_read('/sys/fs/cgroup/cpuset.cpus.effective')}",
             f"kernel: {_read('/proc/version')}"]
    for g in range(ngpus):
        local = _gpu_local_cpus(g)
        lines.append(f"GPU {g} local cpus: {_cpu_str(local) if local else 'n/a'}")
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,serial,pci.bus_id", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    lines += [f"gpu: {l}" for l in gpus]
    return "\n".join(f"# cpu: {l}" for l in lines)


def _rank_cpus(gpu_of_rank, per_rank):
    """A separate set of per_rank CPUs for each rank, taken from the allowed CPUs
    local to the rank's GPU (all allowed CPUs if that is unknown)."""
    allowed = sorted(os.sched_getaffinity(0))
    used, out = set(), []
    for g in gpu_of_rank:
        local = _gpu_local_cpus(g)
        pool = [c for c in allowed if local is None or c in local] or allowed
        free = [c for c in pool if c not in used]
        if len(free) < per_rank:
            raise RuntimeError(f"not enough CPUs for {per_rank} per rank: pool {_cpu_str(pool)}, used {_cpu_str(used)}")
        out.append(free[:per_rank])
        used.update(free[:per_rank])
    return out


def _collect(out_dir, name, rep_path, extra_text, max_bytes):
    nsys = _nsys()
    paths = _stats(nsys, rep_path, out_dir, name)
    text = extra_text + "\n"
    if "cuda_gpu_trace" in paths:
        text += analyze_trace(paths["cuda_gpu_trace"], _profile_sizes(max_bytes), WARMUP + ITERS + 2) + "\n"
    text += _summaries(paths) + "\n"
    files = {os.path.basename(rep_path): open(rep_path, "rb").read()}
    for path in paths.values():
        files[os.path.basename(path)] = open(path, "rb").read()
    return {"text": text, "files": files}


def _nsys_nccl(channels, max_bytes, partition, tag, out_dir):
    """NCCL, 2 GPUs, one process per GPU, both in one nsys session."""
    os.makedirs(out_dir, exist_ok=True)
    exe = _build_nccl(ARCH)
    env = {**os.environ, **PROFILE_ENV, "PERF_MAX_BYTES": str(max_bytes), "NCCL_NVLS_ENABLE": "0", "NCCL_MIN_CTAS": str(channels),
           "NCCL_MAX_CTAS": str(channels), "NCCL_MIN_NCHANNELS": str(channels), "NCCL_MAX_NCHANNELS": str(channels),
           "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "NCCL_COMM_ID": "127.0.0.1:29500",
           "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT"}
    cpu_info = _cpu_info(2)
    pre = ["", ""]
    if partition:
        # Each rank process on its own CPUs; NCCL must not replace that affinity.
        cpus = _rank_cpus([0, 1], CPUS_PER_RANK)
        pre = [f"taskset -c {_cpu_str(c)} " for c in cpus]
        env["NCCL_IGNORE_CPU_AFFINITY"] = "1"
        cpu_info += "\n" + "\n".join(f"# cpu: rank {i} on cpus {_cpu_str(c)}" for i, c in enumerate(cpus))
    script = (f"RANK=0 LOCAL_RANK=0 {pre[0]}{exe} > {out_dir}/rank0.log 2>&1 & p0=$!; "
              f"RANK=1 LOCAL_RANK=1 {pre[1]}{exe} > {out_dir}/rank1.log 2>&1 & p1=$!; "
              "wait $p0 || exit 1; wait $p1 || exit 1")
    rep = f"{out_dir}/nccl_allreduce_ll_2gpu_{channels}ch{'_part' if partition else ''}{'_' + tag if tag else ''}"
    r = subprocess.run([_nsys(), "profile", *NSYS_FLAGS, "-o", rep, "bash", "-c", script], env=env,
                       capture_output=True, text=True, timeout=BIN_TIMEOUT)
    logs = "".join(open(f"{out_dir}/rank{i}.log").read() for i in range(2) if os.path.exists(f"{out_dir}/rank{i}.log"))
    if r.returncode != 0 or not os.path.exists(rep + ".nsys-rep"):
        raise RuntimeError(f"nsys/NCCL failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}\n{logs[-3000:]}")
    info = [l.split("NCCL INFO ")[-1] for l in logs.splitlines() if "coll channels" in l]
    bench = [l for l in open(f"{out_dir}/rank0.log").read().splitlines() if "NCCL" not in l or l.startswith("#")]
    head = (f"# NCCL {NCCL_VERSION}, 2 x {GPU}, Ring/LL, {channels} channels, NVLS off, "
            f"cpu={2 * CPUS_PER_RANK} reserved, {'partitioned' if partition else 'not partitioned'}\n"
            + cpu_info + "\n"
            + "\n".join(f"# NCCL_DEBUG: {l}" for l in dict.fromkeys(info)) + "\n"
            + "\n".join(l for l in bench if not l.startswith("csv,")))
    res = _collect(out_dir, os.path.basename(rep), rep + ".nsys-rep", head, max_bytes)
    res["files"]["rank0.log"] = open(f"{out_dir}/rank0.log", "rb").read()
    res["files"]["rank1.log"] = open(f"{out_dir}/rank1.log", "rb").read()
    res["files"]["nsys_stdout.txt"] = (r.stdout + "\n" + r.stderr).encode()
    res["files"]["cpu_info.txt"] = (cpu_info + "\n").encode()
    return res


def _nsys_smccl(channels, max_bytes, partition, tag, out_dir, mode="smccl"):
    """smccl, 2 ranks on 1 GPU; GPU 0 of the container. mode: a key of SMCCL_MODES."""
    os.makedirs(out_dir, exist_ok=True)
    work = f"{WORK}/smccl"
    if not os.path.exists(f"{work}/build/nccl_perf"):  # build once per container
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "results"))
        _run(["make", "-C", work, f"ARCH={ARCH}", "-j8", "build/nccl_perf"])
    env = {**os.environ, **PROFILE_ENV, "PERF_MAX_BYTES": str(max_bytes), "SMCCL_NCHANNELS": str(channels),
           "SMCCL_GREEN_CTX": "0", "SMCCL_PROCS": "0", **SMCCL_MODES[mode]}
    cpu_info = _cpu_info(1)
    if partition:
        # Each rank thread on its own CPUs (csrc/launcher.cu, SMCCL_RANK_CPUS).
        env["SMCCL_RANK_CPUS"] = ";".join(_cpu_str(c) for c in _rank_cpus([0, 0], CPUS_PER_RANK))
    rep = (f"{out_dir}/smccl_allreduce_ll_2r_{channels}ch{mode[len('smccl'):]}{'_part' if partition else ''}"
           f"{'_' + tag if tag else ''}")
    with _Mps(mode.startswith("smccl_procs")):
        env.update({k: os.environ[k] for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY") if k in os.environ})
        r = subprocess.run([_nsys(), "profile", *NSYS_FLAGS, "-o", rep, f"{work}/build/nccl_perf", "--ranks", "2",
                            "--local-ranks", "2"], env=env, capture_output=True, text=True, timeout=BIN_TIMEOUT)
    if r.returncode != 0 or not os.path.exists(rep + ".nsys-rep"):
        raise RuntimeError(f"nsys/smccl failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    pinned = [f"# cpu: {l.split('smccl: ', 1)[1]}" for l in (r.stdout + r.stderr).splitlines() if "smccl: rank" in l]
    cpu_info += "".join("\n" + l for l in pinned)
    head = (f"# smccl{SMCCL_MODE_TEXT[mode]}, 1 x {GPU}, 2 ranks, Ring/LL, {channels} channels, "
            f"cpu={2 * CPUS_PER_RANK} reserved, {'partitioned' if partition else 'not partitioned'}\n"
            + cpu_info + "\n"
            + "\n".join(l for l in r.stdout.splitlines()
                        if not l.startswith("csv,") and "nsys" not in l.lower() and "smccl: rank" not in l))
    res = _collect(out_dir, os.path.basename(rep), rep + ".nsys-rep", head, max_bytes)
    res["files"]["nsys_stdout.txt"] = (r.stdout + "\n" + r.stderr).encode()
    res["files"]["cpu_info.txt"] = (cpu_info + "\n").encode()
    return res


@app.function(gpu=f"{GPU}:2", cpu=2 * CPUS_PER_RANK, timeout=3600)
def nsys_nccl_2gpu(channels: int, max_bytes: int, partition: bool = False, tag: str = "") -> dict:
    return _nsys_nccl(channels, max_bytes, partition, tag, f"{WORK}/nsys")


@app.function(gpu=GPU, cpu=2 * CPUS_PER_RANK, timeout=3600)
def nsys_smccl_1gpu(channels: int, max_bytes: int, partition: bool = False, tag: str = "") -> dict:
    return _nsys_smccl(channels, max_bytes, partition, tag, f"{WORK}/nsys")


def _sweep(side, channels, sweep_bytes):
    """One run of the benchmark without a profiler: all_reduce, Ring/LL, 8 B to sweep_bytes."""
    perf_env = {**_perf_env("all_reduce", sweep_bytes, ITERS), "PERF_WARMUP": str(WARMUP)}
    if side == "nccl":
        return run_nccl(2, [(channels, "LL")], perf_env, "Ring", 0)[_label(channels, "LL")]
    with _Mps(side.startswith("smccl_procs")):
        return run_smccl(2, [(channels, "LL")], {**perf_env, "SMCCL_GREEN_CTX": "0", "SMCCL_PROCS": "0",
                                                  **SMCCL_MODES[side]}, "Ring")[_label(channels, "LL")]


@app.function(gpu=f"{GPU}:2", cpu=2 * CPUS_PER_RANK, timeout=3600)
def nsys_same_2gpu(channels: int, max_bytes: int, rounds: int, tag: str, sweep_bytes: int = 0,
                   sides: list = None) -> dict:
    """NCCL (GPUs 0 and 1) and smccl's modes (SMCCL_MODES, GPU 0) in one container, so
    all see the same CPUs and GPUs. They run one at a time, `rounds` times each,
    rotating which goes first so drift over time favours none. Each round profiles
    every side, then (sweep_bytes > 0) runs each without a profiler from 8 B to
    sweep_bytes."""
    sides = sides or ["nccl", "smccl", "smccl_green"]
    out = {}
    sweep = []
    for i in range(rounds):
        order = sides[i % len(sides):] + sides[:i % len(sides)]
        for side in order:
            name = f"{side}_r{i + 1}"
            d = f"{WORK}/nsys/{name}"
            if side == "nccl":
                out[name] = _nsys_nccl(channels, max_bytes, False, f"{tag}_r{i + 1}", d)
            else:
                out[name] = _nsys_smccl(channels, max_bytes, False, f"{tag}_r{i + 1}", d, mode=side)
        if sweep_bytes > 0:
            for side in order:
                sweep.append(f"\n==== sweep {side}_r{i + 1} (no profiler) ====\n{_sweep(side, channels, sweep_bytes)}")
    if sweep:
        out["sweep"] = {"text": "".join(sweep), "files": {"sweep.txt": "".join(sweep).encode()}}
    return out


@app.local_entrypoint()
def profile(channels: int = 8, max_bytes: int = 128 << 20, partition: str = "off", what: str = "both",
            same: bool = False, rounds: int = 2, sweep_bytes: int = 0,
            sides: str = "nccl,smccl,smccl_green,smccl_procs,smccl_procs_green"):
    """Nsight Systems: all_reduce, 2 ranks, Ring/LL, `channels` channels, 8 B to `max_bytes`;
    NCCL on 2 GPUs vs smccl on 1. --max-bytes 8 profiles only the 8-byte case.
    --partition off|on|both: give each rank its own CPUS_PER_RANK CPUs (NCCL: taskset per
    rank process; smccl: SMCCL_RANK_CPUS per rank thread); both runs each side twice.
    --what both|nccl|smccl: which side to profile.
    --same: NCCL and smccl's modes in one 2-GPU container (same CPUs and GPUs), `rounds`
    runs of each, rotating which goes first; --partition and --what do not apply.
    --sides: with --same, which: nccl and keys of SMCCL_MODES (smccl, smccl_green,
    smccl_procs, smccl_procs_green). --sweep-bytes N: with --same, also run each
    without a profiler from 8 B to N bytes every round."""
    if partition not in ("off", "on", "both"):
        raise SystemExit("--partition: off, on or both")
    if what not in ("both", "nccl", "smccl"):
        raise SystemExit("--what: both, nccl or smccl")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    calls = {}
    side_list = [x for x in sides.split(",") if x]
    for x in side_list:
        if x != "nccl" and x not in SMCCL_MODES:
            raise SystemExit(f"--sides: unknown '{x}'")
    same_call = nsys_same_2gpu.spawn(channels, max_bytes, rounds, stamp, sweep_bytes, side_list) if same else None
    for part in [] if same else {"off": [False], "on": [True], "both": [False, True]}[partition]:
        sfx = "_part" if part else ""
        if what in ("both", "nccl"):
            calls["nccl" + sfx] = nsys_nccl_2gpu.spawn(channels, max_bytes, part, stamp)
        if what in ("both", "smccl"):
            calls["smccl" + sfx] = nsys_smccl_1gpu.spawn(channels, max_bytes, part, stamp)
    out_dir = REPO / "modal" / "results" / "nsys" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    report = [f"# Nsight Systems on Modal {GPU}: all_reduce, 2 ranks, Ring/LL, {channels} channels, "
              f"sizes 8 B to {max_bytes} B, cpu={CPUS_PER_RANK} per rank reserved, partition {partition}"]
    results = {}
    if same:
        report[0] += f", same container, {rounds} rounds"
        try:
            results = same_call.get()
        except Exception as e:
            report.append(f"\n==== same container: FAILED\n{e}")
    for name, call in calls.items():
        try:
            results[name] = call.get()
        except Exception as e:
            report.append(f"\n==== {name}: FAILED\n{e}")
    for name, res in results.items():
        sub = out_dir / name
        sub.mkdir(exist_ok=True)
        for fname, data in res["files"].items():
            (sub / fname).write_bytes(data)
        report.append(f"\n==== {name} ====\n{res['text']}")
    text = "\n".join(report) + "\n"
    print(text)
    (out_dir / "summary.txt").write_text(text)
    print(f"saved {out_dir}")


@app.function(gpu=GPU, cpu=2 * CPUS_PER_RANK, timeout=600)
def green_ctx_1gpu(iters: int) -> str:
    exe = f"{WORK}/green_ctx_probe"
    _run(["nvcc", "-std=c++17", "-O2", f"-arch={ARCH}", f"{SRC}/tests/green_ctx_probe.cu", "-lcuda", "-o", exe])
    r = subprocess.run([exe, str(iters)], capture_output=True, text=True, timeout=300)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return f"# {smi.strip()}\n{r.stdout}{r.stderr[-3000:]}" + ("" if r.returncode == 0 else f"# exit {r.returncode}\n")


@app.local_entrypoint()
def green_ctx(iters: int = 2000):
    """Sanity check of CUDA green contexts (tests/green_ctx_probe.cu) on one GPU."""
    text = green_ctx_1gpu.remote(iters)
    print(text)
    out = REPO / "modal" / "results" / f"green_ctx_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.write_text(text)
    print(f"saved {out}")


@app.function(gpu=GPU, cpu=2 * CPUS_PER_RANK, timeout=1800)
def rank_modes_1gpu(iters: int, rounds: int) -> str:
    env = dict(os.environ, ARCH=ARCH)
    # Stream each line to the Modal log as it comes, so a stuck step still shows the ones before it.
    p = subprocess.Popen(["bash", f"{SRC}/tests/rank_modes_test.sh", f"{WORK}/rank_modes", str(iters), str(rounds)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    return "".join(lines) + ("" if rc == 0 else f"# exit {rc}\n")


@app.local_entrypoint()
def rank_modes(iters: int = 2000, rounds: int = 3):
    """Two ranks on one GPU: cooperative kernel, green contexts and MPS (tests/rank_modes_test.sh)."""
    text = rank_modes_1gpu.remote(iters, rounds)
    out = REPO / "modal" / "results" / f"rank_modes_{GPU}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    out.write_text(text)
    print(f"saved {out}")

"""Run an nccl-tests binary unchanged on smccl: one process per rank on one GPU, under MPS.

    make nccl-tests                                  # builds $(BUILD)/nccl-tests from ../nccl-tests
    python scripts/nccl_tests.py --ranks 8 all_reduce_perf -b 8 -e 64M -f 4 -c 1
    python scripts/nccl_tests.py --ranks 16 --local-ranks 8 --pct 6 reduce_scatter_perf -d bfloat16 -b 1M -e 64M

Each rank is a process, as with mpirun or srun and one GPU per process, started
with nccl-tests' launcher-free mode: NCCL_COMM_ID (the same unique id for every
rank), NCCL_TESTS_COMM_RANK / NCCL_TESTS_COMM_NRANKS, NCCL_TESTS_DEVICE=0 (every
rank on device 0), and -t 1 -g 1. smccl's NCCL API layer runs with SMCCL_PROCS=1
(see csrc/nccl_api.cu). The ranks share the GPU through a private MPS daemon;
--pct sets CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, the share of the SMs each rank's
process may use (one GPU per rank at 100 / nRanks).

Simulation inputs, as for any smccl run: --local-ranks (LOCAL_WORLD_SIZE: ranks
per node, sets the tree topology), --channels (SMCCL_NCHANNELS), --algo and
--proto (NCCL_ALGO, NCCL_PROTO). Rank 0's output is printed; the other ranks'
output is shown only if they fail.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(ROOT, "build", "nccl-tests")


class Mps:
    """A private MPS daemon: its own pipe and log directories, stopped on exit."""

    def __init__(self, enabled=True):
        self.enabled, self.env, self.dir = enabled, {}, None

    def __enter__(self):
        if self.enabled:
            # Short path: the pipe directory's path length is limited.
            self.dir = tempfile.mkdtemp(prefix="mps", dir=os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
            os.makedirs(f"{self.dir}/p")
            os.makedirs(f"{self.dir}/l")
            self.env = {"CUDA_MPS_PIPE_DIRECTORY": f"{self.dir}/p", "CUDA_MPS_LOG_DIRECTORY": f"{self.dir}/l"}
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env={**os.environ, **self.env}, check=True)
        return self

    def __exit__(self, *exc):
        if self.enabled:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env={**os.environ, **self.env},
                           check=False, capture_output=True)
            shutil.rmtree(self.dir, ignore_errors=True)


def remove_shm(comm_id):
    """Remove /dev/shm/smccl_<hash>* of one NCCL_COMM_ID (named as procName in csrc/nccl_api.cu)."""
    raw = comm_id.encode()[:127].ljust(128, b"\0")
    h = 1469598103934665603
    for b in raw:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    prefix = f"smccl_{h:016x}"
    for name in os.listdir("/dev/shm"):
        if name.startswith(prefix):
            try:
                os.unlink(os.path.join("/dev/shm", name))
            except OSError:
                pass


def run(binary, test_args, ranks, local_ranks=None, pct=None, channels=None, algo=None, proto=None, mps=True,
        timeout=600, extra_env=None, stdout=None):
    """Run one nccl-tests binary; return (exit code, rank 0's output)."""
    path = binary if os.sep in binary else os.path.join(BIN_DIR, binary)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run make nccl-tests")
    comm_id = f"smccl:nt{os.getpid()}"
    base = {**os.environ, "SMCCL_PROCS": "1", "NCCL_COMM_ID": comm_id, "NCCL_TESTS_COMM_NRANKS": str(ranks),
            "NCCL_TESTS_DEVICE": "0", "LOCAL_WORLD_SIZE": str(local_ranks or ranks), **(extra_env or {})}
    if channels:
        base["SMCCL_NCHANNELS"] = str(channels)
    if algo:
        base["NCCL_ALGO"] = algo
    if proto:
        base["NCCL_PROTO"] = proto
    args = [path, "-t", "1", "-g", "1"] + list(test_args)
    with Mps(mps) as m, tempfile.TemporaryDirectory() as logs:
        env = {**base, **m.env}
        if pct is not None:
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(pct)
        procs = []
        for r in range(ranks):
            renv = {**env, "NCCL_TESTS_COMM_RANK": str(r), "LOCAL_RANK": str(r % (local_ranks or ranks))}
            out = subprocess.PIPE if r == 0 else open(os.path.join(logs, f"rank{r}.log"), "w")
            procs.append(subprocess.Popen(args, env=renv, stdout=out, stderr=subprocess.STDOUT, text=True,
                                          start_new_session=True))
        lines = []
        try:
            for line in procs[0].stdout:
                lines.append(line)
                if stdout is not None:
                    stdout.write(line)
                    stdout.flush()
            codes = [p.wait(timeout=timeout) for p in procs]
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            for p in procs:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            codes = [p.wait() for p in procs]
            lines.append(f"smccl: killed after {timeout} s\n")
        finally:
            remove_shm(comm_id)
        bad = [r for r, c in enumerate(codes) if c != 0]
        for r in bad[:4]:
            if r == 0:
                continue
            with open(os.path.join(logs, f"rank{r}.log")) as f:
                tail = f.read()[-2000:]
            msg = f"--- rank {r} exited with {codes[r]}:\n{tail}"
            lines.append(msg)
            if stdout is not None:
                stdout.write(msg)
        return (max(codes, key=abs) if bad else 0), "".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--ranks", "-n", type=int, required=True)
    ap.add_argument("--local-ranks", type=int, help="ranks per node (default: all ranks on one node)")
    ap.add_argument("--pct", type=int, help="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE per rank")
    ap.add_argument("--channels", type=int, help="SMCCL_NCHANNELS (default 1)")
    ap.add_argument("--algo", help="NCCL_ALGO, e.g. ring, tree, pat")
    ap.add_argument("--proto", help="NCCL_PROTO, e.g. simple, ll, ll128")
    ap.add_argument("--no-mps", action="store_true", help="no MPS daemon (the processes then take turns on the GPU)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("binary", help="nccl-tests binary in build/nccl-tests, e.g. all_reduce_perf")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="nccl-tests arguments")
    a = ap.parse_args()
    code, _ = run(a.binary, a.args, a.ranks, a.local_ranks, a.pct, a.channels, a.algo, a.proto, not a.no_mps,
                  a.timeout, stdout=sys.stdout)
    sys.exit(code)


if __name__ == "__main__":
    main()

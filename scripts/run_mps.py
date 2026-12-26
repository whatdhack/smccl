"""Run a command under a private MPS daemon with SMCCL_PROCS=1: smccl's launcher then runs one process per rank.

    python scripts/run_mps.py ./build/test_device_api --ranks 4
    python scripts/run_mps.py ./build/nccl-examples/rmsnorm_lsa --ranks 4

The daemon is started with its own pipe and log directories and stopped afterwards
(scripts/nccl_tests.py, Mps). Exit status: the command's.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nccl_tests import Mps  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with Mps(True) as mps:
        env = {**os.environ, **mps.env, "SMCCL_PROCS": "1"}
        return subprocess.run(sys.argv[1:], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())

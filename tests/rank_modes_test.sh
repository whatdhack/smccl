#!/bin/bash
# The rows of "SMs per rank: cooperative kernel, green contexts and MPS" in
# NCCL_vs_smccl_on_B200.md, each running a proxy 8-byte all_reduce
# (tests/rank_modes_probe.cu), for a number of rounds, rotating the order of the
# rows each round; then each row's calls of all rounds pooled.
#   tests/rank_modes_test.sh [build_dir] [iters] [rounds]
# The MPS rows run under an MPS daemon this script starts with private pipe and
# log directories, so it does not touch a daemon other users may run; it stops
# the daemon after each MPS row and on exit.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../build}
iters=${2:-2000}
rounds=${3:-3}
mkdir -p "$out"
arch=${ARCH:-native}
nvcc -std=c++17 -O2 -arch=$arch "$here/rank_modes_probe.cu" -lcuda -o "$out/rank_modes_probe" || exit 1
nvidia-smi --query-gpu=name,driver_version,compute_mode --format=csv,noheader
lat=$out/rank_modes_lat
rm -rf "$lat" && mkdir -p "$lat"

mps=$(mktemp -d)
pipe=$mps/pipe log=$mps/log
mkdir -p "$pipe" "$log"
mpsOn() { CUDA_MPS_PIPE_DIRECTORY=$pipe CUDA_MPS_LOG_DIRECTORY=$log nvidia-cuda-mps-control -d && sleep 1; }
mpsOff() { echo quit | CUDA_MPS_PIPE_DIRECTORY=$pipe nvidia-cuda-mps-control >/dev/null 2>&1; sleep 1; }
trap mpsOff EXIT

# name|mps|pct|procs sms launch
rows=("coop|0||1 none coop" "green|0||1 green rank" "mps_green2|1||2 green rank" "mps_pct50|1|50|2 none rank"
      "mps_green1|1||1 green rank")
for ((r = 0; r < rounds; r++)); do
  echo "== round $((r + 1))"
  for ((i = 0; i < ${#rows[@]}; i++)); do
    IFS='|' read -r name m pct args <<< "${rows[$(((i + r) % ${#rows[@]}))]}"
    env=(PROBE_LAT_FILE="$lat/$name")
    if [ "$m" = 1 ]; then
      mpsOn || { echo "  cannot start the MPS daemon"; exit 1; }
      env+=(CUDA_MPS_PIPE_DIRECTORY="$pipe")
      [ -n "$pct" ] && env+=(CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$pct")
    fi
    env "${env[@]}" timeout -s KILL 120 "$out/rank_modes_probe" "$iters" $args || echo "  (exit $?)"
    [ "$m" = 1 ] && mpsOff
  done
done

echo "== pooled over $rounds rounds, both ranks (us)"
python3 -I - "$lat" <<'PY'
import os, statistics as st, sys
d = sys.argv[1]
for n in ("coop", "green", "mps_green2", "mps_pct50", "mps_green1"):
    p = os.path.join(d, n)
    if not os.path.exists(p): continue
    v = [float(x) for x in open(p)]
    print(f"{n:12s} n={len(v)} min={min(v):.2f} max={max(v):.2f} median={st.median(v):.2f} avg={st.mean(v):.2f} sd={st.stdev(v):.2f}")
PY

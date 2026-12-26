#!/bin/bash
# NVIDIA's NCCL EP ep_test (or ep_bench), unchanged, on smccl: one process per rank under MPS.
#   make nccl-ep
#   scripts/nccl_ep.sh RANKS [ep_test|ep_bench] [APP ARGS...]     e.g. scripts/nccl_ep.sh 4 ep_test -a ht
#
# Environment it sets (each overridable):
#   NVCC_EXTRA_FLAGS     the JIT-compiled kernels get the GIN-off flags smccl's headers need
#   NCCL_EP_JIT_CACHE_DIR
#   NCCL_EP_COMM_SMS     SMs per rank: every rank's kernel must be resident at once (they wait on
#                        each other); default 3/4 of the GPU's SMs / RANKS
#
# GB10 (48 SMs, 99 KB shared memory per block) passes LL and HT at 2 and 4 ranks and HT at 8 with
# -d 2048 (LL combine at hidden 7168 needs more shared memory than GB10 has); LL at 8 ranks needs
# >= 64 experts (top-k 8) and so more SMs per rank than 8 co-resident ranks get on GB10.
set -e
cd "$(dirname "$0")/.."
RANKS=${1:?usage: $0 RANKS [ep_test|ep_bench] [APP ARGS...]}
BIN=${2:-ep_test}
shift $(( $# >= 2 ? 2 : 1 ))
PY=${PYTHON:-python}
: "${NVCC_EXTRA_FLAGS:=-DNCCL_GIN_GDAKI_ENABLE=0 -DNCCL_GIN_EFA_GDA_ENABLE=0 -DNCCL_GIN_GPI_ENABLE=0}"
: "${NCCL_EP_JIT_CACHE_DIR:=${TMPDIR:-/tmp}/smccl_nccl_ep_jit}"
if [ -z "$NCCL_EP_COMM_SMS" ]; then
  SMS=$($PY -c 'import torch; print(torch.cuda.get_device_properties(0).multi_processor_count)')
  # 3/4 of the SMs split over the ranks: with an exact split (2 x 24 on GB10) LL failed.
  NCCL_EP_COMM_SMS=$(( SMS * 3 / 4 / RANKS ))
fi
export NVCC_EXTRA_FLAGS NCCL_EP_JIT_CACHE_DIR NCCL_EP_COMM_SMS
exec $PY scripts/run_mps.py ./build/nccl-ep/$BIN --ranks "$RANKS" -- "$@"

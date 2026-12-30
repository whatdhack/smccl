# SMCCL: multi-rank NCCL on a single GPU

SMCCL runs NVIDIA's NCCL with many ranks on one GPU. Each rank is a set of SMs
instead of a whole GPU. NCCL's device code (algorithms, primitives and
protocols) is compiled unmodified from `third_party/nccl` (NCCL 2.32.3). A host
shim replaces NCCL's initialization, topology, transport and launch code, and
the connectors between ranks are buffers in the GPU's memory.

Use it to develop, test and debug distributed GPU code without a multi-GPU
machine. Reductions follow NCCL's order, so numerical results match those of a
multi-GPU run. Absolute times do not, because all ranks share one GPU.

SMCCL is an independent project. It is not an NVIDIA product.

## What runs on it

- **Collectives:** all_reduce, all_gather, reduce_scatter, broadcast and
  reduce, with NCCL's Ring, Tree and PAT algorithms and its Simple, LL and
  LL128 protocols, for every NCCL data type and built-in reduction operator.
- **Point-to-point:** send/recv, all-to-all, gather and scatter.
- **Communicators:** `ncclCommSplit` and group calls.
- **NCCL applications:** an NCCL API layer (`libsmccl_nccl.so`) runs code
  written for NCCL, including NVIDIA's nccl-tests, without changes.
- **The device API:** windows, LSA pointers and LSA barriers. NVIDIA's NCCL EP
  runs on it unmodified.
- **Python bindings** for PyTorch tensors, with tensor-parallel layers, a GPT
  trained with TP x DP, and a pipeline-parallel GPT built on them.

### Three launch modes

| Mode | Ranks | Kernels per collective | How to select it |
|---|---|---|---|
| cooperative (default) | rows of one tensor (Python), or threads of one process (NCCL API) | one for all ranks: `blockIdx.y` is the rank, `blockIdx.x` the channel | `mode="coop"` |
| green contexts | the same | one per rank, on the rank's set of SMs | `mode="green"`, or `SMCCL_GREEN_CTX=1` |
| process per rank | processes under CUDA MPS | one per rank | `SMCCL_PROCS=1` (`scripts/run_mps.py`) |

## Requirements

- Linux, and an NVIDIA GPU. SMCCL was tested on GB10 (`sm_121`, 48 SMs) and
  B200 (`sm_100`, 148 SMs). Other architectures have not been tested.
- CUDA toolkit 13.0 (`nvcc` on the `PATH`), a C++17 host compiler, GNU make and
  Python 3.
- PyTorch built for CUDA 13 and NumPy, for the Python bindings and most tests
  (tested with PyTorch 2.13.0).
- `nRanks * nChannels` must not exceed the number of SMs.

## Build and first run

```
git clone https://github.com/whatdhack/smccl && cd smccl
make -j20                           # GB10. On B200: make -j20 ARCH=sm_100
python tests/test_split.py          # communicator split and group calls
./build/test_nccl_api --ranks 4 --local-ranks 2   # the NCCL API, with result checks
```

The build compiles 514 kernels, which takes about a minute with 20 jobs. The
libraries are `build/libsmccl.so` (used by the Python bindings) and
`build/libsmccl_nccl.so` (the NCCL API).

Run this from the root of the repository:

```python
import torch, smccl
comm = smccl.Comm(n_ranks=8, n_channels=2, local_ranks=4)   # 2 nodes of 4 ranks
x = torch.randn(8, 1 << 20, device="cuda")   # row r = rank r's buffer
y = torch.empty_like(x)
comm.all_reduce(x, y, algo="ring", proto="simple")
comm.wait(timeout_ms=10000)                  # aborts the kernel on timeout
print((y[3] - x.sum(0)).abs().max())         # rounding error only
```

## Tests and benchmarks

```
python tests/test_collectives.py     # 1142 cases against PyTorch and NumPy
python tests/test_dtypes.py          # every data type and reduction operator
python tests/test_split.py           # communicator split, group calls
python tests/test_sendrecv.py        # point-to-point
python tests/test_tp.py              # tensor-parallel layers
python tests/test_gpt.py             # GPT with TP x DP on 16 ranks, fp32
python tests/test_gpt_bf16.py        # the same in bf16
python tests/test_gpt_ppr.py         # the same, one process per rank under MPS
python tests/test_gpt_pp.py          # pipeline-parallel GPT
./build/test_nccl_api --ranks 16 --local-ranks 8     # NCCL API
./build/test_device_api --ranks 4 --local-ranks 4    # NCCL device API

python bench/bench.py --ranks 8 --coll all_reduce    # bandwidth sweep
python bench/step_bench.py --dtype bf16              # GPT training step
python bench/reduction_error.py                      # bf16 reduction error
./build/nccl_perf --ranks 4 --local-ranks 4          # NCCL API benchmark
```

`SMCCL_TEST_MODE=green` runs `test_tp.py`, `test_gpt.py`, `test_sendrecv.py`
and `test_gpt_pp.py` with green contexts.

To run NVIDIA's own programs, clone them next to this repository or pass their
location to `make`:

```
git clone https://github.com/NVIDIA/nccl-tests ../nccl-tests
make nccl-tests                                      # or NCCL_TESTS=<clone>
python scripts/nccl_tests.py --ranks 8 all_reduce_perf -b 8 -e 128M -f 4 -c 1

git clone https://github.com/NVIDIA/nccl-extensions ../nccl-extensions
make nccl-ep                                         # or NCCL_EXT=<clone>
scripts/nccl_ep.sh 4 ep_test -a ht
scripts/nccl_ep.sh 4 ep_test -a ll -d 2048           # GB10 has too little shared memory for LL at 7168
```

## Paper and citation

The paper, [*SMCCL: Multi-Rank NCCL on a Single GPU*](https://arxiv.org/abs/2612.43155)
(arXiv:2612.43155), describes the design, the validation and the calibration
against real NCCL on B200. Its line numbers refer to the tag `v1.0`. Measurements are in
`NCCL_vs_smccl_on_B200.md`, and raw data is in `modal/results/` and
`bench/results/`. In the `step_*.json` files, the variant `dense` is the model
without parallelism, which `bench/step_bench.py` now calls `unsharded`. `python paper/figures/make_figures.py modal/results` redraws
the paper's latency and calibration figures (it needs matplotlib).

```
@misc{smccl,
  author = {Subrata Goswami},
  title  = {{SMCCL}: Multi-Rank {NCCL} on a Single {GPU}},
  year   = {2026},
  eprint = {2612.43155},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url    = {https://arxiv.org/abs/2612.43155}
}
```

## License

SMCCL is licensed under the Apache License 2.0 (`LICENSE`). The files in
`third_party/nccl` are NVIDIA's, copied verbatim under NCCL's license
(`third_party/nccl/LICENSE.txt`). See `NOTICE`.

## Reference

### Mapping

| NCCL | smccl |
|---|---|
| GPU / rank | `nChannels` CTAs, one per SM |
| channel | one CTA (`blockIdx.x`) |
| communicator | `smcclComm`: one `ncclKernelComm` + `ncclDevChannel`s per rank, built by `csrc/comm.cu` |
| connector (`ncclConnInfo`) | p2p layout in global memory: sender's head, receiver's tail and buffers |
| node, localRank, localRanks | nodes of `localRanks` consecutive ranks (`nNodes = nRanks / localRanks`); rank r is on node `r / localRanks` with localRank `r % localRanks`; sets the tree and PAT topology |
| `ncclCommSplit(color, key)`, `splitShare` | `smcclCommSplit`; Python `Comm.split(color, key)` for all ranks at once |
| group call (`ncclGroupStart/End`) | `smcclGroupStart/End`: collectives of several communicators fused into one launch |
| kernel launch per rank | one launch for all ranks; `ncclKernelMain` gets `args + blockIdx.y * 4096` |
| one NCCL CTA per SM (registers, shared memory) | one CTA per SM enforced: `__launch_bounds__(NCCL_MAX_NTHREADS, 1)` and shared-memory padding |

### Layout

```
third_party/nccl/   files copied verbatim from NVIDIA/nccl 2.32.3 (see UPSTREAM, LICENSE.txt):
                    device code, and the device API headers (nccl_device.h, nccl_device/)
csrc/gen_kernels.py generates build/gen/k_*.cu (as NCCL's generate.py): one translation unit
                    per collective, reduction operator and data type, each wrapping ncclKernelMain
csrc/k_common.cu    ncclShmem, function table (NCCL's common.cu / generated table)
csrc/comm.cu        host shim: topology, connectors, channel partition, chunk size, launch
csrc/trees.cu       compiles NCCL's graph/trees.cc (double binary tree)
csrc/nccl_api.cu    NCCL API on smccl: communicators, collectives, group calls,
                    point-to-point, device API
csrc/green.cu       green contexts: one set of SMs per rank
csrc/launcher.cu    runs NCCL application code with one thread per rank (torchrun's role)
examples/           NCCL application code, built unchanged: nccl_app.cu (nccl_notes.md
                    section 1), nccl_perf.cu (nccl-tests style benchmark)
modal/              nccl_perf with NCCL on 2 and 4 GPUs vs smccl on 1 GPU, on Modal
smccl/__init__.py   ctypes bindings for torch tensors
smccl/nccl.py       ctypes bindings of the NCCL API, for one process per rank
smccl/tp.py, gpt.py tensor-parallel layers, GPT TP x DP model, bf16 main parameters
smccl/pp.py         pipeline-parallel GPT on point-to-point
tests/              correctness against torch and numpy (test_dtypes.py: data types and
                    operators; test_split.py: split, group calls; test_gpt*.py: GPT step)
scripts/            run_mps.py: any program, one process per rank under MPS; nccl_tests.py:
                    NVIDIA/nccl-tests, unchanged; nccl_ep.sh: NVIDIA's NCCL EP, unchanged
bench/              bandwidth sweep (bench.py), training-step harness (step_bench.py),
                    bf16 reduction error (reduction_error.py), pipeline training and
                    inference (pp_bench.py, pp_infer.cu); results/
nccl_notes.md       NCCL architecture notes, NCCL terminology, mapping to smccl
NCCL_vs_smccl_on_B200.md  measurements: NCCL on up to 8 B200s against smccl on one
paper/figures/      script that draws the paper's figures from modal/results/
```

### Communicator split and group calls

Terms follow NCCL. `split(color, key)` creates communicators as
`ncclCommSplit` with `splitShare` does, for every rank at once: `color[r]` and
`key[r]` are what rank r would pass. Ranks with the same color form one
communicator, ordered by key; `smccl.SPLIT_NOCOLOR` leaves a rank out. Each new
communicator has its own rings, trees and connectors. Its nodes follow the
parent's: ranks from one node give one node, one rank from each node gives one
rank per node (so PAT applies). `node[r]` and `local_rank[r]` give rank r's
node and localRank, as NCCL's `ncclComm::node` and `localRank`; `local_ranks`
and `n_nodes` are NCCL's `localRanks` and `nNodes`.

Unlike `ncclCommSplit`, smccl needs every new communicator to have the same
number of ranks on each of its nodes, with each node's ranks consecutive in key
order, because its topology assumes one localRanks for all nodes. Splits by node
and by localRank always satisfy this.

The target system shape, 8 GPUs per node over NVLink with nodes over the
network, as 2 nodes of 8:

| Split | color | New communicators | Typical framework use |
|---|---|---|---|
| by node | `comm.node` | {0–7}, {8–15} | tensor parallelism, inside a node |
| by localRank | `comm.local_rank` | {0,8}, {1,9}, …, {7,15} | data parallelism, across nodes |

```python
comm = smccl.Comm(8, local_ranks=4)                   # 2 nodes of 4 ranks
by_node = comm.split(color=comm.node)                 # ranks {0-3}, {4-7}
by_local = comm.split(color=comm.local_rank)          # ranks {0,4}, {1,5}, {2,6}, {3,7}
x = torch.randn(8, 1 << 20, device="cuda")            # row r = rank r of comm
y = torch.empty_like(x)
smccl.all_reduce(by_node, x, y)                       # one group call over both communicators
smccl.wait(by_node)

z = torch.empty(8, 2 << 20, device="cuda")            # all_gather output, 2 ranks per communicator
with smccl.group():                                   # group_start() ... group_end()
    for c in by_local:
        c.all_gather(c.rows(x), c.rows(z), algo="pat")  # rows(): the rows of c's ranks
```

In a group call, collectives on different communicators split from the same
root communicator are fused into one cooperative launch when they use the same
kernel, launch shape and stream: `blockIdx.y` runs over the ranks of each
communicator in turn. Collectives that exceed the co-resident CTA limit are
spread over several launches. Two collectives on the same communicator go to
separate launches, in order. Communicators split from one root share the abort
flag: a timeout aborts and invalidates all of them.

Kernel arguments are staged in pinned memory slots, shared by the communicators
of one root, that rotate. A slot is overwritten only after its last launch
completes, so communicators can be used on different streams; a launch whose
arguments already sit in a slot used on the same stream skips the copy.

### NCCL application code

Code written for NCCL runs on smccl unchanged: `csrc/nccl_api.cu` implements
NCCL's API on smccl, and `csrc/launcher.cu` plays the launcher. The application
is compiled with its `main` renamed (`-Dmain=ncclAppMain`) and linked with the
launcher, which runs one thread per rank in one process (NCCL's multi-thread
mode) and gives each thread the environment a launcher gives one process:
`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `LOCAL_WORLD_SIZE` and `NCCL_COMM_ID`. All
ranks use the one GPU (`cudaSetDevice` selects device 0).

```
./build/nccl_app --ranks 16 --local-ranks 8                         # 2 nodes of 8
NCCL_ALGO=Tree,Ring NCCL_PROTO=LL ./build/test_nccl_api --ranks 8 --local-ranks 4
```

- **Supported calls:** communicators (`ncclCommInitRank`, `ncclCommInitRankConfig`,
  `ncclCommSplit` with `NCCL_SPLIT_NOCOLOR`, and the query, abort and destroy
  calls), `ncclGroupStart/End`, `ncclAllReduce`, `ncclAllGather`,
  `ncclReduceScatter`, `ncclBroadcast`, `ncclReduce`, `ncclSend`, `ncclRecv`,
  `ncclAlltoAll`, `ncclGather`, `ncclScatter`, `ncclMemAlloc`, window
  registration, and `ncclDevCommCreate` with LSA barriers.
- **Not supported:** `ncclPutSignal`, `ncclWaitSignal`, user reduction
  operators, and the device API's GIN and all-to-all resources. These return
  `ncclInvalidUsage`, and `ncclGetLastError` gives the reason.
- **Matching ranks:** init and split block until every rank has called them.
  For a collective, each rank leaves its buffers and stream under a short lock
  and makes no CUDA call; the last rank to issue it launches it for all ranks.
  If every rank passed the same stream, the kernel goes on that stream with no
  events. Otherwise it goes on rank 0's stream, which waits for an event each
  other rank recorded on its own stream; each other rank's stream then waits
  for the launch. Calls return once the launch is queued, before the
  collective runs, as in NCCL.
- **Green contexts:** with `SMCCL_GREEN_CTX=1`, each rank gets a CUDA green
  context, its own set of SMs, and launches its own kernel (its channels only)
  on a stream of that context, as NCCL launches one kernel per rank. Ranks
  still meet on the host at an atomic counter before launching, then launch at
  the same time; none waits for another to launch. Without that meeting a
  rank's kernel could spin on a rank whose thread is in a CUDA call that waits
  for the GPU (`cudaMalloc` does on GB10), a deadlock. For the same reason,
  blocking CUDA calls of the application (`cudaMemcpy`, `cudaMalloc`,
  `cudaFree`, ...) wait while the ranks' kernels of one collective are being
  launched; the launcher's versions of these calls do that. A program started
  without the launcher must not make them while other ranks are in a
  collective. `ncclSend` and `ncclRecv` need only the ranks that exchange
  data: those launch together once all of them have called. Collectives on stream 0
  use the launch for all ranks above. Each rank must pass a stream of its own.
  The SMs are split into equal sets in steps of 2 (B200 has room for 74 sets,
  GB10 for 24), and each set must hold the rank's channels. The launcher sets `CUDA_MODULE_LOADING=EAGER` and
  `CUDA_DEVICE_MAX_CONNECTIONS=32` unless they are set: a kernel's first-launch
  module load waits behind running kernels, and a rank's kernel queued behind
  another stream's wait on the same hardware queue might never start.
- **Process per rank:** with `SMCCL_PROCS=1`, the launcher runs each rank as a
  process of its own: it runs itself again per rank, with fork and exec, so
  profilers follow the ranks. This is NCCL's usual one-process-per-rank mode.
  - **MPS:** run it under MPS (`nvidia-cuda-mps-control -d`). Without MPS the
    processes take turns on the GPU, and the launcher warns.
  - **Kernels:** each process holds one rank of each communicator and launches
    only that rank's kernel, as with green contexts. With `SMCCL_GREEN_CTX=1`
    as well, the kernel goes on the rank's green context. Otherwise it goes on
    the caller's stream, and `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` can limit
    each process's share of the SMs.
  - **Shared state:** rank 0 of each communicator allocates the connection
    memory, and the other ranks open it with CUDA IPC (`smcclCommCreateExt`).
    Each process builds its own device structs.
  - **Meeting:** the ranks meet in a POSIX shared memory segment named after
    the unique id: at init, at split, before each collective and at destroy.
  - **Why:** on B200 the proxy all_reduce was 3 µs faster per call this way
    (see "Where the time goes" in NCCL_vs_smccl_on_B200.md).
  - **Launcher settings:** `CUDA_MODULE_LOADING=EAGER` is set unless it is
    already set. `CUDA_DEVICE_MAX_CONNECTIONS` is left alone: at 32 per
    process, 4 MPS clients exhausted the MPS server on GB10.
- **Group calls:** operations are issued at `ncclGroupEnd` before any is
  waited for, so ranks may order operations on different communicators
  differently inside a group call, as NCCL allows. They are launched one per
  communicator, not fused.
- **Algorithm and protocol:** `NCCL_ALGO` (Ring, Tree, PAT) and `NCCL_PROTO`
  (Simple, LL, LL128) are lists of allowed choices, as in NCCL; each collective
  uses the first allowed pair it supports (NCCL's tuner would choose by cost).
  Default: Ring, Simple. `SMCCL_NCHANNELS` sets nChannels (default 1).
- **CPUs:** `SMCCL_RANK_CPUS="0-3;4-7"` gives each rank thread its own CPU set
  (rank r takes the r-th list), as taskset would per process. Rank threads are
  named `smccl rank <r>`.
- **Nodes:** `ncclCommInitRank` takes localRanks from `LOCAL_WORLD_SIZE`; NCCL
  derives it from host hashes.
- **Checked:** `tests/test_nccl_api.cu` (every collective, in-place all-reduce,
  a group call issued in different orders by different ranks, splits by node
  and by localRank), 63 runs: 9 shapes from 1 rank to 24 ranks (including one
  rank per node and one node) × 7 `NCCL_ALGO`/`NCCL_PROTO` settings.

### Running a process per rank under MPS (GB10 and B200)

MPS lets several processes share one GPU at the same time. smccl uses it for
the process-per-rank mode (`SMCCL_PROCS=1`). Only programs built with smccl's
launcher can run this way, for example `build/test_nccl_api`, `build/pp_infer`
and `build/nccl_perf`. Without MPS, the processes take turns on the GPU, and
the launcher prints a warning.

All commands below were checked on GB10 (2026-12-15). They are the same on
B200, where `modal/nccl_perf_modal.py` (`pp`, `ppi`) runs them. On GB10, the
GPU has 48 SMs, so 4 ranks at 25 % get 12 SMs each.

**The easy way.** `scripts/run_mps.py` starts a private MPS daemon, runs the
command with `SMCCL_PROCS=1`, and stops the daemon at the end.
`bench/pp_bench.py --smccl-procs` does the same.

```
make -j20 && make build/pp_infer

# NCCL API test, one process per rank
python scripts/run_mps.py ./build/test_nccl_api --ranks 4 --local-ranks 2

# The same, with each rank's kernel in its own green context
SMCCL_GREEN_CTX=1 python scripts/run_mps.py ./build/test_nccl_api --ranks 4 --local-ranks 2

# Pipeline inference: the output hash must equal the one-rank hash
export PPI_LAYERS=8 PPI_D=256 PPI_HEADS=4 PPI_T=128 PPI_B=8 PPI_MICRO=4
./build/pp_infer --ranks 1
python scripts/run_mps.py ./build/pp_infer --ranks 4

# Give each process 1/n of the SMs (here 25 % for 4 ranks)
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=25 python scripts/run_mps.py ./build/pp_infer --ranks 4

# Pipeline training: each rank gets 100/n % of the SMs by default
python bench/pp_bench.py --pp 4 --micro 8 --schedule 1f1b --chunks 1 --layers 8 \
    --embd 256 --heads 4 --block 128 --batch 8 --channels 2 --smccl-procs

# The same with all the SMs per rank: use this to check the bits
python bench/pp_bench.py --pp 4 --micro 8 --schedule 1f1b --chunks 1 --layers 8 \
    --embd 256 --heads 4 --block 128 --batch 8 --channels 2 --smccl-procs --mps-pct 100
```

**The manual way.** Start your own daemon if you want one daemon for several
runs, or for your own program.

```
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-$USER/p
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps-$USER/l
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d                     # start the daemon

SMCCL_PROCS=1 ./build/test_nccl_api --ranks 4 --local-ranks 2
SMCCL_PROCS=1 ./build/pp_infer --ranks 4

echo quit | nvidia-cuda-mps-control            # stop the daemon
```

**Things to know.**
- Leave `CUDA_DEVICE_MAX_CONNECTIONS` unset. At 32 per process, 4 MPS clients
  used up the MPS server's resources on GB10.
- With a share of the SMs below 100 %, cuBLAS can choose other kernels, so the
  bits can change. Check the bits at 100 %, and measure the time at 1/n.
- A killed run can leave files named `/dev/shm/smccl_*`. You can delete them.

### Benchmark: NCCL vs smccl

`examples/nccl_perf.cu` is NCCL application code that times collectives over a
size sweep, with nccl-tests' definitions of size, algbw and busbw (time: the
slowest rank's mean per call). Built against NCCL it runs one process per GPU;
built as `build/nccl_perf` it runs on smccl.

`make nccl-native` builds the same two programs against real NCCL as
`build/nccl_app_nccl` and `build/nccl_perf_nccl` (NCCL from the active Python
environment's `nvidia-nccl` wheel, or `NCCL_HOME`). Run them one process per
GPU with the launcher's variables, e.g. for rank 0 of 2:
`RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 LOCAL_WORLD_SIZE=2 NCCL_COMM_ID=127.0.0.1:29500 ./build/nccl_perf_nccl`.

`modal/nccl_perf_modal.py` runs it on Modal: NCCL 2.32.3 (the version smccl's
device code comes from) on 2 and 4 GPUs, one process per GPU, and smccl on one
GPU with the same rank counts and a choice of channel counts. It prints a
side-by-side table and saves the output in `modal/results/`.

```
pip install modal                       # then log in: modal setup
modal run modal/nccl_perf_modal.py::main      # B200; SMCCL_MODAL_GPU=H100 for H100
modal run modal/nccl_perf_modal.py::main --gpus 4 --channels 8,32 --protos LL --colls all_reduce
modal run modal/nccl_perf_modal.py::profile   # Nsight Systems: all_reduce, 2 ranks, Ring/LL
modal run modal/nccl_perf_modal.py::profile --max-bytes 8   # only the 8-byte all_reduce
modal run modal/nccl_perf_modal.py::profile --max-bytes 8 --partition both   # also with 4 CPUs per rank, partitioned
modal run modal/nccl_perf_modal.py::profile --max-bytes 8 --same --rounds 3   # NCCL and smccl in one container
modal run modal/nccl_perf_modal.py::green_ctx   # green-context sanity check (tests/green_ctx_probe.cu)
```

What the comparison measures: NCCL's numbers are NVLink between GPUs; smccl's
are SMs of one GPU exchanging data through its own L2 and memory, so bandwidth
and latency differ by design (see "Differences from NCCL"). The NCCL rows
include NCCL's own report of its channel count, to pick comparable smccl
channel counts. Through the NCCL API, each smccl collective also includes the
ranks' host threads meeting once per call. Small all-reduces at 2 ranks take
about 6-11 us per call on GB10 (Ring/LL, 8 channels, 500 iterations), of which
the kernel is about 4 us.

### Supported

- Collectives: all_reduce (ring, tree), all_gather and reduce_scatter (ring,
  PAT), broadcast, reduce (ring).
- PAT runs NCCL's one-rank-per-node path: `local_ranks=1`, Simple only.
- Protocols: Simple, LL, LL128.
- Every NCCL data type (int8 to fp8; fp8 needs a build for sm_90 or later)
  and built-in reduction operator (sum, prod, max, min, avg), as NCCL builds
  them: AllGather and Broadcast move bytes; signed integers share the
  unsigned kernels. Python: `op="sum"` etc. on any collective.
- Point-to-point: send/recv, all-to-all, gather and scatter, on NCCL's
  `sendrecv.h` kernel.
- NCCL API layer: see "NCCL application code" above.
- One-rank communicators: every collective is a copy, as in NCCL.
- `nRanks * nChannels <= 48` on GB10 (cooperative launch rejects larger
  grids); for a fused group call, the sum over its communicators.
- Communicator split and fused group calls (`tests/test_split.py`).

### Results on GB10 (sm_121, 48 SMs)

`tests/test_collectives.py`: 1142 cases, 0 failures. Shapes (nRanks, nChannels,
localRanks): (1,1,1) (2,1,2) (4,1,4) (8,1,8) (8,2,4) (12,4,4) (24,2,6) (48,1,8) (8,1,1)
(13,1,1) (16,2,1); counts 1 to 4M+5 elements.

`bench/bench.py --ranks 8 --channels 1`, all_reduce, busbw GB/s:

| size | ring/LL | ring/LL128 | ring/Simple | tree/LL | tree/LL128 | tree/Simple |
|---|---|---|---|---|---|---|
| 32 KB | 3.29 | 1.60 | 1.71 | 2.75 | 2.13 | 1.36 |
| 512 KB | 8.69 | 9.54 | 10.68 | 5.16 | 9.19 | 3.51 |
| 2 MB | 6.68 | 11.46 | 15.49 | 5.60 | 10.97 | 8.22 |
| 32 MB | 7.06 | 9.51 | 9.89 | 5.50 | 8.71 | 11.94 |

Minimum time per call is 17.4 us (ring/LL), measured over back-to-back calls;
it includes host-side enqueue cost from Python.

`bench/bench.py --ranks 16 --channels 1 --local-ranks 1`, busbw GB/s:

| coll, size | ring/LL | ring/Simple | PAT/Simple |
|---|---|---|---|
| all_gather, 32 KB (time, us) | 26.2 | 36.0 | 26.6 |
| all_gather, 2 MB | 4.34 | 8.15 | 5.03 |
| all_gather, 32 MB | 4.48 | 4.43 | 3.90 |
| reduce_scatter, 2 MB | 4.79 | 12.36 | 5.51 |
| reduce_scatter, 32 MB | 4.72 | 4.55 | 3.83 |

All-reduce on the two communicators of a split by node (nRanks 8,
localRanks 4), ring/LL, time per call (fused: one group call, one launch; separate: one
launch per communicator):

| size per rank | fused (us) | separate (us) |
|---|---|---|
| 32 KB | 25.7 | 28.9 |
| 1 MB | 209 | 414 |
| 4 MB | 997 | 1907 |

### Differences from NCCL

- One ring per channel, order 0..n-1. NCCL searches the topology for rings.
- Tree: chain inside each node, double binary tree across nodes
  (`graph/connect.cc` logic, balanced pattern). Channels in the upper half use
  the second tree.
- Channel count per call follows NCCL's partition (32 KB minimum traffic per
  channel); thread counts follow NCCL's defaults (Simple ring 544, LL 512,
  LL128 640, tree 640). Algorithm and protocol are chosen by the caller; NCCL's
  tuner is not used.
- PAT: only the one-rank-per-node path; NCCL's multi-rank-per-node PAT needs NVLS.
  ReduceScatter with PAT rejects avg: NCCL 2.32's `patReduce` skips the
  pre/post operator, so NCCL itself returns the sum there.
- No proxy, network transport, NVLS, CollNet, or user-buffer registration.
- Nodes affect only topology: every connector is GPU memory, so links between
  nodes are as fast as links inside a node.
- Group calls fuse collectives of different communicators into one kernel
  launch; NCCL launches one kernel per communicator (per GPU). Several
  collectives on one communicator are not batched into one kernel as NCCL does.
- Split: every node of a new communicator must have the same localRanks (see above).
- All ranks share one L2 and one DRAM bus, so bandwidth does not scale with
  rank count as it does across GPUs.
- LL128 assumes 128-byte stores are observed as a unit. The tests pass on GB10,
  but the PTX memory model does not guarantee this for global memory.

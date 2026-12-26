# NCCL vs smccl on B200

This document compares NCCL collectives run two ways on B200s rented on Modal: with NCCL across 2 or 4 GPUs, and with smccl, which runs every rank on one GPU. The same benchmark program (`examples/nccl_perf.cu`) drives both. Every test fixes the algorithm, protocol and channel count on both sides, so NCCL's cost model plays no part. Section 5 does the same with NVIDIA's nccl-tests, unchanged, on 8 GPUs (one NVL8 node) against 8 ranks on one GPU. Section 6 covers point-to-point and pipeline parallelism.

The raw logs are in `modal/results/` and `bench/results/`. The Nsight Systems reports (`modal/results/nsys/`) are not included.

## Contents

1. [Setup](#1-setup)
2. [Small messages: time per call](#2-small-messages-time-per-call)
   1. Profile of the 8-byte all_reduce (Nsight Systems)
   2. 8-byte all_reduce after the CPU and wait fixes
   3. Launch on rank 0's stream, and green contexts
   4. Two ranks on one GPU: cooperative kernel, green contexts and MPS
   5. 8-byte all_reduce: cooperative kernel, green contexts and NCCL
   6. Process per rank (SMCCL_PROCS)
3. [Full sweep with every smccl mode](#3-full-sweep-with-every-smccl-mode-2026-11-17)
4. [Large messages: bandwidth](#4-large-messages-bandwidth)
   1. Bandwidth model: busbw and memory traffic
   2. Bandwidth ceilings
   3. All eight cases on one machine
   4. Why crossing NVLink lowers busbw
5. [nccl-tests: NCCL on 8 GPUs against smccl with 8 ranks on 1 GPU](#5-nccl-tests-nccl-on-8-gpus-against-smccl-with-8-ranks-on-1-gpu-2026-11-27)
6. [Point-to-point and pipeline parallelism](#6-point-to-point-and-pipeline-parallelism-2026-12-09-to-12-14)
   1. Bandwidth
   2. Pipeline-parallel training: bit-identical to real NCCL
   3. Pipeline-parallel inference without a framework
   4. What runs at the same time

## 1. Setup

**Table 1. Setup: NCCL and smccl**

| | NCCL | smccl |
|---|---|---|
| Version | 2.32.3 (nvidia-nccl-cu13 wheel) | NCCL 2.32.3 device code, compiled unmodified |
| GPUs | 2 or 4 × B200, 1 node | 1 × B200 |
| Ranks | 1 process per GPU | 1 thread per rank (default), or 1 process per rank under MPS (`SMCCL_PROCS=1`) |
| Connections | NVLink between GPUs (P2P/CUMEM, writes) | buffers in the one GPU's memory |
| SMs | one CTA per channel, so channels per GPU | one CTA per SM, so channels × ranks; a B200 has 148 |

- **Fixed on both sides:**
  - **Algorithm and protocol:** `NCCL_ALGO` and `NCCL_PROTO`.
  - **Channels:** `NCCL_MIN_CTAS` = `NCCL_MAX_CTAS` for NCCL, `SMCCL_NCHANNELS` for smccl.
  - **NVLink SHARP:** off (`NCCL_NVLS_ENABLE=0`).
- **Time:** the slowest rank's mean over 20 calls, after 5 warmup calls.
- **Size and bandwidth** follow nccl-tests:
  - **Size:** bytes per rank for all_reduce, the whole receive buffer for all_gather, the whole send buffer for reduce_scatter.
  - **busbw:** algbw × 2(n−1)/n for all_reduce and × (n−1)/n otherwise.
  - Section 4.1 derives these.
- **Ratios** read as smccl relative to NCCL:
  - **Speed** is NCCL time ÷ smccl time.
  - **Ratio** is smccl busbw ÷ NCCL busbw.
  - Above 1 means smccl is faster. Below 32 KB, busbw rounds to zero and only time is meaningful.
- **Channels at small sizes:** NCCL's tuner drops channels while the message is smaller than channels × threads × 64 B (Simple) or 8 B (LL, times the rank count; LL128). Both sides drop them below 32 KB of traffic per channel. smccl has only the second rule, so at small sizes it may use more SMs per call than NCCL.
- **First sweep (2026-10-22):** `modal/results/nccl_perf_B200_20261022_094807.txt`, with the per-size table in `_combined.md`. Section 3 repeats it with every smccl mode.

## 2. Small messages: time per call

### 2.1 Profile of the 8-byte all_reduce (Nsight Systems) (2026-11-11)

One test, profiled with Nsight Systems on both sides: all_reduce, 2 ranks, Ring, LL, 8 channels, 8 bytes per rank. Each rank makes 26 `ncclAllReduce` calls, 6 warm-up and 20 timed (calls 7–26). Unless stated, the statistics below cover the 20 timed calls. All times are in µs, and sd is the sample standard deviation.

- NCCL: 2 processes, one per GPU. Process 94 drives GPU 0 and process 95 drives GPU 1; each makes its CUDA calls from its main thread, with the same thread ID as the process.
- smccl: 1 process (336) on one GPU. Thread 349 is rank 0 and thread 350 is rank 1.

Run: 2026-11-11, Modal. Reports: `modal/results/nsys/20261111_195657/{nccl,smccl}/`.

#### ncclAllReduce call duration

Time from entering `ncclAllReduce` to returning, from the NVTX ranges. NCCL's ranges carry no rank, so its rows are per process.

**Table 2. ncclAllReduce call duration, 8-byte all_reduce (µs)**

| | min | max | median | avg | sd |
|---|---|---|---|---|---|
| NCCL, process 94 | 10.71 | 23.77 | 11.58 | 12.89 | 3.72 |
| NCCL, process 95 | 10.89 | 31.10 | 11.66 | 13.15 | 4.77 |
| **NCCL, both** | **10.71** | **31.10** | **11.64** | **13.02** | **4.22** |
| smccl, rank 0 | 7.31 | 58.83 | 15.63 | 22.14 | 15.73 |
| smccl, rank 1 | 6.70 | 90.05 | 15.28 | 22.24 | 19.80 |
| **smccl, both** | **6.70** | **90.05** | **15.39** | **22.19** | **17.65** |

Over all 26 calls the first call dominates: NCCL's takes about 140 ms (avg 5408.82, sd 27234.41), smccl's about 260 µs (avg 35.23, sd 50.18).

The calls do different work. NCCL's call only queues its own rank's kernel and returns. smccl's call also meets the other rank: the first rank to arrive waits until the last one has launched the single kernel that runs both ranks. smccl's fastest calls beat NCCL's, but about half stall for 20–80 µs; during a stall every CUDA call on the thread is several times slower. The likely cause is the Modal container's CPU allowance; this has not been confirmed.

#### Start lag between the ranks

Difference between the two ranks' `ncclAllReduce` start times, call by call.

**Table 3. Start lag between the ranks (µs)**

| | Calls | min | max | median | avg | sd |
|---|---|---|---|---|---|---|
| NCCL | timed 7–26 | 0.53 | 14.74 | 2.75 | 3.28 | 3.37 |
| smccl | timed 7–26 | 0.16 | 24.98 | 3.48 | 5.88 | 6.50 |
| NCCL | all 26 | 0.53 | 1719.93 | 3.01 | 371.66 | 686.40 |
| smccl | all 26 | 0.16 | 24.98 | 5.38 | 6.62 | 6.40 |

In NCCL the same process starts first in 19 of 20 timed calls; in smccl the ranks alternate.

#### Kernels

Kernels launched from inside the timed calls; no other kernels ran during them. In smccl one kernel runs both ranks, and it is listed under the thread that launched it, which is whichever rank arrived last.

**Table 4. Kernels in the timed calls (µs)**

| Run | Thread | Kernel | n | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|---|
| NCCL | 94 (GPU 0) | `ncclDevKernel_AllReduce_f32_RING` | 20 | 4.64 | 9.79 | 4.96 | 5.17 | 1.11 |
| NCCL | 95 (GPU 1) | `ncclDevKernel_AllReduce_f32_RING` | 20 | 6.34 | 15.94 | 9.06 | 9.01 | 2.12 |
| smccl | 349 (rank 0) | `smccl_AllReduce_Ring_LL_f32` | 9 | 4.93 | 5.54 | 5.15 | 5.23 | 0.21 |
| smccl | 350 (rank 1) | `smccl_AllReduce_Ring_LL_f32` | 11 | 4.93 | 5.41 | 5.15 | 5.16 | 0.19 |

NCCL's GPU 1 kernel starts first in 19 of 20 calls (median 3.0 µs earlier, up to 9.7 µs) and spins until GPU 0's kernel starts; both end within about 1.2 µs of each other. Its extra time is the start skew between the processes, not more work. Without that wait the kernels match: 4.96 µs for NCCL's later GPU against 5.15 µs for smccl.

#### CUDA calls inside the timed calls

Per collective, NCCL makes on each process 1 launch, 2 event records, 2 stream waits, 2 capture checks and 1 kernel lookup. smccl makes 1 launch, 4 event records and 2 stream waits on the thread of the last rank to arrive, plus 1 stream wait on each rank's thread.

NCCL:

**Table 5. NCCL: CUDA calls inside the timed calls (µs)**

| Thread | Call | n | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| 94 | `cuLaunchKernelEx` | 20 | 3.52 | 14.92 | 4.04 | 4.75 | 2.51 |
| 94 | `cudaEventRecord` | 40 | 0.35 | 1.04 | 0.43 | 0.45 | 0.11 |
| 94 | `cudaStreamWaitEvent` | 40 | 0.42 | 1.61 | 0.57 | 0.60 | 0.20 |
| 94 | `cudaGetFuncBySymbol` | 20 | 0.19 | 0.31 | 0.20 | 0.21 | 0.03 |
| 94 | `cudaStreamGetCaptureInfo` | 40 | 0.16 | 0.33 | 0.17 | 0.18 | 0.03 |
| 95 | `cuLaunchKernelEx` | 20 | 2.82 | 6.36 | 4.17 | 4.09 | 0.89 |
| 95 | `cudaEventRecord` | 40 | 0.34 | 1.45 | 0.44 | 0.49 | 0.22 |
| 95 | `cudaStreamWaitEvent` | 40 | 0.36 | 0.88 | 0.47 | 0.50 | 0.11 |
| 95 | `cudaGetFuncBySymbol` | 20 | 0.20 | 0.26 | 0.20 | 0.21 | 0.02 |
| 95 | `cudaStreamGetCaptureInfo` | 40 | 0.16 | 0.21 | 0.17 | 0.17 | 0.01 |

smccl, by the NVTX range the call runs in (`launch` and `smcclEnqueue` run only on the last rank to arrive; `wait` runs on every rank):

**Table 6. smccl: CUDA calls inside the timed calls, by NVTX range (µs)**

| Thread | Range | Call | n | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|---|
| 349 | `smcclEnqueue` | `cudaLaunchKernelExC` | 9 | 1.98 | 18.95 | 4.31 | 5.62 | 5.31 |
| 349 | `smcclEnqueue` | `cudaEventRecord` (`slot.done`) | 9 | 0.29 | 0.88 | 0.50 | 0.53 | 0.24 |
| 349 | `launch` | `cudaEventRecord` (`ready[i]`, `done`) | 27 | 0.25 | 4.95 | 0.42 | 0.81 | 0.98 |
| 349 | `launch` | `cudaStreamWaitEvent` (internal stream waits on `ready[i]`) | 18 | 0.33 | 1.22 | 0.41 | 0.54 | 0.26 |
| 349 | `wait` | `cudaStreamWaitEvent` (rank's stream waits on `done`) | 20 | 0.33 | 21.25 | 0.55 | 2.38 | 4.80 |
| 350 | `smcclEnqueue` | `cudaLaunchKernelExC` | 11 | 1.88 | 14.09 | 2.83 | 4.45 | 3.51 |
| 350 | `smcclEnqueue` | `cudaEventRecord` (`slot.done`) | 11 | 0.27 | 1.61 | 0.30 | 0.56 | 0.44 |
| 350 | `launch` | `cudaEventRecord` (`ready[i]`, `done`) | 33 | 0.24 | 3.48 | 0.29 | 0.56 | 0.64 |
| 350 | `launch` | `cudaStreamWaitEvent` (internal stream waits on `ready[i]`) | 22 | 0.28 | 1.31 | 0.47 | 0.54 | 0.27 |
| 350 | `wait` | `cudaStreamWaitEvent` (rank's stream waits on `done`) | 20 | 0.34 | 13.95 | 0.58 | 1.86 | 3.16 |

The medians are the same or lower in smccl (launch 2.8–4.3 µs against 4.0–4.2 µs), so an ordinary call's CUDA work is not what makes smccl slower. The tails are: launches reach 14–19 µs and a 0.5 µs stream wait reaches 14–21 µs, all during the same stalls.

#### All CUDA API calls, whole run

Every CUDA runtime and driver call in the profile, including start-up, warm-up and teardown, per thread and sorted by total time. Inside the timed calls only the calls in the previous section occur.

- NCCL's set-up and teardown are dominated by the CUDA virtual memory calls that share buffers between the GPUs (`cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, handle export and import), about 200 ms per process. Handle export runs on its own thread (120 and 118). smccl needs none of this, because its ranks share one GPU's memory.
- The slowest single calls are one-time costs around the first kernel launch: smccl's first `cudaLaunchKernel` (4.8 ms) and `cuLibraryLoadData` (3.3 ms), and NCCL's first `cuLaunchKernelEx` (3.4 and 4.8 ms).
- smccl's set-up work falls on rank 0's thread (module load, most allocations); rank 1's thread does more of the teardown.
- NCCL calls `cudaThreadExchangeStreamCaptureMode` 546 times per process, around its set-up allocations, so that they are safe during CUDA graph capture.

Totals of the tables below (time in µs; threads of one process can overlap, so a process total is CPU time spent in CUDA calls, not elapsed time):

**Table 7. CUDA API calls per thread, whole run**

| Run | Process | Thread | Calls | Total time |
|---|---|---|---|---|
| NCCL | 94 (GPU 0) | 94 (main) | 2593 | 112158.9 |
| NCCL | 94 | 119 | 192 | 8050.6 |
| NCCL | 94 | 120 | 16 | 51511.3 |
| NCCL | **94, all threads** | | **2801** | **171720.8** |
| NCCL | 95 (GPU 1) | 95 (main) | 2593 | 199531.9 |
| NCCL | 95 | 117 | 192 | 9131.3 |
| NCCL | 95 | 118 | 16 | 46925.3 |
| NCCL | **95, all threads** | | **2801** | **255588.5** |
| **NCCL** | **both processes** | | **5602** | **427309.3** |
| smccl | 336 | 349 (rank 0) | 201 | 14787.7 |
| smccl | 336 | 350 (rank 1) | 244 | 2718.6 |
| **smccl** | **336, all threads** | | **445** | **17506.3** |

##### NCCL, process 94 (GPU 0), main thread 94

**Table 8. CUDA API calls: NCCL, process 94, main thread 94**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemSetAccess` | 94 | 32974.8 | 54.50 | 4221.79 | 115.08 | 350.80 | 649.99 |
| `cuMemImportFromShareableHandle` | 16 | 26171.6 | 66.45 | 7984.63 | 1184.85 | 1635.72 | 2182.07 |
| `cuMemCreate` | 79 | 14216.3 | 12.60 | 5783.53 | 37.62 | 179.95 | 709.93 |
| `cuMemUnmap` | 94 | 9635.6 | 33.63 | 2099.38 | 61.43 | 102.51 | 212.22 |
| `cuMemMap` | 94 | 8488.1 | 3.17 | 1328.88 | 35.69 | 90.30 | 206.24 |
| `cuMemRelease` | 188 | 7459.3 | 0.07 | 2364.89 | 11.86 | 39.68 | 177.11 |
| `cuLaunchKernelEx` | 27 | 3540.0 | 3.52 | 3408.58 | 4.21 | 131.11 | 655.01 |
| `cudaHostAlloc` | 21 | 2378.2 | 2.29 | 837.95 | 5.68 | 113.25 | 262.95 |
| `cudaStreamSynchronize` | 38 | 1862.9 | 2.66 | 1584.21 | 7.66 | 49.02 | 255.79 |
| `cudaFreeHost` | 21 | 1348.0 | 4.36 | 563.49 | 10.68 | 64.19 | 138.70 |
| `cudaMemcpyAsync` | 86 | 602.0 | 1.69 | 23.22 | 4.85 | 7.00 | 5.14 |
| `cuMemAddressReserve` | 94 | 575.6 | 1.06 | 18.70 | 5.21 | 6.12 | 4.79 |
| `cudaMemsetAsync` | 78 | 573.6 | 1.82 | 45.04 | 4.03 | 7.35 | 7.96 |
| `cudaMemPoolCreate` | 3 | 435.6 | 83.46 | 205.35 | 146.82 | 145.21 | 60.96 |
| `cudaStreamCreateWithFlags` | 8 | 311.4 | 2.84 | 190.24 | 10.84 | 38.92 | 64.18 |
| `cudaStreamCreate` | 1 | 186.2 | 186.21 | 186.21 | 186.21 | 186.21 | 0.00 |
| `cudaThreadExchangeStreamCaptureMode` | 546 | 177.8 | 0.14 | 20.21 | 0.17 | 0.33 | 0.95 |
| `cudaMalloc` | 3 | 176.9 | 5.11 | 165.33 | 6.49 | 58.98 | 92.11 |
| `cuMemAddressFree` | 94 | 169.6 | 0.53 | 6.94 | 1.32 | 1.80 | 1.40 |
| `cudaFree` | 4 | 139.5 | 4.64 | 108.17 | 13.37 | 34.88 | 49.08 |
| `cudaMemPoolDestroy` | 3 | 124.5 | 26.79 | 50.87 | 46.88 | 41.51 | 12.91 |
| `cuGetProcAddress` | 479 | 104.2 | 0.07 | 4.67 | 0.12 | 0.22 | 0.30 |
| `cuMemRetainAllocationHandle` | 94 | 99.4 | 0.26 | 7.71 | 0.81 | 1.06 | 1.20 |
| `cudaStreamDestroy` | 9 | 92.0 | 6.22 | 20.30 | 7.80 | 10.23 | 5.13 |
| `cudaStreamWaitEvent` | 88 | 89.2 | 0.42 | 4.46 | 0.68 | 1.01 | 0.80 |
| `cudaMemcpy` | 2 | 69.7 | 13.32 | 56.37 | 34.84 | 34.84 | 30.44 |
| `cudaEventRecord` | 57 | 49.0 | 0.35 | 8.80 | 0.44 | 0.86 | 1.41 |
| `cuMemGetAllocationGranularity` | 96 | 23.9 | 0.06 | 5.27 | 0.15 | 0.25 | 0.55 |
| `cudaStreamGetCaptureInfo` | 54 | 12.6 | 0.16 | 1.65 | 0.17 | 0.23 | 0.27 |
| `cudaGetDriverEntryPointByVersion` | 54 | 12.1 | 0.14 | 0.56 | 0.20 | 0.22 | 0.07 |
| `cudaEventCreateWithFlags` | 13 | 12.0 | 0.24 | 2.07 | 0.29 | 0.92 | 0.86 |
| `cudaEventDestroy` | 15 | 11.9 | 0.22 | 1.61 | 0.58 | 0.80 | 0.47 |
| `cudaMemset` | 2 | 11.2 | 2.57 | 8.64 | 5.61 | 5.61 | 4.29 |
| `cudaGetFuncBySymbol` | 27 | 10.1 | 0.19 | 1.79 | 0.20 | 0.37 | 0.48 |
| `cuInit` | 1 | 4.3 | 4.35 | 4.35 | 4.35 | 4.35 | 0.00 |
| `cudaEventCreate` | 2 | 3.5 | 0.35 | 3.11 | 1.73 | 1.73 | 1.95 |
| `cudaMemPoolSetAttribute` | 3 | 3.1 | 0.81 | 1.28 | 1.00 | 1.03 | 0.24 |
| `cudaGetDeviceProperties` | 3 | 1.7 | 0.43 | 0.66 | 0.60 | 0.56 | 0.12 |
| `cuModuleGetLoadingMode` | 2 | 1.5 | 0.18 | 1.35 | 0.77 | 0.77 | 0.83 |
| **Total** | **2593** | **112158.9** | | | | | |

##### NCCL, process 94, helper thread 119

**Table 9. CUDA API calls: NCCL, process 94, helper thread 119**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemSetAccess` | 16 | 3168.2 | 87.40 | 874.68 | 127.46 | 198.01 | 201.47 |
| `cuMemUnmap` | 16 | 1624.7 | 65.41 | 192.48 | 95.75 | 101.55 | 27.83 |
| `cuMemCreate` | 16 | 1200.9 | 35.60 | 297.15 | 63.35 | 75.05 | 60.58 |
| `cuMemRelease` | 32 | 954.5 | 0.07 | 88.99 | 15.96 | 29.83 | 31.20 |
| `cuMemMap` | 16 | 804.3 | 33.16 | 82.65 | 45.10 | 50.27 | 13.17 |
| `cuMemAddressReserve` | 16 | 247.7 | 5.28 | 64.02 | 12.50 | 15.48 | 13.39 |
| `cuMemAddressFree` | 16 | 19.0 | 0.47 | 4.63 | 0.89 | 1.19 | 0.99 |
| `cuMemRetainAllocationHandle` | 16 | 16.7 | 0.47 | 4.79 | 0.80 | 1.05 | 1.03 |
| `cudaThreadExchangeStreamCaptureMode` | 32 | 10.2 | 0.15 | 4.25 | 0.17 | 0.32 | 0.72 |
| `cuMemGetAllocationGranularity` | 16 | 4.4 | 0.22 | 0.35 | 0.27 | 0.28 | 0.04 |
| **Total** | **192** | **8050.6** | | | | | |

##### NCCL, process 94, helper thread 120

**Table 10. CUDA API calls: NCCL, process 94, helper thread 120**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemExportToShareableHandle` | 16 | 51511.3 | 526.22 | 11231.68 | 2560.94 | 3219.46 | 2668.55 |
| **Total** | **16** | **51511.3** | | | | | |

##### NCCL, process 95 (GPU 1), main thread 95

**Table 11. CUDA API calls: NCCL, process 95, main thread 95**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemUnmap` | 94 | 70773.9 | 37.20 | 34944.70 | 93.35 | 752.91 | 3685.16 |
| `cuMemRelease` | 188 | 43217.7 | 0.07 | 26426.06 | 12.24 | 229.88 | 1938.14 |
| `cuMemSetAccess` | 94 | 31046.1 | 59.96 | 4488.44 | 135.44 | 330.28 | 577.76 |
| `cuMemCreate` | 79 | 20104.6 | 13.29 | 5902.01 | 38.77 | 254.49 | 893.84 |
| `cuMemImportFromShareableHandle` | 16 | 15726.9 | 81.79 | 3090.80 | 805.91 | 982.93 | 975.71 |
| `cuMemMap` | 94 | 6069.0 | 2.31 | 1196.83 | 30.00 | 64.56 | 148.94 |
| `cuLaunchKernelEx` | 27 | 4955.9 | 2.82 | 4832.34 | 4.32 | 183.55 | 929.07 |
| `cudaHostAlloc` | 21 | 1993.3 | 2.08 | 726.85 | 4.22 | 94.92 | 222.30 |
| `cudaFreeHost` | 21 | 903.6 | 3.91 | 335.20 | 7.67 | 43.03 | 89.06 |
| `cuMemAddressReserve` | 94 | 770.8 | 0.86 | 41.63 | 6.13 | 8.20 | 7.66 |
| `cudaMemcpyAsync` | 86 | 671.3 | 1.64 | 33.32 | 6.27 | 7.81 | 6.60 |
| `cudaMemsetAsync` | 78 | 630.2 | 2.01 | 32.74 | 7.76 | 8.08 | 5.63 |
| `cudaMemPoolCreate` | 3 | 432.7 | 99.81 | 212.89 | 120.00 | 144.23 | 60.31 |
| `cudaStreamCreateWithFlags` | 8 | 386.6 | 4.45 | 282.81 | 16.73 | 48.32 | 95.30 |
| `cudaStreamSynchronize` | 38 | 302.5 | 2.31 | 21.33 | 8.00 | 7.96 | 3.67 |
| `cuMemAddressFree` | 94 | 189.6 | 0.54 | 7.07 | 1.26 | 2.02 | 1.78 |
| `cudaThreadExchangeStreamCaptureMode` | 546 | 188.3 | 0.14 | 21.69 | 0.18 | 0.34 | 0.98 |
| `cudaMalloc` | 3 | 157.7 | 3.84 | 149.66 | 4.21 | 52.57 | 84.08 |
| `cudaStreamCreate` | 1 | 146.3 | 146.29 | 146.29 | 146.29 | 146.29 | 0.00 |
| `cudaFree` | 4 | 139.5 | 4.95 | 112.86 | 10.83 | 34.87 | 52.11 |
| `cudaMemPoolDestroy` | 3 | 135.0 | 41.40 | 46.82 | 46.80 | 45.01 | 3.13 |
| `cuMemRetainAllocationHandle` | 94 | 108.3 | 0.31 | 20.50 | 0.77 | 1.15 | 2.18 |
| `cuGetProcAddress` | 479 | 92.8 | 0.07 | 3.15 | 0.11 | 0.19 | 0.22 |
| `cudaStreamDestroy` | 9 | 84.8 | 5.30 | 15.20 | 7.11 | 9.42 | 4.27 |
| `cudaStreamWaitEvent` | 88 | 80.3 | 0.36 | 3.66 | 0.58 | 0.91 | 0.68 |
| `cudaMemcpy` | 2 | 61.7 | 14.04 | 47.66 | 30.85 | 30.85 | 23.77 |
| `cudaEventRecord` | 57 | 56.0 | 0.34 | 14.20 | 0.46 | 0.98 | 2.07 |
| `cuMemGetAllocationGranularity` | 96 | 25.9 | 0.06 | 4.22 | 0.21 | 0.27 | 0.43 |
| `cudaGetFuncBySymbol` | 27 | 12.7 | 0.20 | 4.28 | 0.20 | 0.47 | 0.86 |
| `cudaEventCreateWithFlags` | 13 | 12.0 | 0.23 | 2.56 | 0.34 | 0.93 | 0.96 |
| `cudaGetDriverEntryPointByVersion` | 54 | 11.9 | 0.14 | 0.57 | 0.20 | 0.22 | 0.08 |
| `cudaStreamGetCaptureInfo` | 54 | 11.7 | 0.16 | 1.22 | 0.17 | 0.22 | 0.20 |
| `cudaEventDestroy` | 15 | 9.2 | 0.21 | 1.29 | 0.43 | 0.61 | 0.36 |
| `cudaMemset` | 2 | 8.6 | 1.84 | 6.80 | 4.32 | 4.32 | 3.50 |
| `cudaMemPoolSetAttribute` | 3 | 4.7 | 0.96 | 1.98 | 1.75 | 1.56 | 0.53 |
| `cuInit` | 1 | 3.8 | 3.75 | 3.75 | 3.75 | 3.75 | 0.00 |
| `cudaEventCreate` | 2 | 3.2 | 0.64 | 2.53 | 1.58 | 1.58 | 1.34 |
| `cudaGetDeviceProperties` | 3 | 1.7 | 0.44 | 0.64 | 0.57 | 0.55 | 0.10 |
| `cuModuleGetLoadingMode` | 2 | 1.1 | 0.15 | 0.92 | 0.54 | 0.54 | 0.55 |
| **Total** | **2593** | **199531.9** | | | | | |

##### NCCL, process 95, helper thread 117

**Table 12. CUDA API calls: NCCL, process 95, helper thread 117**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemSetAccess` | 16 | 3357.9 | 70.25 | 814.56 | 133.58 | 209.87 | 201.94 |
| `cuMemCreate` | 16 | 2054.5 | 30.70 | 635.15 | 58.31 | 128.40 | 178.32 |
| `cuMemUnmap` | 16 | 1639.0 | 64.37 | 174.91 | 98.90 | 102.43 | 22.60 |
| `cuMemRelease` | 32 | 1013.7 | 0.07 | 93.17 | 13.31 | 31.68 | 33.69 |
| `cuMemMap` | 16 | 785.8 | 28.22 | 89.01 | 47.15 | 49.12 | 14.65 |
| `cuMemAddressReserve` | 16 | 222.7 | 4.18 | 50.65 | 11.57 | 13.92 | 10.42 |
| `cuMemAddressFree` | 16 | 23.3 | 0.58 | 7.57 | 1.00 | 1.46 | 1.66 |
| `cuMemRetainAllocationHandle` | 16 | 19.4 | 0.60 | 7.15 | 0.85 | 1.21 | 1.59 |
| `cudaThreadExchangeStreamCaptureMode` | 32 | 10.6 | 0.15 | 4.57 | 0.17 | 0.33 | 0.78 |
| `cuMemGetAllocationGranularity` | 16 | 4.4 | 0.15 | 0.46 | 0.27 | 0.27 | 0.07 |
| **Total** | **192** | **9131.3** | | | | | |

##### NCCL, process 95, helper thread 118

**Table 13. CUDA API calls: NCCL, process 95, helper thread 118**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cuMemExportToShareableHandle` | 16 | 46925.3 | 845.77 | 6297.85 | 2199.43 | 2932.83 | 2122.04 |
| **Total** | **16** | **46925.3** | | | | | |

##### smccl, process 336, thread 349 (rank 0)

**Table 14. CUDA API calls: smccl, process 336, thread 349 (rank 0)**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cudaLaunchKernel` | 1 | 4784.7 | 4784.65 | 4784.65 | 4784.65 | 4784.65 | 0.00 |
| `cudaMalloc` | 12 | 3371.8 | 1.48 | 2775.19 | 6.23 | 280.98 | 788.72 |
| `cuLibraryLoadData` | 1 | 3263.9 | 3263.86 | 3263.86 | 3263.86 | 3263.86 | 0.00 |
| `cudaHostAlloc` | 3 | 1722.7 | 3.46 | 1707.12 | 12.08 | 574.22 | 981.13 |
| `cudaFree` | 8 | 870.1 | 0.17 | 223.27 | 111.62 | 108.76 | 104.88 |
| `cudaMemcpy` | 6 | 145.4 | 9.16 | 48.58 | 20.83 | 24.24 | 16.33 |
| `cudaStreamCreateWithFlags` | 3 | 117.6 | 2.75 | 111.68 | 3.13 | 39.19 | 62.78 |
| `cudaLaunchKernelExC` | 12 | 91.8 | 1.98 | 18.95 | 5.03 | 7.65 | 6.54 |
| `cudaStreamCreate` | 1 | 88.2 | 88.20 | 88.20 | 88.20 | 88.20 | 0.00 |
| `cudaStreamWaitEvent` | 51 | 86.5 | 0.33 | 21.25 | 0.54 | 1.70 | 3.30 |
| `cudaEventRecord` | 50 | 58.4 | 0.24 | 6.97 | 0.58 | 1.17 | 1.63 |
| `cudaEventCreateWithFlags` | 26 | 50.6 | 0.14 | 34.21 | 0.17 | 1.95 | 6.85 |
| `cudaMemset` | 5 | 49.2 | 1.49 | 33.83 | 4.26 | 9.84 | 13.60 |
| `cudaStreamDestroy` | 2 | 27.1 | 8.40 | 18.71 | 13.55 | 13.55 | 7.29 |
| `cudaStreamSynchronize` | 4 | 23.6 | 3.05 | 8.47 | 6.04 | 5.90 | 2.28 |
| `cuLibraryGetKernel` | 1 | 12.6 | 12.64 | 12.64 | 12.64 | 12.64 | 0.00 |
| `cudaMemcpyAsync` | 2 | 12.4 | 4.08 | 8.37 | 6.22 | 6.22 | 3.03 |
| `cudaEventDestroy` | 5 | 5.4 | 0.12 | 2.31 | 0.61 | 1.08 | 1.08 |
| `cudaFreeHost` | 2 | 2.4 | 0.19 | 2.26 | 1.22 | 1.22 | 1.46 |
| `cudaEventCreate` | 2 | 1.7 | 0.20 | 1.53 | 0.86 | 0.86 | 0.94 |
| `cudaGetDeviceProperties` | 3 | 1.3 | 0.28 | 0.72 | 0.29 | 0.43 | 0.25 |
| `cuKernelGetName` | 1 | 0.3 | 0.33 | 0.33 | 0.33 | 0.33 | 0.00 |
| **Total** | **201** | **14787.7** | | | | | |

##### smccl, process 336, thread 350 (rank 1)

**Table 15. CUDA API calls: smccl, process 336, thread 350 (rank 1)**

| Call | n | total | min | max | median | avg | sd |
|---|---|---|---|---|---|---|---|
| `cudaFree` | 26 | 1030.8 | 0.09 | 338.01 | 0.28 | 39.65 | 80.37 |
| `cudaFreeHost` | 18 | 461.6 | 0.09 | 429.36 | 0.10 | 25.64 | 100.87 |
| `cudaMalloc` | 6 | 341.4 | 2.56 | 184.99 | 19.29 | 56.89 | 75.31 |
| `cudaEventDestroy` | 29 | 322.4 | 0.11 | 283.35 | 0.37 | 11.12 | 52.61 |
| `cudaMemcpy` | 3 | 122.5 | 19.88 | 73.82 | 28.79 | 40.83 | 28.91 |
| `cudaLaunchKernelExC` | 15 | 96.7 | 1.88 | 33.05 | 3.52 | 6.44 | 7.96 |
| `cudaStreamWaitEvent` | 57 | 88.6 | 0.28 | 13.95 | 0.55 | 1.56 | 2.82 |
| `cudaEventRecord` | 62 | 56.1 | 0.24 | 7.73 | 0.33 | 0.90 | 1.40 |
| `cudaMemset` | 3 | 47.0 | 2.13 | 39.07 | 5.83 | 15.68 | 20.34 |
| `cudaStreamDestroy` | 4 | 37.3 | 5.16 | 17.62 | 7.24 | 9.31 | 5.63 |
| `cudaEventSynchronize` | 3 | 36.0 | 2.34 | 29.61 | 4.10 | 12.02 | 15.26 |
| `cudaStreamSynchronize` | 6 | 32.8 | 2.55 | 13.12 | 3.31 | 5.47 | 4.25 |
| `cudaHostAlloc` | 1 | 13.8 | 13.76 | 13.76 | 13.76 | 13.76 | 0.00 |
| `cudaStreamCreateWithFlags` | 1 | 11.4 | 11.38 | 11.38 | 11.38 | 11.38 | 0.00 |
| `cudaMemcpyAsync` | 1 | 6.4 | 6.40 | 6.40 | 6.40 | 6.40 | 0.00 |
| `cudaStreamCreate` | 1 | 5.8 | 5.75 | 5.75 | 5.75 | 5.75 | 0.00 |
| `cudaEventCreateWithFlags` | 4 | 4.1 | 0.24 | 3.21 | 0.32 | 1.02 | 1.46 |
| `cudaEventCreate` | 2 | 1.7 | 0.44 | 1.30 | 0.87 | 0.87 | 0.61 |
| `cuModuleGetLoadingMode` | 1 | 1.4 | 1.38 | 1.38 | 1.38 | 1.38 | 0.00 |
| `cudaGetDeviceProperties` | 1 | 0.8 | 0.78 | 0.78 | 0.78 | 0.78 | 0.00 |
| **Total** | **244** | **2718.6** | | | | | |

### 2.2 8-byte all_reduce after the CPU and wait fixes (2026-11-15)

The same test as the profile in 2.1 (all_reduce, 2 ranks, Ring, LL, 8 channels, 8 bytes per rank, 20 timed calls), rerun on Modal under Nsight Systems after three changes:

- **CPU reservation.** Each container now reserves 4 CPUs per rank (`cpu=` in `modal/nccl_perf_modal.py`). Modal runs containers under gVisor, which shows 24 CPUs and hides the cgroup and GPU NUMA files.
- **CPU partitioning (tested, dropped).** Each rank pinned to its own 4 CPUs: `taskset` plus `NCCL_IGNORE_CPU_AFFINITY=1` for NCCL, `SMCCL_RANK_CPUS="0-3;4-7"` for smccl.
- **Wait fix in smccl.** A rank waiting for the launch used to `yield` and then block on the communicator's lock, which the launching rank still held; under gVisor those futex system calls cost about 6 µs per call. It now spins with a CPU pause and `try_lock` for up to 100 µs before blocking (`spinUntil` and `lockSpin` in `csrc/nccl_api.cu`).

Benchmark time is the slowest rank's mean over 20 calls, as in the sweeps (section 1). The call statistics cover both ranks' 40 `ncclAllReduce` calls.

#### Separate containers

**Table 16. 8-byte all_reduce after the fixes, separate containers (µs)**

| Run | Config | Benchmark | Call median | Call avg | Call sd | Call max | Start lag median |
|---|---|---|---|---|---|---|---|
| A | NCCL, CPUs reserved | 15.25 | 12.94 | 14.05 | 3.90 | 30.05 | 9.82 |
| D | NCCL, CPUs reserved and partitioned | 15.26 | 13.18 | 14.30 | 4.39 | 36.24 | 8.34 |
| B | smccl, CPUs reserved | 22.20 | 19.98 | 19.79 | 12.52 | 82.02 | 4.62 |
| C | smccl, CPUs reserved and partitioned | 27.99 | 26.70 | 27.31 | 8.58 | 52.64 | 4.54 |
| B + wait fix | smccl, CPUs reserved | 21.76 | 14.92 | 20.14 | 13.73 | 88.91 | 0.85 |

Reports: `modal/results/nsys/20261115_133648/` (A, D), `20261115_130418/` (B, C), `20261115_134511/` (wait fix).

Partitioning did nothing for NCCL and made smccl slower, so it is off by default (`--partition off`).

#### NCCL and smccl in the same container

Modal places containers on different cloud providers, so separate runs may not use the same CPUs. Here one container with 2 B200s ran both, alternating the order each round: NCCL on GPUs 0 and 1, smccl on GPU 0. The GPU UUIDs and serial numbers are the same in all six reports. Reports: `modal/results/nsys/20261115_151557/`.

**Table 17. 8-byte all_reduce after the fixes, one container (µs)**

| Round | Run | Benchmark | Call median | Call avg | Call sd | Call max | Start lag median |
|---|---|---|---|---|---|---|---|
| 1 | NCCL | 15.17 | 13.77 | 14.40 | 2.33 | 23.22 | 1.92 |
| 1 | smccl | 21.24 | 15.45 | 19.16 | 12.96 | 92.77 | 0.81 |
| 2 | smccl | **15.25** | 14.08 | 14.84 | 2.61 | 25.46 | 0.78 |
| 2 | NCCL | 16.79 | 13.15 | 14.86 | 5.47 | 39.75 | 23.16 |
| 3 | NCCL | 15.16 | 13.39 | 14.07 | 2.08 | 22.44 | 8.40 |
| 3 | smccl | 19.75 | 14.73 | 18.95 | 13.47 | 77.27 | 0.82 |

#### Phases of an smccl call

Per call: the last rank to arrive launches for both. Medians over 20 calls, max in brackets, µs.

**Table 18. Phases of an smccl call (µs)**

| Run | Arrival gap | Last rank: entry to launch | `launch` | Wake-up of first rank | Last rank: launch to return |
|---|---|---|---|---|---|
| B (before wait fix) | 4.62 (12.48) | 1.33 | 8.93 (31.33) | 5.82 (63.99) | 1.35 |
| C (partitioned) | 4.54 (10.62) | 2.37 | 16.91 (37.15) | 4.59 (11.96) | 1.90 |
| B + wait fix | 0.85 (42.82) | 2.20 | 9.97 (35.27) | 1.66 (1.91) | 2.78 |
| Same container, round 1 | 0.81 (68.59) | 2.13 | 10.47 (30.62) | 1.61 (3.39) | 2.68 |
| Same container, round 2 | 0.78 (1.95) | 2.04 | 9.41 (18.09) | 1.52 (2.12) | 2.53 |
| Same container, round 3 | 0.82 (10.55) | 2.08 | 9.80 (65.02) | 1.61 (4.89) | 2.75 |

#### Findings

- The wait fix cut the wake-up from 5.8 to 1.6 µs and the arrival gap of the next call from 4.6 to 0.8 µs. The median call fell from 20.0 to 14.9 µs.
- On the same hardware a typical smccl call is about 1 µs slower than NCCL's (median 14.1–15.5 against 13.2–13.8 µs). In round 2, with no slow calls, smccl matched NCCL: 15.25 against 15.16–16.79 µs.
- The rest of the gap is one or two slow calls per run: a late arrival (68.6 µs) or a slow `launch` (65 µs). Both sides see such stalls, but they affect the two differently. An NCCL process that stalls does not hold up its peer's host thread; the GPU absorbs the stall as a longer kernel (NCCL's kernels range from 6 to 21 µs). smccl's ranks meet on the host every call, so a stall in either thread delays both ranks.
- Next: let each rank launch its own kernel so ranks meet only on the GPU, for example with CUDA green contexts (one set of SMs per rank).

#### Green contexts: sanity check

`tests/green_ctx_probe.cu` checks whether CUDA green contexts can give each rank its own set of SMs, with each rank launching its own kernel. It ran on a B200 on Modal, under gVisor, and on a local GB10. Output: `modal/results/green_ctx_B200_20261115_192221.txt` and `green_ctx_GB10_20261115_192229.txt`.

**Table 19. Green contexts: sanity check**

| Check | B200 (148 SMs, driver 610.57) | GB10 (48 SMs, driver 580.95) |
|---|---|---|
| Granularity of SM sets | 8 SMs | 8 SMs |
| 2 green contexts, one per rank | 72 + 72 SMs (4 left over) | 24 + 24 SMs |
| Kernels stay on their own set of SMs, sets disjoint | yes | yes |
| `cudaMalloc` memory from the primary context usable | yes | yes |
| Event recorded on rank 0's stream, waited on by rank 1's | yes | yes |
| Rank 0's kernel fills its SMs and spins on rank 1; rank 1, launched later, still runs | yes, 20 ms (the 20 ms host delay) | yes, 21 ms |
| Same on two ordinary streams (control) | rank 1 never runs; rank 0 times out | rank 1 never runs; rank 0 times out |
| Ping-pong, 1 kernel per rank per iteration, each rank launching from its own thread | 4.38 µs per iteration | 4.62 µs per iteration |

Lazy module loading, the CUDA default, can deadlock this scheme: the first launch of a kernel loads its module, and the load waits behind a peer kernel that is spinning. The probe launches every kernel once before the checks; smccl would need the same, or `CUDA_MODULE_LOADING=EAGER`.

The ping-pong measures throughput: no host synchronization between iterations. It is not directly comparable with the per-call times above.

### 2.3 Launch on rank 0's stream, and green contexts (2026-11-15)

Two changes to how smccl launches a collective, compared with NCCL in one Modal container with 2 B200s (same CPUs and GPUs for all), 3 rounds, rotating which goes first:

- **smccl (default):** the kernel for all ranks now goes on rank 0's stream instead of an internal stream. Each other rank records its own ready event on its own stream when it issues the collective; rank 0 no longer waits for a done event. Per call this drops one event record and two stream waits from the launching rank and one wait from rank 0.
- **smccl, green contexts (`SMCCL_GREEN_CTX=1`):** each rank has its own green context (72 SMs each) and launches its own kernel, its channels only, from its own thread, after the ranks meet at an atomic counter. As in NCCL, each rank's launch is ordered after its stream with an event and its stream waits for the launch with another.

all_reduce, 2 ranks, Ring, LL, 8 channels. Reports: `modal/results/nsys/20261115_200250/`; the runs without a profiler are in its `sweep/sweep.txt`.

#### Time per call without a profiler (µs)

Median of the 3 rounds; each round is the slowest rank's mean over 20 calls. Speed is NCCL time divided by smccl time (above 1: smccl faster).

**Table 20. Time per call without a profiler, by size (µs)**

| Size | NCCL | smccl | Speed | smccl, green | Speed |
|---|---|---|---|---|---|
| 8 B | 8.83 | 8.42 | 1.05 | 13.81 | 0.64 |
| 32 B | 8.61 | 11.40 | 0.76 | 14.44 | 0.60 |
| 128 B | 8.71 | 7.06 | 1.23 | 11.43 | 0.76 |
| 512 B | 9.00 | 7.81 | 1.15 | 11.49 | 0.78 |
| 2 KB | 9.43 | 8.55 | 1.10 | 12.28 | 0.77 |
| 8 KB | 10.08 | 8.39 | 1.20 | 20.79 | 0.48 |
| 32 KB | 10.78 | 8.47 | 1.27 | 16.91 | 0.64 |
| 128 KB | 11.50 | 11.13 | 1.03 | 23.77 | 0.48 |
| 512 KB | 17.55 | 17.80 | 0.99 | 18.36 | 0.96 |
| 2 MB | 47.37 | 48.09 | 0.99 | 48.43 | 0.98 |
| 8 MB | 170.09 | 172.74 | 0.98 | 174.04 | 0.98 |
| 32 MB | 827.73 | 992.84 | 0.83 | 1000.14 | 0.83 |
| 128 MB | 3747.18 | 3957.09 | 0.95 | 3979.91 | 0.94 |

The rounds agree to within a few percent except for single slow runs: smccl 32 B (11.6, 8.2, 11.4) and 8 B (8.4, 13.4, 8.0), and green round 2 at most small sizes. In the 2026-10-22 run (separate containers, internal launch stream, futex wake-up) smccl took 13.6–22.0 µs from 8 B to 8 KB against NCCL's 9.3–11.4 µs.

#### 8-byte all_reduce under Nsight Systems

`ncclAllReduce` duration, both ranks, 20 timed calls each (µs):

**Table 21. ncclAllReduce duration by round, NCCL, smccl and smccl green (µs)**

| Round | Run | Median | Avg | sd | Max | Start lag median |
|---|---|---|---|---|---|---|
| 1 | NCCL | 13.40 | 16.02 | 8.26 | 60.73 | 8.81 |
| 1 | smccl | 11.68 | 12.86 | 2.91 | 21.45 | 1.70 |
| 1 | smccl, green | 18.30 | 21.14 | 6.47 | 38.26 | 1.65 |
| 2 | NCCL | 13.37 | 14.62 | 3.69 | 29.65 | 11.80 |
| 2 | smccl | 12.26 | 13.95 | 4.19 | 31.42 | 1.65 |
| 2 | smccl, green | 18.49 | 20.07 | 6.15 | 47.71 | 1.59 |
| 3 | NCCL | 13.03 | 14.38 | 4.03 | 34.24 | 8.78 |
| 3 | smccl | 12.50 | 15.39 | 6.81 | 34.43 | 1.90 |
| 3 | smccl, green | 36.10 | 51.65 | 44.06 | 237.99 | 5.17 |

Phases, medians over 20 calls (µs). smccl: the last rank to arrive launches for both.

**Table 22. Phases of an smccl call, before and after launching on rank 0's stream (µs)**

| | Arrival gap | Last rank: entry to launch | `launch` | Wake-up of first rank | Last rank: launch to return |
|---|---|---|---|---|---|
| smccl, before (same-container run, rounds 1–3) | 0.78–0.82 | 2.04–2.13 | 9.41–10.47 | 1.52–1.61 | 2.53–2.75 |
| smccl, rank 0's stream (rounds 1–3) | 1.65–1.90 | 2.55–2.68 | 6.99–7.46 | 0.21–0.25 | 2.05–2.28 |

The wake-up fell from 1.5 to 0.2 µs: in these runs rank 0 arrived first in 58 of 60 calls, and rank 0 no longer waits for a done event, so once the launch is queued it has nothing left to do.

smccl with green contexts: each rank's own steps (µs, medians, rounds 1 and 2; round 3 was about twice as slow throughout):

**Table 23. smccl with green contexts: each rank's steps (µs)**

| | `arrive` (wait for the other rank) | `launch` (events, enqueue, events) | of which `smcclEnqueue` | Call |
|---|---|---|---|---|
| Rank 0 | 0.60–1.80 | 14.06–14.56 | 7.72–7.74 | 17.38–18.25 |
| Rank 1 | 0.71–1.74 | 14.31–14.85 | 7.50–7.64 | 18.30–18.93 |

CUDA calls inside the timed calls (round 1, both ranks):

**Table 24. CUDA calls per collective, smccl and smccl green**

| | Calls per collective | `cudaLaunchKernelExC` median | `cudaEventRecord` median | `cudaStreamWaitEvent` median | Total per collective |
|---|---|---|---|---|---|
| smccl | 1 launch, 3 records, 2 waits | 3.53 | 0.48 | 0.62 | 6.6 |
| smccl, green | 2 launches, 6 records, 4 waits | 4.98 | 0.86 | 0.89 | 22.6 |

#### Findings

- **Launching on rank 0's stream made smccl as fast as NCCL for small messages on the same hardware.** Without a profiler smccl is faster than NCCL from 128 B to 32 KB (1.10–1.27) and within noise at 8 B and 128 KB. Under the profiler its median call is 11.7–12.5 µs against NCCL's 13.0–13.4 µs. The launching rank's `launch` fell from 9.4–10.5 to 7.0–7.5 µs and the other rank's wake-up from 1.5 to 0.2 µs.
- **Large messages are unchanged:** within 2% of NCCL from 512 KB to 8 MB; at 32 MB smccl is 17% slower (as before: one GPU's memory against two GPUs and NVLink).
- **Green contexts are slower here, not faster.** Each rank's own launch takes about 14.5 µs, twice the 7 µs one rank needs to launch for both. Two threads launching into one process's CUDA driver at the same moment slow each other down (`cudaLaunchKernelExC` 5.0 µs against 3.5 µs, event calls 0.9 against 0.5 µs), and per-rank launch needs twice the event calls per rank, as NCCL does. NCCL pays the same per-rank cost but in separate processes, which do not contend for one driver.
- **Ranks cannot meet only on the GPU in one process.** Without the host meeting (each rank launching whenever it is ready, as NCCL does), the benchmark and the API test deadlock on GB10: a kernel spins on a peer whose thread is in `cudaMalloc` or another call that waits for the GPU. Green mode therefore keeps a lightweight host meeting (an atomic counter, 0.6–1.8 µs).
- Green contexts remain useful for what they guarantee rather than for speed: each rank's kernels stay on its own SMs, which matters once each rank also runs compute kernels (GPT TP x DP), and no launch for all ranks is needed. The default stays without them.

### 2.4 Two ranks on one GPU: cooperative kernel, green contexts and MPS (2026-11-16)

`tests/rank_modes_probe.cu` runs two ranks on one GPU in each setup below. `tests/rank_modes_test.sh` runs every setup in 3 rounds, rotating their order each round, and starts its own MPS daemon for the MPS rows (`modal run modal/nccl_perf_modal.py::rank_modes` on Modal).

- **Cooperative kernel:** one process. Rank 0's thread launches one cooperative kernel for both ranks on rank 0's stream, after rank 1's ready event, as smccl's default launch does.
- **Other rows:** each rank launches its own kernel from its own thread or process, as smccl's green mode and NCCL do:
  1. record an event on the rank's stream;
  2. the kernel stream waits for it;
  3. launch the kernel;
  4. record an event on the kernel stream;
  5. the rank's stream waits for it.
- **Green contexts:** in the 2-process rows, each process makes the same split of the SMs and takes set r.

Output: `modal/results/rank_modes_B200_20261116_101751.txt` and `modal/results/rank_modes_GB10_20261116_101443.txt`.

#### SMs per rank

"SMs per rank" counts the SMs a wide kernel on the rank's kernel stream ran on. "Shared" comes from a fill test:
1. Rank 0 holds every SM it can use with one spinning CTA each. Each CTA uses over half an SM's shared memory, so only one fits on an SM.
2. Rank 1 then launches a kernel of the same size.

If rank 1 runs, the ranks' SMs are separate (0 shared). If rank 1 waits until rank 0 gives up after 1 s, they are the same SMs.

**Table 25. SMs per rank: are the ranks' SMs separate?**

| Setup | B200: SMs per rank, shared | GB10: SMs per rank, shared |
|---|---|---|
| 1 process, cooperative kernel | 148, all (each call: 8 each, 0 shared) | 48, all (each call: 8 each, 0 shared) |
| 1 process, green contexts, no MPS | 72, 0 | 24, 0 |
| 2 processes, green contexts, MPS | 72, 0 | 24, 0 |
| 2 processes, MPS limit 50% | 74, 0 | 24, 0 |
| 1 process, green contexts, as an MPS client | 72, 0 | 24, 0 |

- **Cooperative kernel:** the ranks have no SMs of their own; either rank may use any SM. Within one launch, a rank's CTAs never share an SM with the other rank's, because each CTA takes a whole SM. Each rank's CTAs ran on the same 8 SMs in all 2000 calls.
- **Every other setup gives each rank SMs of its own,** including under MPS. In the MPS rows, rank 1 ran within 0.03–0.94 ms while rank 0 held all of its SMs.
- **Under MPS, `%smid` numbers SMs per process:** both ranks report the same SM ids, for example the same 8 ids for the all_reduce CTAs in every call. Those CTAs cannot have shared SMs, since they each hold over half an SM and spin on each other.
- **Correction:** an earlier version of this table counted shared SM ids and reported the MPS rows as fully shared. That was wrong.
- **Without MPS, two processes take turns on the GPU:** each handoff between the ranks waited for a time slice, 4.4 ms per iteration on B200 and 6.5 ms on GB10 (2026-11-16, an earlier version of the probe).

#### Proxy 8-byte all_reduce

The kernel is a proxy for smccl's 8-byte all_reduce on 2 ranks, Ring, LL, 8 channels. It is not smccl's kernel or its NCCL API layer.
- **Kernel:** one CTA per channel and one CTA per SM. Per channel there are two LL exchanges with the peer (16-byte lines of data and flags), as in the 2-rank ring's reduce-scatter and all-gather.
- **Timing:** from issue to the end of the rank's stream synchronize. The ranks start each call together, after a host barrier.
- **Pooling:** each row pools 3 rounds × 2 ranks × 2000 calls = 12000 calls. All 30 runs gave the right sum.

Time per call (µs):

**Table 26. Proxy 8-byte all_reduce: time per call (µs)**

| Setup | GPU | Min | Max | Median | Avg | sd |
|---|---|---|---|---|---|---|
| 1 process, cooperative kernel | B200 | 11.01 | 129.18 | 15.33 | 15.84 | 3.91 |
| 1 process, green contexts, no MPS | B200 | 12.03 | 97.83 | 16.51 | 17.15 | 4.18 |
| 2 processes, green contexts, MPS | B200 | 10.70 | 110.50 | **12.57** | 13.05 | 2.69 |
| 2 processes, MPS limit 50% | B200 | 10.68 | 120.01 | **12.62** | 13.30 | 3.23 |
| 1 process, green contexts, as an MPS client | B200 | 11.55 | 138.79 | 16.83 | 18.07 | 5.86 |
| 1 process, cooperative kernel | GB10 | 6.08 | 1629.15 | 18.10 | 28.65 | 78.40 |
| 1 process, green contexts, no MPS | GB10 | 6.80 | 1238.09 | 17.57 | 25.97 | 58.96 |
| 2 processes, green contexts, MPS | GB10 | 6.26 | 1685.89 | 15.47 | 48.01 | 121.52 |
| 2 processes, MPS limit 50% | GB10 | 6.38 | 1118.95 | 13.74 | 19.13 | 38.71 |
| 1 process, green contexts, as an MPS client | GB10 | 6.70 | 1244.41 | 18.02 | 32.94 | 85.43 |

- **B200:** two processes under MPS are fastest, about 2.8 µs below the cooperative kernel and 3.9 µs below green contexts in one process. The 3 rounds agree within 0.6 µs at the median.
- **GB10:** the GB10 also drives the desktop (Xorg, GNOME Shell on the same GPU). Its medians moved by up to 5 µs between rounds of one setup, and its maxima reach 1–1.7 ms, so its rows do not rank the setups.

#### Where the time goes

The probe splits each call into these parts:
- **Launch calls:** the host time from issue to the return of the last launch call.
- **Synchronize:** the rest of the call. It is made of:
  - **Rank's kernel:** the rank's kernel on the GPU, timed with `%globaltimer`, which counts in steps of about 0.26 µs.
  - **Launch and wake-up latency:** the remainder, from the end of the launch calls until the host thread returns from the synchronize.

B200, mean of the 3 rounds' medians, µs (a new run, 2026-11-16, 3 × 2000 calls per row; the parts are medians, so they do not add up exactly):

**Table 27. Where the time goes, B200 (µs)**

| Setup | Call | Launch calls | Rank's kernel | Start skew between ranks | Launch and wake-up latency |
|---|---|---|---|---|---|
| 1 process, cooperative kernel | 16.27 | 4.70 | 1.96 | 0.00 | 9.58 |
| 1 process, green contexts, no MPS | 18.66 | 7.75 | 2.30 | 0.85 | 8.65 |
| 2 processes, green contexts, MPS | **13.26** | **3.72** | 2.30 | 0.51 | **7.35** |
| 2 processes, MPS limit 50% | 13.93 | 3.92 | 2.22 | 0.60 | 7.75 |
| 1 process, green contexts, as an MPS client | 17.38 | 5.75 | 2.30 | 0.77 | 9.12 |

- **This run reproduces the gap:** 2 processes under MPS are 3.0 µs below the cooperative kernel (2.8 µs in the earlier run). The 3 rounds of the MPS row agree within 0.1 µs.
- **The gap is all on the host:**
  - Launch calls account for 1.0 µs.
  - Launch and wake-up latency accounts for 2.2 µs.
  - The kernel adds 0.3 µs the other way: the cooperative kernel has no start skew, so it is slightly faster.
- **The cause is the process, not the launch method:**
  - With green contexts, one process and two processes make the same calls per rank: event record, stream wait, launch, event record, stream wait.
  - Two processes take half the time in launch calls (3.72 against 7.75 µs) and 1.3 µs less latency. The two host threads of one process share one CUDA driver and wait on each other inside it.
  - One process as an MPS client (5.75 µs) recovers only part of this.
- **GB10:**
  - The kernel takes about 1 µs.
  - Two processes again need the least launch-call time: 2.7–3.1 µs, against 3.2–5.2 µs in one process.
  - Its launch and wake-up latency varies from 8 to 59 µs between rounds, so it does not rank the setups.

### 2.5 8-byte all_reduce: cooperative kernel, green contexts and NCCL (2026-11-16)

These rows time smccl itself, not the proxy of 2.4. Each is `ncclAllReduce` duration under Nsight Systems (µs): all_reduce, 2 ranks, Ring, LL, 8 channels, 8 bytes. Each row pools 3 runs × 2 ranks × 20 timed calls = 120 calls.

- **B200:** the same-container runs of `modal/results/nsys/20261115_200250/`. NCCL ran on 2 B200s, one process per rank; smccl on 1 B200.
- **GB10:** local runs of `build/nccl_perf --ranks 2 --local-ranks 2` with the same settings.
- **Missing rows:** NCCL cannot run 2 ranks on one GPU, so it has no GB10 row. smccl cannot yet run one process per rank, so MPS has no row here; see the proxy of 2.4 and section 2.6.

**Table 28. 8-byte all_reduce: cooperative kernel, green contexts and NCCL (µs)**

| Setup | GPU | Min | Max | Median | Avg | sd |
|---|---|---|---|---|---|---|
| NCCL, 2 processes, 2 GPUs | B200 | 11.86 | 60.73 | 13.25 | 15.01 | 5.71 |
| smccl, 1 process, cooperative kernel | B200 | 9.98 | 34.43 | 12.30 | 14.07 | 4.98 |
| smccl, 1 process, green contexts | B200 | 14.51 | 237.99 | 21.99 | 30.95 | 29.64 |
| smccl, 1 process, cooperative kernel | GB10 | 7.06 | 41.54 | 12.27 | 12.28 | 5.05 |
| smccl, 1 process, green contexts | GB10 | 10.45 | 402.98 | 19.43 | 25.02 | 38.85 |

- **B200, green run 3:** it was about twice as slow throughout. Without it, green contexts give median 18.30, avg 20.60, sd 6.29, max 47.71.
- **GB10 reruns:** the GB10 rows were rerun on 2026-11-16. The first GB10 runs, and every GB10 run between 2026-11-15 19:37 and 2026-11-16 10:12, shared the GPU with a hung green-mode `test_nccl_api` left from stress testing, which kept it 96% busy.

### 2.6 Process per rank (SMCCL_PROCS) (2026-11-16)

smccl can now run each rank as a process of its own, under MPS, as NCCL usually runs:
- **How it runs:** `SMCCL_PROCS=1`, with `SMCCL_GREEN_CTX=1` for green contexts. The launcher runs itself again for each rank.
- **Shared state:**
  - Rank 0 allocates the connection memory, and the other ranks open it with CUDA IPC.
  - Each process builds its own device structs and launches only its own rank's kernel.
  - The ranks meet in POSIX shared memory before each collective.
- **Checked:** `tests/test_nccl_api.cu` passes on GB10 with 2, 4, 6 and 16 ranks, and with Ring, Tree and PAT and LL, LL128 and Simple. With green contexts it passes with 2 and 4 ranks; the GB10 cannot give more ranks a set of SMs each.

8-byte all_reduce, Ring/LL, 2 ranks, 8 channels:
- **Measurement:** the time of each `ncclAllReduce` call (the NVTX range of the call, as before), under Nsight Systems.
- **Calls:** 20 timed calls per rank per run, after warmup. The B200 runs used 3 rounds, so 120 calls per row; the GB10 runs used 6 rounds, so 240 per row.
- **Order:** every row ran in one container (B200, `profile --same`), rotating which goes first each round. NCCL ran on 2 GPUs and smccl on 1.

**Table 29. 8-byte all_reduce with a process per rank (µs)**

| Setup | GPU | Min | Max | Median | Avg | sd |
|---|---|---|---|---|---|---|
| NCCL | B200 | 11.77 | 24.95 | 13.23 | 13.82 | 2.35 |
| smccl, 1 process, cooperative kernel | B200 | 12.14 | 52.74 | 14.41 | 17.15 | 7.33 |
| smccl, 1 process, green contexts | B200 | 14.04 | 59.76 | 28.76 | 27.78 | 8.90 |
| **smccl, process per rank, MPS** | B200 | 6.63 | 26.25 | **7.76** | 8.81 | 3.37 |
| smccl, process per rank, MPS, green contexts | B200 | 9.91 | 18.24 | 11.72 | 12.14 | 1.61 |
| smccl, 1 process, cooperative kernel | GB10 | 6.38 | 36.37 | 8.56 | 10.28 | 4.96 |
| smccl, 1 process, green contexts | GB10 | 8.21 | 559.92 | 15.03 | 19.51 | 41.43 |
| **smccl, process per rank, MPS** | GB10 | 3.74 | 352.11 | **4.42** | 8.56 | 30.48 |
| smccl, process per rank, MPS, green contexts | GB10 | 6.19 | 258.61 | 7.28 | 11.27 | 26.78 |

- **B200:** a process per rank under MPS takes 7.76 µs per call at the median. That is 5.5 µs below NCCL and 6.7 µs below the cooperative kernel.
- **Consistency:** the medians of the 3 rounds were 7.5–7.9 µs. With green contexts as well, the call takes 11.7 µs and varies least (sd 1.6).
- **Why it is fastest:** without green contexts the rank launches straight onto the caller's stream. A call is then one meeting in shared memory plus one kernel launch, with no events and no second stream. Each rank also has a CUDA driver of its own (see "Where the time goes" in 2.4).
- **One process, green contexts:** its median moved from 17.4 to 32.6 µs between rounds. The other rows moved by at most 1.2 µs.
- **GB10:** it ranks the four smccl setups the same way. Its maxima come from the desktop sharing the GPU.

## 3. Full sweep with every smccl mode (2026-11-17)

The sweep of 2026-10-22, repeated with all four smccl modes in one container:
- **Modes:**
  - **Coop:** 1 process, cooperative kernel.
  - **Green:** 1 process, green contexts (`SMCCL_GREEN_CTX=1`).
  - **Procs:** a process per rank, under MPS (`SMCCL_PROCS=1`).
  - **Procs+green:** a process per rank, under MPS, with green contexts.
- **NCCL:** 2.32.3, on 2 or 4 × B200, 1 process per GPU, NVLink SHARP off.
- **Settings:** Ring; Simple, LL and LL128; 8 and 32 channels; 8 B to 128 MB; 20 calls per size after 5 warmup calls.
- **Run:** `modal run modal/nccl_perf_modal.py::main --modes smccl,smccl_green,smccl_procs,smccl_procs_green`.
- **Source:** `modal/results/nccl_perf_B200_20261117_024055.txt`. Every configuration completed.

Geometric mean of smccl relative to NCCL over the 36 configurations. At 8 B the figure is time ÷ NCCL time, so below 1 means smccl is faster. At 128 MB it is bus bandwidth ÷ NCCL's, so above 1 means smccl is faster.

**Table 30. smccl modes against NCCL: geometric means over 36 configurations**

| Mode | 8 B, all | 8 B, Simple | 8 B, LL | 8 B, LL128 | Faster than NCCL at 8 B | 128 MB, 8 channels | 128 MB, 32 channels |
|---|---|---|---|---|---|---|---|
| Coop | 1.21 | 0.98 | 1.74 | 1.05 | 11/36 | 0.98 | 0.92 |
| Green | 1.42 | 1.05 | 2.05 | 1.32 | 6/36 | 0.99 | 0.91 |
| **Procs** | **0.89** | 1.01 | **0.81** | **0.86** | **30/36** | 0.98 | 0.91 |
| Procs+green | 1.02 | 1.05 | 1.03 | 0.99 | 15/36 | 0.99 | 0.91 |

Findings:
- **Small messages:** a process per rank is the first mode that beats NCCL across the board.
  - On LL, the fastest protocol at this size, it takes 6–10 µs against NCCL's 7.4–13 µs.
  - In one process, LL with 4 ranks takes 21–23 µs (cooperative kernel) or 26–32 µs (green contexts). That is the per-call cost described in "Where the time goes" (2.4), and a process per rank removes it.
  - Green contexts add 2–4 µs to a process per rank.
- **Large messages:** the four modes agree to within a few percent, because the launch path no longer matters.
  - **8 channels:** smccl matches NCCL.
  - **32 channels, 2 ranks, Simple:** smccl is 15–27% ahead. For example, reduce_scatter reaches 470 GB/s against 373 GB/s.
  - **32 channels, 4 ranks:** smccl reaches 0.67–0.87 of NCCL, lowest on LL128. Four ranks of 32 CTAs use 128 of the B200's 148 SMs and share one GPU's memory bandwidth, while NCCL has four GPUs.

### 3.1 Time at 8 B (µs)

Bold: faster than NCCL.

**Table 31. Time at 8 B by configuration and smccl mode (µs)**

| Collective | Ranks | Protocol | Channels | NCCL | Coop | Green | Procs | Procs+green |
|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | Simple | 8 | 18.0 | **17.0** | **17.8** | **17.2** | 18.2 |
| all_reduce | 2 | Simple | 32 | 18.6 | **16.3** | **17.8** | **18.0** | 18.7 |
| all_reduce | 2 | LL | 8 | 8.8 | 11.3 | 11.8 | **6.6** | **7.8** |
| all_reduce | 2 | LL | 32 | 8.7 | 15.9 | 18.0 | **7.2** | **8.5** |
| all_reduce | 2 | LL128 | 8 | 14.3 | **13.1** | 15.8 | **11.5** | **13.1** |
| all_reduce | 2 | LL128 | 32 | 14.3 | **13.0** | 15.0 | **11.7** | **12.6** |
| all_reduce | 4 | Simple | 8 | 33.0 | **32.6** | **29.7** | 33.0 | **31.8** |
| all_reduce | 4 | Simple | 32 | 33.2 | 33.4 | **29.6** | **31.9** | **31.0** |
| all_reduce | 4 | LL | 8 | 12.9 | 22.8 | 27.8 | **10.0** | **12.1** |
| all_reduce | 4 | LL | 32 | 13.0 | 23.0 | 28.1 | **9.7** | 13.6 |
| all_reduce | 4 | LL128 | 8 | 21.2 | **21.1** | 26.1 | **16.6** | **19.1** |
| all_reduce | 4 | LL128 | 32 | 21.2 | **20.4** | 24.8 | **16.5** | **19.5** |
| all_gather | 2 | Simple | 8 | 14.0 | 14.0 | 15.8 | **13.8** | 15.5 |
| all_gather | 2 | Simple | 32 | 14.4 | 15.7 | 17.5 | 14.6 | 15.4 |
| all_gather | 2 | LL | 8 | 7.7 | 13.9 | 11.5 | **6.3** | **7.3** |
| all_gather | 2 | LL | 32 | 7.6 | 14.3 | 18.0 | **6.2** | 7.7 |
| all_gather | 2 | LL128 | 8 | 12.1 | 12.9 | **11.7** | **10.4** | **11.3** |
| all_gather | 2 | LL128 | 32 | 12.3 | **10.7** | 18.1 | **10.2** | **11.2** |
| all_gather | 4 | Simple | 8 | 25.0 | **21.5** | **24.4** | 27.4 | 27.7 |
| all_gather | 4 | Simple | 32 | 25.4 | **21.1** | 26.1 | 26.6 | 28.0 |
| all_gather | 4 | LL | 8 | 10.2 | 13.8 | 32.2 | **8.8** | 11.8 |
| all_gather | 4 | LL | 32 | 10.2 | 17.1 | 25.2 | **8.2** | 12.2 |
| all_gather | 4 | LL128 | 8 | 16.0 | 19.4 | 24.4 | **14.5** | 17.3 |
| all_gather | 4 | LL128 | 32 | 15.8 | 20.8 | 30.9 | **14.5** | 17.6 |
| reduce_scatter | 2 | Simple | 8 | 13.6 | 13.8 | 17.5 | **12.8** | 14.7 |
| reduce_scatter | 2 | Simple | 32 | 13.7 | 16.0 | 17.0 | **13.1** | 14.1 |
| reduce_scatter | 2 | LL | 8 | 7.8 | 11.8 | 11.1 | **6.1** | **7.4** |
| reduce_scatter | 2 | LL | 32 | 7.4 | 15.3 | 12.1 | **6.3** | **7.0** |
| reduce_scatter | 2 | LL128 | 8 | 12.5 | 14.0 | 18.0 | **11.3** | 13.0 |
| reduce_scatter | 2 | LL128 | 32 | 12.8 | 13.1 | 16.4 | **11.2** | **12.7** |
| reduce_scatter | 4 | Simple | 8 | 23.2 | **21.5** | 24.0 | 25.4 | 26.3 |
| reduce_scatter | 4 | Simple | 32 | 23.4 | 25.0 | 24.9 | 25.3 | 26.6 |
| reduce_scatter | 4 | LL | 8 | 10.6 | 22.5 | 27.9 | **8.6** | 12.2 |
| reduce_scatter | 4 | LL | 32 | 10.1 | 20.7 | 26.2 | **8.6** | 12.5 |
| reduce_scatter | 4 | LL128 | 8 | 17.8 | 20.7 | 26.3 | **16.4** | 19.5 |
| reduce_scatter | 4 | LL128 | 32 | 17.7 | 21.2 | 25.7 | **16.5** | 19.3 |

### 3.2 Bus bandwidth at 128 MB

NCCL in GB/s; smccl modes as smccl ÷ NCCL.

**Table 32. Bus bandwidth at 128 MB by configuration and smccl mode**

| Collective | Ranks | Protocol | Channels | NCCL (GB/s) | Coop | Green | Procs | Procs+green |
|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | Simple | 8 | 174.1 | 0.99 | 0.99 | 0.98 | 0.99 |
| all_reduce | 2 | Simple | 32 | 484.6 | 1.16 | 1.16 | 1.16 | 1.16 |
| all_reduce | 2 | LL | 8 | 35.9 | 0.93 | 1.02 | 0.93 | 1.02 |
| all_reduce | 2 | LL | 32 | 141.5 | 0.98 | 0.99 | 0.99 | 0.99 |
| all_reduce | 2 | LL128 | 8 | 98.5 | 0.96 | 0.99 | 0.97 | 0.99 |
| all_reduce | 2 | LL128 | 32 | 360.9 | 0.87 | 0.86 | 0.86 | 0.86 |
| all_reduce | 4 | Simple | 8 | 210.3 | 0.96 | 0.95 | 0.95 | 0.95 |
| all_reduce | 4 | Simple | 32 | 576.8 | 0.78 | 0.79 | 0.79 | 0.78 |
| all_reduce | 4 | LL | 8 | 42.8 | 0.95 | 0.95 | 0.95 | 0.95 |
| all_reduce | 4 | LL | 32 | 169.8 | 0.82 | 0.86 | 0.85 | 0.87 |
| all_reduce | 4 | LL128 | 8 | 127.6 | 0.93 | 0.92 | 0.94 | 0.92 |
| all_reduce | 4 | LL128 | 32 | 435.7 | 0.78 | 0.70 | 0.74 | 0.70 |
| all_gather | 2 | Simple | 8 | 126.0 | 1.04 | 1.04 | 1.04 | 1.03 |
| all_gather | 2 | Simple | 32 | 387.3 | 1.15 | 1.17 | 1.15 | 1.17 |
| all_gather | 2 | LL | 8 | 29.8 | 1.09 | 1.19 | 1.09 | 1.20 |
| all_gather | 2 | LL | 32 | 117.2 | 1.13 | 1.13 | 1.13 | 1.13 |
| all_gather | 2 | LL128 | 8 | 103.7 | 1.00 | 1.02 | 1.00 | 1.02 |
| all_gather | 2 | LL128 | 32 | 341.7 | 0.95 | 0.93 | 0.94 | 0.93 |
| all_gather | 4 | Simple | 8 | 167.6 | 1.02 | 1.01 | 1.01 | 1.01 |
| all_gather | 4 | Simple | 32 | 501.9 | 0.79 | 0.79 | 0.80 | 0.78 |
| all_gather | 4 | LL | 8 | 41.4 | 1.17 | 1.17 | 1.17 | 1.17 |
| all_gather | 4 | LL | 32 | 163.4 | 0.92 | 0.97 | 0.97 | 0.97 |
| all_gather | 4 | LL128 | 8 | 135.3 | 0.98 | 0.96 | 0.96 | 0.96 |
| all_gather | 4 | LL128 | 32 | 463.1 | 0.74 | 0.73 | 0.67 | 0.70 |
| reduce_scatter | 2 | Simple | 8 | 151.8 | 0.99 | 0.99 | 1.00 | 0.99 |
| reduce_scatter | 2 | Simple | 32 | 372.9 | 1.26 | 1.26 | 1.27 | 1.26 |
| reduce_scatter | 2 | LL | 8 | 24.4 | 0.92 | 0.97 | 0.92 | 0.97 |
| reduce_scatter | 2 | LL | 32 | 95.7 | 0.97 | 0.98 | 0.98 | 0.98 |
| reduce_scatter | 2 | LL128 | 8 | 77.2 | 0.95 | 0.95 | 0.95 | 0.95 |
| reduce_scatter | 2 | LL128 | 32 | 274.8 | 0.91 | 0.90 | 0.90 | 0.89 |
| reduce_scatter | 4 | Simple | 8 | 214.4 | 0.94 | 0.94 | 0.94 | 0.94 |
| reduce_scatter | 4 | Simple | 32 | 500.6 | 0.82 | 0.83 | 0.84 | 0.82 |
| reduce_scatter | 4 | LL | 8 | 31.9 | 0.93 | 0.92 | 0.92 | 0.92 |
| reduce_scatter | 4 | LL | 32 | 125.9 | 0.89 | 0.89 | 0.89 | 0.90 |
| reduce_scatter | 4 | LL128 | 8 | 116.4 | 0.99 | 0.97 | 0.97 | 0.97 |
| reduce_scatter | 4 | LL128 | 32 | 395.1 | 0.80 | 0.75 | 0.77 | 0.76 |

## 4. Large messages: bandwidth

### 4.1 Bandwidth model: busbw and memory traffic (2026-11-18)

A model of the bytes each rank moves explains the 128 MB results of the sweep in section 3. All of it is Ring with the Simple protocol.

#### Busbw

Symbols: n ranks, size S as nccl-tests reports it, time t per call, C channels per rank, chunk c = S/n.

**Table 33. busbw by collective**

| Collective | S is | busbw |
|---|---|---|
| all_reduce | each rank's buffer | (S/t) × 2(n−1)/n |
| all_gather | the whole receive buffer | (S/t) × (n−1)/n |
| reduce_scatter | the whole send buffer | (S/t) × (n−1)/n |

For the ring, busbw is exactly the bytes each rank sends to its neighbour per second: 2(n−1)·c/t for all_reduce, and (n−1)·c/t for the other two.

#### Memory traffic

Bytes each rank's SMs read and write per call. "Own buffer" is the connection buffer the previous rank writes into; "next rank's buffer" is the one this rank writes into.

**Table 34. Bytes read and written per rank, by buffer**

| Collective | Input | Own buffer | Next rank's buffer | Output | Total M per rank |
|---|---|---|---|---|---|
| all_reduce | n·c | 2(n−1)·c | 2(n−1)·c | n·c | (6n−4)·c |
| all_gather | c | (n−1)·c | (n−1)·c | n·c | (3n−1)·c |
| reduce_scatter | n·c | (n−1)·c | (n−1)·c | c | (3n−1)·c |

The factor f is bytes read and written per byte of busbw: M per rank ÷ bytes sent per rank. f counts bytes, which is what HBM carries. It does not predict the SMs' rate, because a stored byte costs an SM about 3× a loaded one; section 4.4 ("Why NCCL at 8 channels…") models the rate from loads and stores per byte sent.

**Table 35. f: bytes read and written per byte of busbw**

| Collective | f | n = 2 | n = 4 |
|---|---|---|---|
| all_reduce | (3n−2)/(n−1) | 4 | 3.33 |
| all_gather | (3n−1)/(n−1) | 5 | 3.67 |
| reduce_scatter | (3n−1)/(n−1) | 5 | 3.67 |

Memory bandwidth, from f and busbw:

**Table 36. Memory and NVLink bandwidth from f and busbw**

| | NCCL (1 rank per GPU) | smccl (n ranks on 1 GPU) |
|---|---|---|
| Per GPU | f × busbw | n × f × busbw |
| Per channel (one SM) | f × busbw / C | f × busbw / C |
| NVLink, each direction, per GPU | busbw | 0 |

- **NCCL per GPU:** a rank's writes into the next rank's buffer go over NVLink to the next GPU. The same amount arrives from the previous rank and lands in this GPU's memory, so each GPU sees f × busbw. NCCL reported `directMode 0` and `via P2P/CUMEM`, so it writes through the connection buffers as counted.
- **smccl per GPU:** all n ranks are on one GPU. For all_reduce, n × f × busbw simplifies to (6n−4)·S/t.
- **Upper bound:** these are bytes the SMs load and store. Reads that hit in L2 never reach HBM, so the per-GPU figure bounds HBM traffic from above.
- **Not included:** flags, fences and polling. LL and LL128 also carry flags in the connection buffers: LL doubles the connection-buffer traffic, LL128 adds about 7%.

#### How f is counted

f is the bytes one rank's SMs read and write per call, divided by the bytes that rank sends to the next rank:

```
f = (bytes read + bytes written by one rank's SMs) ÷ (bytes sent to the next rank)
```

The bytes sent are what busbw measures (busbw × t), so memory traffic = f × busbw. Both libraries run the same NCCL device code, so f is the same for both.

**Table 37. What each ring primitive reads and writes, per chunk c**

| Primitive | Reads | Writes |
|---|---|---|
| `send`, `directSend` | input c | next buffer c |
| `directCopySend` | input c | output c + next buffer c |
| `recvReduceSend`, `directRecvReduceDirectSend` | own buffer c + input c | next buffer c |
| `directRecvReduceCopyDirectSend` | own buffer c + input c | output c + next buffer c |
| `recvReduceCopy` | own buffer c + input c | output c |
| `directRecvCopyDirectSend` | own buffer c | output c + next buffer c |
| `directRecv` | own buffer c | output c |

- **Own buffer:** the connection buffer the previous rank wrote into.
- **Next buffer:** the next rank's connection buffer. With NCCL it is on the next GPU, so writes to it cross NVLink.
- **Bytes sent:** the writes to the next buffer.

Each collective's ring runs these primitives step by step. With n = 2:

**Table 38. Steps of each ring collective with 2 ranks, and their f**

| Collective | Step | Primitive | Reads | Writes | Sent |
|---|---|---|---|---|---|
| all_reduce | 0 | `directSend` | input c | next c | c |
| | 1 | `directRecvReduceCopyDirectSend` | own c + input c | output c + next c | c |
| | 2 | `directRecv` | own c | output c | 0 |
| | **Total** | | **4c** | **4c** | **2c** → f = 8c ÷ 2c = **4** |
| all_gather | 0 | `directCopySend` | input c | output c + next c | c |
| | 1 | `directRecv` | own c | output c | 0 |
| | **Total** | | **2c** | **3c** | **c** → f = 5c ÷ c = **5** |
| reduce_scatter | 0 | `send` | input c | next c | c |
| | 1 | `recvReduceCopy` | own c + input c | output c | 0 |
| | **Total** | | **3c** | **2c** | **c** → f = 5c ÷ c = **5** |

- **Source:** the steps are in `third_party/nccl/src/device/all_reduce.h` (`runRing`, step 0 to the final `directRecv`), `all_gather.h` and `reduce_scatter.h`.
- **all_reduce, general n:** n − 2 `directRecvReduceDirectSend` and n − 2 `directRecvCopyDirectSend` steps sit between those shown. That gives (6n−4)c of traffic and 2(n−1)c sent, so f = (3n−2)/(n−1).
- **all_gather and reduce_scatter, general n:** n − 2 `directRecvCopyDirectSend` or `recvReduceSend` steps. That gives (3n−1)c of traffic and (n−1)c sent, so f = (3n−1)/(n−1).

**all_reduce is reduce_scatter followed by all_gather, fused into one pass.** Its first n − 1 steps are a reduce-scatter and its last n − 1 an all-gather. At step k−1 (`directRecvReduceCopyDirectSend`) the finished chunk is written to the output and sent in the same pass. Run as two collectives, reduce_scatter would write the chunk to its output, and all_gather would read it back to send it:

**Table 39. all_reduce fused, against reduce_scatter then all_gather**

| Per rank | Memory traffic | Bytes sent | f, n = 2 | f, n = 4 |
|---|---|---|---|---|
| reduce_scatter, then all_gather | (3n−1)c + (3n−1)c = (6n−2)c | 2(n−1)c | 5 | 3.67 |
| all_reduce, fused | (6n−4)c | 2(n−1)c | **4** | **3.33** |

The fused version sends the same bytes with 2c less traffic. Per SM, it gives 25% more busbw than reduce_scatter or all_gather with 2 ranks, and 10% more with 4.

**The probe's f.** The same ratio applies to the probe of section 4.2: bytes the SMs read and write, divided by bytes sent over NVLink. The probe computes both from its buffer size, not from counters (`tests/membw_probe.cu`, `issued` and `nvl`), so f = 2 for copy is fixed by its definition. For example, peer_write copy with 8 CTAs has 754.3 ÷ 377.1 = 2.0.

**Table 40. f of the probe's paths**

| Probe path | Reads per byte sent | Writes per byte sent | f |
|---|---|---|---|
| peer_write copy, ring copy | 1 (local) | 1 (peer) | 2 |
| peer_write reduce | 2 (local) | 1 (peer) | 3 |
| local | 1 or 2 | 1 | none, nothing is sent |

The probe's bytes stay in the peer's memory. In a collective the next rank reads them back from its connection buffer, and that read is part of the collective's "own buffer" reads.

Assumptions behind f:
- **Out of place.** `examples/nccl_perf.cu` allocates separate send and receive buffers. In place, all_gather's step 0 is `directSend`, with no copy to the output, and f would be (3n−2)/(n−1).
- **Through the connection buffers.** NCCL reports `directMode 0`, so each rank writes into the next rank's connection buffer and that rank reads it back. If NCCL wrote straight into the peer's output, the own-buffer reads would disappear and f would be smaller.
- **Every byte counted once, Simple protocol.** The bullets above cover L2 hits, flags and the LL and LL128 protocols.

#### Busbw and memory bandwidth at 128 MB

From the sweep of 2026-11-17 (`modal/results/nccl_perf_B200_20261117_024055.txt`), Ring/Simple. smccl is the cooperative kernel; the other modes are within 3% at this size.

**Table 41. Busbw and memory bandwidth at 128 MB, sweep of 2026-11-17**

| Collective | Ranks | Ch | f | Busbw per rank, NCCL | Busbw per rank, smccl | Mem per channel, NCCL | Mem per channel, smccl | Mem per GPU, NCCL | Mem per GPU, smccl |
|---|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | 8 | 4 | 174.1 GB/s | 171.6 GB/s | 87.0 GB/s | 85.8 GB/s | 0.70 TB/s | 1.37 TB/s |
| all_reduce | 2 | 32 | 4 | 484.6 GB/s | 562.7 GB/s | 60.6 GB/s | 70.3 GB/s | 1.94 TB/s | 4.50 TB/s |
| all_reduce | 4 | 8 | 3.33 | 210.3 GB/s | 200.9 GB/s | 87.6 GB/s | 83.7 GB/s | 0.70 TB/s | 2.68 TB/s |
| all_reduce | 4 | 32 | 3.33 | 576.8 GB/s | 450.0 GB/s | 60.1 GB/s | 46.9 GB/s | 1.92 TB/s | **6.00 TB/s** |
| all_gather | 2 | 8 | 5 | 126.0 GB/s | 130.5 GB/s | 78.8 GB/s | 81.6 GB/s | 0.63 TB/s | 1.30 TB/s |
| all_gather | 2 | 32 | 5 | 387.3 GB/s | 445.0 GB/s | 60.5 GB/s | 69.5 GB/s | 1.94 TB/s | 4.45 TB/s |
| all_gather | 4 | 8 | 3.67 | 167.6 GB/s | 170.1 GB/s | 76.8 GB/s | 78.0 GB/s | 0.61 TB/s | 2.49 TB/s |
| all_gather | 4 | 32 | 3.67 | 501.9 GB/s | 394.7 GB/s | 57.5 GB/s | 45.2 GB/s | 1.84 TB/s | **5.79 TB/s** |
| reduce_scatter | 2 | 8 | 5 | 151.8 GB/s | 150.3 GB/s | 94.9 GB/s | 93.9 GB/s | 0.76 TB/s | 1.50 TB/s |
| reduce_scatter | 2 | 32 | 5 | 372.9 GB/s | 469.8 GB/s | 58.3 GB/s | 73.4 GB/s | 1.86 TB/s | 4.70 TB/s |
| reduce_scatter | 4 | 8 | 3.67 | 214.4 GB/s | 201.6 GB/s | 98.3 GB/s | 92.4 GB/s | 0.79 TB/s | 2.96 TB/s |
| reduce_scatter | 4 | 32 | 3.67 | 500.6 GB/s | 409.8 GB/s | 57.4 GB/s | 47.0 GB/s | 1.84 TB/s | **6.01 TB/s** |

Findings:
- **8 channels: each SM's own throughput is the limit.**
  - Both libraries move the same per channel: 77–98 GB/s depending on the collective, within a few percent inside each collective.
  - The per-GPU loads are far below anything shared: NCCL uses 0.6–0.8 TB/s per GPU and 18–31% of the ~700 GB/s that SMs can push over NVLink (section 4.2).
  - **Why 2 ranks give lower busbw than 4:** with 2 ranks, each byte of busbw costs more reads and writes. For all_reduce it costs 4 bytes against 3.33. The SM moves the same bytes either way, so busbw per channel at 2 ranks is 3.33/4 = 0.83 of that at 4 ranks, as measured (0.83 for NCCL, 0.85 for smccl).
- **NCCL at 32 channels: the same 57–61 GB/s per SM and 1.84–1.94 TB/s per GPU for every collective and both rank counts.**
  - Each GPU runs one rank whatever n is, so its load doesn't change with n. That is why NCCL's busbw rises from 2 to 4 ranks, as at 8 channels.
  - Per SM, NCCL loses 23–42% from 8 to 32 channels (31% for all_reduce).
  - **NVLink capacity:** 18 links at 53.125 GB/s, about 956 GB/s per direction (`nvidia-smi nvlink -s`). SMs reach about 700 GB/s of it in a ring (section 4.2).
  - **4 ranks: near the NVLink ceiling.** NCCL's asymptotic busbw (busbw∞, defined in section 4.4) was 583–664 GB/s in this sweep, 83–95% of that 700.
  - **2 ranks: below it,** at 406–521 GB/s (58–75%). The likely cause is the link starting to queue writes before it is full; the probe's writes per CTA fall sharply past about 600 GB/s. Not yet confirmed for NCCL.
  - **Not HBM:** under 2 TB/s per GPU.
  - **Not reads:** NCCL writes to the peer.
- **smccl at 32 channels, 2 ranks: 70–73 GB/s per SM, 4.5–4.7 TB/s on the GPU.**
  - Its connection buffers are in the GPU's own memory, so it loses less per SM than NCCL: 15–22%.
  - That is the HBM curve for 64 CTAs: the probe gets 69–70 GB/s per CTA at 64 CTAs.
  - That is why it is 1.15–1.27× NCCL in this sweep. With every case on one machine it is 1.04–1.21 (section 4.3). Section 4.4 explains how crossing NVLink costs NCCL this. smccl never crosses NVLink, so a multi-GPU deployment would not get this advantage.
- **smccl at 32 channels, 4 ranks: 45–47 GB/s per SM, and 5.8–6.0 TB/s on the GPU for every collective.**
  - **At the HBM ceiling:** the four ranks' 128 CTAs share one GPU. The probe reaches 6.05–6.34 TB/s with 128 CTAs, so smccl's 5.8–6.0 TB/s is 95–99% of it.
  - That is why NCCL is ahead here (0.78–0.82). Reaching NCCL's 60 GB/s per SM would need about 7.7 TB/s, beyond the 6.4–6.6 TB/s the probe reaches with all 148 SMs.

### 4.2 Bandwidth ceilings (2026-11-18)

`tests/membw_probe.cu` measures what SMs can move, by number of CTAs, on 4 × B200 (`modal run modal/nccl_perf_modal.py::membw`, `modal/results/membw_B200_20261118_211952.txt`).
- **Kernel (Tables 42–43):** one CTA per SM, 512 threads, 16-byte loads and stores. Each thread loads 4 × 16 B, then stores them, then loads the next 4.
  - NCCL's loop has this shape, but loads 8 per thread on B200 (`ncclCollUnroll`).
  - These two tables therefore understate NCCL's rate per SM at 16–96 CTAs; see "Loads, stores and unroll" below.
- **Buffers:** 1 GiB each, far larger than the 126 MB L2, so the traffic reaches HBM.
- **Paths:**
  - **local:** read and write on one GPU, smccl's path.
  - **peer_write:** read locally, write the next GPU over NVLink, NCCL's sends.
  - **peer_read:** read the next GPU over NVLink, write locally.
  - **ring:** every GPU at once writes to the next, so each also receives from the previous one, as in NCCL's ring.
- **Ops:** copy (1 read, 1 write) and reduce (2 reads, 1 write).

#### HBM (local path)

Reads and writes together, since this table is about memory traffic. Bytes copied per second are half the copy figures, and a third of the reduce figures.

**Table 42. HBM bandwidth by number of CTAs (probe, local path, reads + writes)**

| CTAs | 1 | 8 | 16 | 32 | 64 | 128 | 148 |
|---|---|---|---|---|---|---|---|
| copy, GB/s per GPU | 94 | 736 | 1,418 | 2,581 | 4,430 | 6,046 | **6,370** |
| copy, GB/s per CTA | 94 | 92 | 89 | 81 | 69 | 47 | 43 |
| reduce, GB/s per GPU | 92 | 722 | 1,400 | 2,607 | 4,508 | 6,343 | **6,603** |
| reduce, GB/s per CTA | 92 | 90 | 87 | 81 | 70 | 50 | 45 |

- **One SM:** about 93 GB/s.
- **Many SMs:** as more SMs share HBM each gets less, and the GPU tops out at 6.4–6.6 TB/s, about 80% of the rated 8 TB/s.

#### NVLink

GB/s per direction per GPU:

**Table 43. NVLink bandwidth by number of CTAs (probe)**

| CTAs | 1 | 8 | 16 | 32 | 64 | 148 |
|---|---|---|---|---|---|---|
| peer_write, copy | 47 | 377 | **707** | 680 | 714 | 716 |
| ring, copy | 47 | 363 | 687 | 663 | 672 | 702 |
| peer_read, copy | 16 | 132 | 246 | 478 | 753 | 777 |

- **Usable bandwidth:** about 715 GB/s one way and about 700 GB/s in a ring, 73–75% of the rated 956 GB/s.
- **Writes fill the link early:** 16 CTAs already reach it. Past that, adding CTAs only lowers each CTA's share.
- **Writes over NVLink cost an SM nothing at low load:** one CTA moves 94 GB/s writing to a peer, the same as locally. Reads over NVLink cost: 33 GB/s per CTA, so reads need 64 CTAs to fill the link.
- **Dip at 24 CTAs:** peer_write and ring drop to about 594 GB/s at 24 CTAs and recover by 48. It came back in all three rounds of the 2026-11-22 run (640 GB/s for copy at 24 CTAs). Not explained.

#### Loads, stores and unroll (2026-11-22)

A second probe run on 4 × B200: 3 rounds that agree within 2% (`modal/results/membw_B200_20261122_153030.txt`). The probe changed in four ways:
- **NCCL's instructions:** loads and stores are now `ld.volatile.global.v2.b64` and `st.global.v2.b64`, as in NCCL's `op128.h`. Each thread issues all of a group's loads before its stores.
- **Unroll:** `unroll=` sets the loads per thread. The default is NCCL's `COLL_UNROLL`: 8 on B200, 6 on GB10.
- **New ops:**
  - **load only** and **store only**;
  - **`copy-pipe`:** double-buffered, so up to 2 × unroll loads are in flight;
  - **`copy-ws`:** warp-specialized, with P producer warps loading into a ring of S buffers in shared memory and the other warps storing from it.

**Table 44. One SM's rate by loop and loads in flight (local path; GB/s per CTA of bytes moved: loaded, stored, copied, or produced by reduce; median of 3 rounds)**

| CTAs | load u4 | load u8 | load u16 | store (any unroll) | copy u4 | copy u8 (NCCL) | copy u16 | copy-pipe u8 | reduce u8 | copy-ws 8:8:3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 53.7 | 94.8 | 150.8 | 62.8 | 46.6 | 48.4 | 48.4 | 48.5 | 38.7 | 20.8 |
| 8 | 54.4 | 96.7 | 148.8 | 62.2 | 45.0 | 48.3 | 48.3 | 48.4 | 38.7 | 20.5 |
| 16 | 53.7 | 95.0 | 145.8 | 62.2 | 43.7 | 48.1 | 48.2 | 48.3 | 38.7 | 20.2 |
| 32 | 53.9 | 91.3 | 138.2 | 61.9 | 40.1 | 47.7 | 48.0 | 48.1 | 38.5 | 19.6 |
| 64 | 51.4 | 81.0 | 106.0 | 57.8 | 34.3 | 42.3 | 45.6 | 45.3 | 34.4 | 18.2 |
| 128 | 44.1 | 54.7 | 55.7 | 49.7 | 23.6 | 23.5 | 23.3 | 23.2 | 16.7 |  |
| 148 | 41.6 | 47.8 | 47.4 | 42.5 | 21.5 | 20.1 | 20.3 | 20.2 | 14.2 |  |

The rates count bytes moved, not memory traffic. A copy reads and writes each byte, so its reads + writes are twice the figure, and a reduce's three times. The probe prints both.

**Table 45. Time to move 1 GiB at unroll 8, with 1 and 8 CTAs (median of 3 rounds)**

| Path | Op | One launch does | 1 CTA: time (ms) | 1 CTA: bytes moved (GB/s) | 8 CTAs: time (ms) | 8 CTAs: bytes moved per GPU (GB/s) | 8 CTAs: per CTA (GB/s) | Over NVLink |
|---|---|---|---|---|---|---|---|---|
| local | load | read 1 GiB | **11.32** | 94.8 | **1.389** | 773.0 | 96.6 | – |
| local | store | write 1 GiB | **17.10** | 62.8 | **2.158** | 497.6 | 62.2 | – |
| local | copy | read 1 GiB, write 1 GiB | **22.18** | 48.4 | **2.778** | 386.5 | 48.3 | – |
| local | reduce | read 2 GiB (a, b), write 1 GiB | **27.75** | 38.7 | **3.468** | 309.6 | 38.7 | – |
| peer_write | store | write 1 GiB to GPU 1 | **17.10** | 62.8 | **2.143** | 501.0 | 62.6 | writes |
| peer_write | copy | read 1 GiB, write 1 GiB to GPU 1 | **22.18** | 48.4 | **2.781** | 386.1 | 48.3 | writes |
| ring | copy | each GPU: read 1 GiB, write 1 GiB to the next GPU | **22.18** | 48.4 | **2.786** | 385.4 | 48.2 | writes |
| peer_read | load | read 1 GiB from GPU 1 | **35.71** | 30.1 | **4.604** | 233.2 | 29.2 | reads |
| peer_read | copy | read 1 GiB from GPU 1, write 1 GiB | **36.70** | 29.3 | **4.747** | 226.2 | 28.3 | reads |

- **Every row moves the same 1 GiB buffer,** so the times compare directly.
- **8 CTAs move 8 times as much** as one CTA, until a link or HBM limit is reached. The probe's peer_write copy: 8 × 48.4 = 387 GB/s per GPU, against 386 measured (as in Table 56). Over NVLink, peer reads are still far from the link's limit at 8 CTAs: 233 GB/s against about 780.
- **A copy takes 22.2 ms,** about twice as long as loading alone (11.3 ms). The factor of 2 holds at unroll 8 only (next table). It copies 48.4 GB/s, and its reads run at half the load-only rate.
- **The copy's time lies between the two extremes:**
  - **Fully overlapped,** it would take only as long as its slower part, the stores (17.1 ms).
  - **One after the other,** it would take 28.4 ms.

  This partial overlap is what the fitted costs L and S describe (section 4.4, Table 56).
- **Writing to the other GPU costs nothing extra:** peer_write copy and store take the same time as local copy and store. Stores are posted, so nothing waits for them to cross NVLink.
- **Reading from the other GPU does cost:** peer_read load takes 3.2× as long as a local load (35.7 against 11.3 ms), because each load waits for its round trip over NVLink.

**Table 46. Copy against loads alone, by unroll (one CTA, local, bytes moved per second, GB/s)**

| Unroll | Loads only | Copy | Loads only ÷ copy |
|---|---|---|---|
| 4 | 53.7 | 46.6 | 1.15 |
| 8 (NCCL) | 94.8 | 48.4 | 1.96 |
| 16 | 150.8 | 48.4 | 3.12 |

- **Both are measured:** timed kernels over the same 1 GiB.
- **The copy levels off at about 48 GB/s from unroll 8 up,** while loads alone keep rising with the unroll. So the factor of 2 comes from where unroll 8 sits on the load curve.
- **Why the copy levels off:** from unroll 8 the stores set its pace. Stores alone top out at 62.8 GB/s; the copy reaches only 48.4 because its loads share the SM.
- **At unroll 4 the load wait still limits the copy,** with too few loads in flight. The copy (46.6) is then close to loads alone (53.7).
- **The same coincidence** gives the fitted L ≈ 2 × the unroll-8 load rate in section 4.4.

**The three kernels** (`tests/membw_probe.cu`) share the same loop, indexing and instructions. They differ only in whether each pass loads, stores, or does both.

**Table 47. Probe kernels for loads, stores and copies**

| Op | Kernel | Lines | Each pass of the loop, per thread |
|---|---|---|---|
| load | `streamLoad<U>` | 186–206 | U loads, all issued first, then XORed into a register so they are kept |
| store | `streamStore<U>` | 208–225 | U stores of one constant set before the loop (the GPU's number + 1); nothing is loaded or computed per element |
| copy | `stream<false, U>` | 109–138 | U loads, then U stores of the loaded data; each store waits for its load (NCCL's shape) |
| reduce | `stream<true, U>` | 109–138 | U loads of `a` and U of `b`, add, then U stores |

- **Instructions:** NCCL's own, from `op128.h`.
  - `ldv` (lines 89–93): `ld.volatile.global.v2.b64`, a 16-byte load.
  - `stg` (lines 94–103): `st.global.v2.b64`, a 16-byte store.
- **Buffers and launch** (lines 531–556):
  - `ptrs` picks the buffers. For `local` both are on GPU 0. `peer_write` and `ring` point `dst` at the next GPU, and `peer_read` points `a` at it.
  - `launch` starts c CTAs × 512 threads over the same 1 GiB, and passes the unroll U.

#### Bytes per SM clock: B200 against GB10 (2026-11-26)

The probe now measures the SM clock during each launch: thread 0 of CTA 0 reads `clock64()` and `%globaltimer` at the start and end of the launch. It reports bytes moved per CTA per clock alongside GB/s.
- **Runs:** `modal/results/membw_B200_20261126_153627.txt` (4 × B200) and `modal/results/membw_GB10_20261126_153540.txt` (local GB10, local path only).
- **Clock under load:** B200 **1960 MHz**, GB10 **2411 MHz**, steady in every test. GB10's rated maximum is 3003 MHz.

**Table 48. One CTA, bytes moved per SM clock (GB/s per CTA in brackets)**

| | B200 | GB10 |
|---|---|---|
| stores alone, unroll 4, 8 and 16 | **32.0** (62.7) | **32.0** (77.1) |
| loads alone, u4 | 28.4 (55.7) | 26.4 (63.7) |
| loads alone, u8 | 51.2 (100.4) | 32.0 (77.1) |
| loads alone, u16 | **83.2** (163.1) | 31.6 (76.3) |
| copy, u8 (bytes copied) | 24.7 (48.4) | 25.2 (60.7) |
| reduce, u8 (bytes produced) | 19.8 (38.7) | 16.0 (38.5) |
| copy-ws 8:8:3 | 10.8 (21.2) | 8.4 (20.2) |

- **Stores are limited to 32 bytes per clock per SM on both GPUs,** at every unroll. That is a property of the SM, not of B200's memory system. B200 stores fewer GB/s per SM than GB10 only because its clock is lower.
- **B200's SM brings data in faster than it sends data out.** Its loads pass 32 bytes per clock and reach 83 at unroll 16, still rising with more loads in flight. GB10's loads stop at 32, the same as its stores.
- **A copy moves about the same per clock on both:** 24.7 against 25.2 bytes per clock. The GB/s difference between the GPUs for copies is just their clocks.
- **The same 32 bytes per clock** is the store limit S in Table 54 (64.2 GB/s ≈ 32.7 bytes per clock at 1960 MHz).
- **GB10 is memory-limited from about 8 CTAs:** its LPDDR5x delivers about 236 GB/s for reads alone and 197 GB/s for writes alone.
- **Run to run:** loads alone at unroll 8 on one B200 CTA measured 100.4 GB/s here, against 94.8 on 2026-11-22. Stores and copies agree within 1%.
- **The store value doesn't matter:** with every store writing one constant set before the loop (no arithmetic per element), stores alone still stop at 32 bytes per clock on both GPUs.
  - **B200:** 31.99 bytes per clock at unroll 4, 8 and 16 (62.6 GB/s), against 32.0 with the index pattern, on both the local and peer_write paths (`modal/results/membw_B200_20261126_174625.txt`).
  - **GB10:** 31.6–31.95.
  - **So** the store limit is the SM's, not the probe's arithmetic.

**Table 49. Loads only (GB/s; local per CTA and per GPU, peer read per direction over NVLink)**

| CTAs | Local, u4 | Local, u8 | Local, u16 | Local per GPU, u16 | Peer read over NVLink, u4 | u8 | u16 |
|---|---|---|---|---|---|---|---|
| 1 | 53.7 | 94.8 | 150.8 | 151 | 16 | 30 | 57 |
| 2 | 53.7 | 95.4 | 151.4 | 303 | 31 | 60 | 112 |
| 4 | 54.1 | 96.5 | 151.7 | 607 | 62 | 118 | 221 |
| 8 | 54.4 | 96.7 | 148.8 | 1,190 | 123 | 233 | 426 |
| 16 | 53.7 | 95.0 | 145.8 | 2,334 | 243 | 454 | 749 |
| 24 | 54.0 | 93.5 | 143.3 | 3,440 | 357 | 656 | 772 |
| 32 | 53.9 | 91.3 | 138.2 | 4,421 | 472 | 757 | 776 |
| 48 | 51.7 | 86.5 | 124.4 | 5,972 | 680 | 767 | 781 |
| 64 | 51.4 | 81.0 | 106.0 | 6,786 | 757 | 776 | 781 |
| 96 | 48.0 | 68.1 | 74.4 | 7,140 | 768 | 778 | 781 |
| 128 | 44.1 | 54.7 | 55.7 | 7,130 | 773 | 763 | 775 |
| 148 | 41.6 | 47.8 | 47.4 | 7,018 | 775 | 765 | 780 |

- **Local:** loads per CTA rise with the unroll, because they are limited by their round trip. With all 148 SMs the GPU reads about 7.0 TB/s at unroll 8 and 16.
- **Peer read:** per CTA it is about 3.4× slower than local at the same unroll (15.6 against 53.7 GB/s at u4, one CTA), a round trip of about 2 µs. It needs 24 CTAs at u16, 32 at u8, or 64–96 at u4 to reach the link's 760–780 GB/s.

**Table 50. Stores only (GB/s; local per CTA and per GPU, peer write and ring per direction over NVLink)**

| CTAs | Local, u4 | Local, u8 | Local, u16 | Local per GPU, u8 | Peer write over NVLink, u4 | u8 | u16 | Ring over NVLink, u4 | u8 | u16 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 62.8 | 62.8 | 62.8 | 63 | 63 | 63 | 63 | 63 | 63 | 63 |
| 2 | 62.8 | 62.8 | 62.8 | 126 | 126 | 126 | 126 | 126 | 126 | 126 |
| 4 | 62.2 | 62.3 | 62.4 | 249 | 251 | 251 | 251 | 250 | 251 | 251 |
| 8 | 62.2 | 62.2 | 62.4 | 498 | 501 | 501 | 501 | 500 | 501 | 500 |
| 16 | 62.0 | 62.2 | 62.2 | 995 | 664 | 672 | 671 | 590 | 590 | 589 |
| 24 | 61.9 | 61.9 | 62.0 | 1,486 | 664 | 664 | 668 | 610 | 617 | 618 |
| 32 | 61.3 | 61.9 | 61.9 | 1,979 | 716 | 715 | 715 | 706 | 709 | 708 |
| 48 | 61.2 | 61.5 | 61.6 | 2,952 | 697 | 707 | 713 | 675 | 680 | 682 |
| 64 | 57.5 | 57.8 | 58.4 | 3,701 | 716 | 716 | 716 | 689 | 691 | 691 |
| 96 | 56.5 | 57.0 | 57.4 | 5,467 | 694 | 708 | 713 | 684 | 699 | 705 |
| 128 | 48.6 | 49.7 | 50.0 | 6,364 | 710 | 711 | 711 | 702 | 704 | 702 |
| 148 | 42.1 | 42.5 | 42.9 | 6,293 | 711 | 712 | 712 | 702 | 703 | 704 |

- **Local:** stores stay at about 62 GB/s per CTA at every unroll up to 48 CTAs; posted stores don't depend on how many are issued at once. With all 148 SMs the GPU writes about 6.3 TB/s.
- **Peer write and ring:** one CTA stores to the peer at the local rate (62.8 GB/s). 8 CTAs reach 500 GB/s, and 32 CTAs the link's 706–716 GB/s.
- **Dip:** 16–24 CTAs fall below 32: 664–672 against 715 GB/s on peer_write, and 589–618 against 706–709 on ring.

- **Loads wait for their data; stores are posted and don't.**
  - **Loads** run at the bytes in flight divided by the round trip. 32, 64 and 128 KiB in flight per CTA give 54, 95 and 151 GB/s, a round trip of 0.6–0.9 µs.
  - **Stores** stay at 63 GB/s per SM at every unroll. That is a throughput limit: how fast the SM's path to memory drains. It works out to 32 bytes per SM per cycle at 1.965 GHz, an inference from the numbers.
- **Over NVLink the difference is plain.** At unroll 4, one CTA:
  - **stores** to the peer GPU at the local rate, 62.8 GB/s;
  - **loads** from it at only 15.6 GB/s (30 and 57 at unroll 8 and 16), a round trip of about 2 µs.

  The ceilings are about 715 GB/s for writes and 780 GB/s for reads.
- **In a copy, loads and stores share the SM's capacity.**
  - **Not independent:** if loads and stores had independent paths, a copy and a reduce could each reach the store limit, 62.8 GB/s. One CTA copies 48.4 and reduces 38.7.
  - **The fitted costs:** at NCCL's unroll 8, a loaded byte costs the SM 1/193 and a stored byte 1/64.6 of a second per GB. So a store costs about 3× a load (section 4.4, Table 56).
  - **Why L is above loads alone** (94.8 GB/s at unroll 8): loads alone are limited by their round trip. In a copy about half of that wait is hidden behind the stores.
- **Neither pipelining nor more loads help a copy.** `copy-pipe` u8, with up to 16 loads in flight, matches copy u8 (48.5 against 48.4 GB/s copied), and copy u16 matches copy u8. Once loads are fast enough, the shared store path sets the rate.
- **Warp specialization is 2.3× slower** (20.8 against 48.4 GB/s copied). Each role has half the warps:
  - **Producers alone** load 22 GB/s, against 54 for 16 warps with the same 32 KiB in flight.
  - **Consumers alone** store 34 GB/s, against 63.
  - **The other configurations** are slower still: 8:4:6 reaches 24.7 and 4:8:6 reaches 21.0.
- **NCCL's unroll 8 holds each SM's rate as CTAs share HBM:** 47.7 against 40.1 GB/s copied per CTA at 32 CTAs, and 42.3 against 34.3 at 64. At 148 CTAs every loop is at the HBM ceiling: about 3.0–3.2 TB/s copied, which is 6.0–6.4 TB/s of reads + writes.
  - **Consequence:** r for NCCL-style code on B200 (reads + writes per CTA) is twice the copy u8 row, not Table 42's unroll-4 rows. The bounds in section 4.4 use Table 42, so they are too low at 16–96 CTAs.

### 4.3 All eight cases on one machine (2026-11-21)

NCCL on 2 and 4 GPUs and smccl with 2 and 4 ranks, each at 8 and 32 channels: eight cases, all in one 4 × B200 container.
- **GPUs:** NCCL used GPUs 0–1 or 0–3; smccl used GPU 0 (cooperative kernel).
- **Rounds:** 3, rotating the order of the four cases each round. The rounds of each case agree within 1%.
- **Settings:** Ring/Simple; all_reduce, all_gather and reduce_scatter; 8 B to 128 MB.
- **Run:** `modal run modal/nccl_perf_modal.py::same_machine`.
- **Output:** `modal/results/same_machine_B200_20261121_135207.txt`.
- **NCCL connections:** every one reports `via P2P/CUMEM`, so NCCL writes to the peer GPU.

The table gives medians of the 3 rounds at 128 MB:
- **busbw:** GB/s per rank.
- **Per SM:** memory traffic per channel, f × busbw ÷ channels (section 4.1).
- **NCCL busbw∞:** NCCL's asymptotic busbw, fitted through the 32 MiB and 128 MiB times (section 4.4, which lists every measured value), and its share of the ~700 GB/s that SM writes reach over NVLink (section 4.2).
- **smccl per GPU:** n × f × busbw.

**Table 51. All eight cases at 128 MiB on one machine**

| Collective | Ranks | Ch | NCCL busbw | smccl busbw | smccl ÷ NCCL | NCCL per SM | smccl per SM | NCCL busbw∞, share of 700 | smccl per GPU |
|---|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | 8 | 174.3 | 173.2 | 0.99 | 87.2 | 86.6 | 177 (25%) | 1.39 TB/s |
| all_reduce | 2 | 32 | 499.4 | 530.6 | **1.06** | 62.4 | 66.3 | 543 (78%) | 4.24 TB/s |
| all_reduce | 4 | 8 | 210.4 | 195.4 | 0.93 | 87.7 | 81.4 | 217 (31%) | 2.61 TB/s |
| all_reduce | 4 | 32 | 556.3 | 445.8 | **0.80** | 57.9 | 46.4 | 627 (90%) | 5.94 TB/s |
| all_gather | 2 | 8 | 125.9 | 130.5 | 1.04 | 78.7 | 81.6 | 129 (18%) | 1.30 TB/s |
| all_gather | 2 | 32 | 392.5 | 409.9 | **1.04** | 61.3 | 64.1 | 435 (62%) | 4.10 TB/s |
| all_gather | 4 | 8 | 167.5 | 163.1 | 0.97 | 76.8 | 74.8 | 174 (25%) | 2.39 TB/s |
| all_gather | 4 | 32 | 483.2 | 401.7 | **0.83** | 55.4 | 46.0 | 554 (79%) | 5.89 TB/s |
| reduce_scatter | 2 | 8 | 151.4 | 151.3 | 1.00 | 94.6 | 94.6 | 155 (22%) | 1.51 TB/s |
| reduce_scatter | 2 | 32 | 374.2 | 451.8 | **1.21** | 58.5 | 70.6 | 408 (58%) | 4.52 TB/s |
| reduce_scatter | 4 | 8 | 214.3 | 198.8 | 0.93 | 98.2 | 91.1 | 222 (32%) | 2.92 TB/s |
| reduce_scatter | 4 | 32 | 476.7 | 407.0 | **0.85** | 54.6 | 46.6 | 540 (77%) | 5.97 TB/s |

Findings:
- **8 channels, 2 ranks: the two libraries match** (0.99–1.04). Both have 16 or fewer CTAs per GPU, where each SM gets nearly its full ~90 GB/s.
- **8 channels, 4 ranks: smccl is 3–7% behind.**
  - smccl's 32 CTAs share one GPU's HBM, where the probe gives 81 GB/s per CTA. smccl moves 75–91 per SM.
  - NCCL has 8 CTAs per GPU and moves 77–98.
  - The sweep of section 3, on separate machines, put this case at 0.95–1.01.
- **32 channels, 2 ranks: smccl leads by 4–21%,** less than in the sweep (15–27%).
  - all_reduce came out at 1.16 in the sweep and in the same-machine check of 2026-11-18, and 1.06 here.
  - Between those runs smccl went from 560–563 to 531 GB/s, and NCCL from 482–485 to 499.
  - So results move by about 5% from machine to machine, although rounds on one machine agree within 1%. A ratio within about 5% of 1 is not a lead.
- **32 channels, 4 ranks: NCCL leads (0.80–0.85).** smccl is at the HBM ceiling, 5.9–6.0 TB/s on its one GPU. NCCL streams at 77–90% of the NVLink ceiling.

Earlier same-machine check (2026-11-18), all_reduce at 32 channels only (`modal/results/same_machine_B200_20261118_133159.txt`):

**Table 52. Earlier same-machine check, all_reduce at 32 channels**

| Case | Busbw, 3 rounds |
|---|---|
| NCCL, 2 GPUs | 480–483 GB/s |
| NCCL, 4 GPUs | 555–558 GB/s |
| smccl, 2 ranks | 560–561 GB/s |
| smccl, 4 ranks | 451 GB/s |

`nvidia-smi topo -m` fails inside Modal containers, so the NVSwitch layout is not recorded. `nvidia-smi nvlink -s` shows 18 links at 53.125 GB/s per GPU in both runs.

### 4.4 Why crossing NVLink lowers busbw

All values in this section come from the one-machine run of section 4.3 (`modal/results/same_machine_B200_20261121_135207.txt`), medians of its 3 rounds, Ring/Simple. Times are in µs and bandwidths in GB/s.

#### Asymptotic busbw (busbw∞)

A call has a fixed cost (launch, filling and draining the ring's pipeline) plus a part that grows with size. busbw∞ is the busbw a call would reach on an endless message, with the fixed cost gone:

```
t(S)      = t₀ + k·S / busbw∞
busbw(S)  = k·S / t(S)  =  busbw∞ / (1 + t₀·busbw∞ / (k·S))
```

- **S:** the size as nccl-tests reports it, in bytes.
- **k:** the bus factor, 2(n−1)/n for all_reduce and (n−1)/n for all_gather and reduce_scatter. k·S is the bytes each rank sends (section 4.1).
- **t₀:** the fixed cost of a call.
- **busbw(S):** the busbw nccl-tests reports at size S. It approaches busbw∞ as S grows.

The fit goes through two sizes, S₁ = 32 MiB and S₂ = 128 MiB, with median times t₁ and t₂:

```
busbw∞ = k·(S₂ − S₁) / (t₂ − t₁)
t₀     = t₁ − k·S₁ / busbw∞
```

Example, NCCL all_reduce with 2 ranks at 32 channels, where k = 1:
- busbw∞ = (134,217,728 − 33,554,432) B ÷ (268.8 − 83.4) µs = 100.7 MB ÷ 185.4 µs = **543 GB/s**.
- t₀ = 83.4 µs − 33.55 MB ÷ 543 GB/s = **21.6 µs**.

Why busbw∞ and not busbw at 128 MiB:
- **Like for like with the probe.** The bounds below come from the probe of section 4.2, which streams 1 GiB, so its fixed cost doesn't matter. busbw∞ removes the collective's fixed cost the same way.
- **128 MiB is not yet asymptotic.** At 128 MiB the fixed cost still keeps busbw 2–13% below busbw∞.

The fit has two limits:
- **Two points only.** At 32 channels, 32 MiB is about 1 MiB per channel, so pipeline effects make the fit approximate.
- **t₀ is a fitted parameter, not a measured time.** It ranges from 7 to 41 µs. The approximation is the same for both libraries.

Measured and fitted values. HBM bw per GPU is the memory traffic at busbw∞ (section 4.1):
- **NCCL:** f × busbw∞. It includes the writes that arrive over NVLink from the previous rank.
- **smccl:** n × f × busbw∞, since every rank is on the one GPU.
- **An upper bound on HBM traffic:** these are bytes the SMs read and write, and reads that hit in L2 never reach HBM.
- **Compare with Table 42:** the probe reaches 6.4–6.6 TB/s with all 148 SMs, and 6.05–6.34 TB/s with 128 CTAs.

**Table 53. Measured times and busbw, and the fitted t₀ and busbw∞**

| Collective | Ranks | Ch | Library | t(32 MiB) | t(128 MiB) | busbw(32 MiB) | busbw(128 MiB) | t₀ | busbw∞ | HBM bw per GPU |
|---|---|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | 8 | NCCL | 202.8 | 769.9 | 165.5 | 174.3 | 13.7 | **177** | 0.71 TB/s |
| all_reduce | 2 | 8 | smccl | 202.4 | 774.7 | 165.8 | 173.2 | 11.6 | **176** | 1.41 TB/s |
| all_reduce | 2 | 32 | NCCL | 83.4 | 268.8 | 402.3 | 499.4 | 21.6 | **543** | 2.17 TB/s |
| all_reduce | 2 | 32 | smccl | 78.3 | 253.0 | 428.6 | 530.6 | 20.1 | **576** | 4.61 TB/s |
| all_reduce | 4 | 8 | NCCL | 259.8 | 956.7 | 193.7 | 210.4 | 27.6 | **217** | 0.72 TB/s |
| all_reduce | 4 | 8 | smccl | 277.8 | 1030.4 | 181.2 | 195.4 | 27.0 | **201** | 2.68 TB/s |
| all_reduce | 4 | 32 | NCCL | 121.1 | 361.9 | 415.6 | 556.3 | 40.8 | **627** | 2.09 TB/s |
| all_reduce | 4 | 32 | smccl | 124.9 | 451.6 | 403.0 | 445.8 | 16.0 | **462** | 6.16 TB/s |
| all_gather | 2 | 8 | NCCL | 141.9 | 533.1 | 118.2 | 125.9 | 11.5 | **129** | 0.64 TB/s |
| all_gather | 2 | 8 | smccl | 137.4 | 514.3 | 122.1 | 130.5 | 11.7 | **134** | 1.34 TB/s |
| all_gather | 2 | 32 | NCCL | 55.3 | 171.0 | 303.2 | 392.5 | 16.8 | **435** | 2.18 TB/s |
| all_gather | 2 | 32 | smccl | 51.8 | 163.7 | 324.1 | 409.9 | 14.5 | **450** | 4.50 TB/s |
| all_gather | 4 | 8 | NCCL | 166.6 | 600.9 | 151.1 | 167.5 | 21.8 | **174** | 0.64 TB/s |
| all_gather | 4 | 8 | smccl | 168.3 | 617.2 | 149.5 | 163.1 | 18.7 | **168** | 2.47 TB/s |
| all_gather | 4 | 32 | NCCL | 72.0 | 208.3 | 349.5 | 483.2 | 26.6 | **554** | 2.03 TB/s |
| all_gather | 4 | 32 | smccl | 67.6 | 250.6 | 372.2 | 401.7 | 6.6 | **413** | 6.05 TB/s |
| reduce_scatter | 2 | 8 | NCCL | 117.7 | 443.3 | 142.6 | 151.4 | 9.1 | **155** | 0.77 TB/s |
| reduce_scatter | 2 | 8 | smccl | 118.1 | 443.5 | 142.1 | 151.3 | 9.6 | **155** | 1.55 TB/s |
| reduce_scatter | 2 | 32 | NCCL | 56.0 | 179.4 | 299.4 | 374.2 | 14.9 | **408** | 2.04 TB/s |
| reduce_scatter | 2 | 32 | smccl | 47.3 | 148.5 | 354.3 | 451.8 | 13.6 | **497** | 4.97 TB/s |
| reduce_scatter | 4 | 8 | NCCL | 129.4 | 469.8 | 194.5 | 214.3 | 15.9 | **222** | 0.81 TB/s |
| reduce_scatter | 4 | 8 | smccl | 139.4 | 506.4 | 180.5 | 198.8 | 17.0 | **206** | 3.02 TB/s |
| reduce_scatter | 4 | 32 | NCCL | 71.4 | 211.2 | 352.4 | 476.7 | 24.8 | **540** | 1.98 TB/s |
| reduce_scatter | 4 | 32 | smccl | 71.3 | 247.4 | 353.1 | 407.0 | 12.6 | **429** | 6.29 TB/s |

#### Bounds

The bound is the busbw∞ a library would reach if its SMs did nothing but stream data through memory as fast as the probe does with the same number of CTAs on the GPU. It leaves out every cost a collective adds on top: flags, fences, waits between steps, and NVLink congestion.

```
bound = C × r(CTAs sharing the GPU's HBM) ÷ f
NCCL:   CTAs = C       (one rank per GPU),  capped at ~700 GB/s (NVLink)
smccl:  CTAs = n × C   (every rank on one GPU)
```

- **C:** channels per rank, so one rank's CTAs.
- **f:** bytes read and written per byte of busbw (section 4.1).
- **r is from unroll 4 (Table 42).** NCCL and smccl run unroll 8 on B200, which moves 95 against 80 GB/s of reads + writes per CTA at 32 CTAs and 85 against 69 at 64 (section 4.2, "Loads, stores and unroll"). So these bounds, and M in Table 57, are too low at 16–96 CTAs and need recomputing.
- **r(k):** what one CTA moves (reads plus writes) when k CTAs stream one GPU's HBM. It is the mean of copy and reduce in Table 42 (section 4.2): r(8) = 91.1, r(16) = 88.1, r(32) = 81.1, r(64) = 69.8, r(128) = 48.4 GB/s.
- **~700 GB/s:** the ring row of Table 43 (section 4.2). NCCL's busbw is exactly the bytes each GPU sends over NVLink, so it can't pass this. smccl crosses no NVLink.
- **Example, all_reduce with 2 ranks at 32 channels:**
  - **NCCL:** 32 × 81.1 ÷ 4 = 648.
  - **smccl:** 32 × 69.8 ÷ 4 = 559.

**Table 54. Bounds, and how close each library gets to its own**

| Collective | Ranks | Ch | f | NCCL r | NCCL bound (set by) | NCCL busbw∞ ÷ bound | smccl r | smccl bound | smccl busbw∞ ÷ bound | smccl ÷ NCCL |
|---|---|---|---|---|---|---|---|---|---|---|
| all_reduce | 2 | 8 | 4.00 | 91.1 | 182 (SM/HBM) | 97% | 88.1 | 176 | 100% | 1.03 |
| all_reduce | 2 | 32 | 4.00 | 81.1 | 648 (SM/HBM) | 84% | 69.8 | 559 | 103% | **1.23** |
| all_reduce | 4 | 8 | 3.33 | 91.1 | 219 (SM/HBM) | 99% | 81.1 | 195 | 103% | 1.04 |
| all_reduce | 4 | 32 | 3.33 | 81.1 | 700 (NVLink) | 90% | 48.4 | 465 | 99% | **1.11** |
| all_gather | 2 | 8 | 5.00 | 91.1 | 146 (SM/HBM) | 88% | 88.1 | 141 | 95% | 1.07 |
| all_gather | 2 | 32 | 5.00 | 81.1 | 519 (SM/HBM) | 84% | 69.8 | 447 | 101% | **1.20** |
| all_gather | 4 | 8 | 3.67 | 91.1 | 199 (SM/HBM) | 87% | 81.1 | 177 | 95% | 1.09 |
| all_gather | 4 | 32 | 3.67 | 81.1 | 700 (NVLink) | 79% | 48.4 | 422 | 98% | **1.23** |
| reduce_scatter | 2 | 8 | 5.00 | 91.1 | 146 (SM/HBM) | 106% | 88.1 | 141 | 110% | 1.04 |
| reduce_scatter | 2 | 32 | 5.00 | 81.1 | 519 (SM/HBM) | 79% | 69.8 | 447 | 111% | **1.41** |
| reduce_scatter | 4 | 8 | 3.67 | 91.1 | 199 (SM/HBM) | 112% | 81.1 | 177 | 116% | 1.04 |
| reduce_scatter | 4 | 32 | 3.67 | 81.1 | 700 (NVLink) | 77% | 48.4 | 422 | 102% | **1.32** |

- **Set by:** which limit gives the NCCL bound. SM/HBM means C × r ÷ f is below 700. NVLink means it is above, so the bound is 700. With 4 ranks at 32 channels, all_gather and reduce_scatter only just pass 700 (706).
- **smccl ÷ NCCL:** smccl's busbw∞ ÷ bound divided by NCCL's. It compares the two libraries on the same row, so the bound's error for that collective cancels. Above 1, smccl gets closer to its bound than NCCL gets to its own.

Findings:
- **The bound is off by up to about 15% depending on the collective, by the same amount for both libraries.**
  - At 8 channels, where NVLink is only 18–32% busy, both libraries land in the same place relative to their bound: all_gather at 87–95%, all_reduce at 97–103%, reduce_scatter at 106–116%.
  - The probe's copy and reduce kernels don't match each collective's mix of reads and writes, and reduce_scatter's reads may partly hit in L2.
  - So read the smccl ÷ NCCL column rather than comparing either library with 100%.
- **8 channels: smccl ÷ NCCL is 1.03–1.09.** NCCL gets 2–8% less of its bound than smccl does: crossing NVLink costs little when the link is lightly used.
- **32 channels: smccl ÷ NCCL is 1.11–1.41.** With the link 58–90% busy, NCCL gets 10–29% less of its bound than smccl does: that is the cost of crossing NVLink.
- **2 ranks, 32 channels:** NCCL's bound (519–648) is above smccl's (447–559), because each NCCL GPU's HBM serves 32 CTAs rather than 64. If crossing NVLink were free NCCL would lead. It costs NCCL 17–29%, which leaves NCCL level with smccl or below it: busbw∞ of 408–543 against 450–576.
- **4 ranks, 32 channels:** smccl's bound falls to 422–465 because 128 CTAs share one GPU's HBM. NCCL's bound is the NVLink cap, and crossing NVLink costs it 10–24%. It still ends above smccl: busbw∞ of 540–627 against 413–462.

#### Why NCCL at 8 channels is far below the probe's NVLink rate

With 8 CTAs the probe writes 377 GB/s to the peer GPU (peer_write copy, Table 43), but NCCL at 8 channels reaches only 129–177 GB/s of busbw with 2 ranks. busbw is exactly what each GPU sends over NVLink, so the two look comparable, but they measure different shares of each SM's traffic:
- **The probe:** half of each CTA's traffic is a write to the peer (f = 2).
- **A collective:** only 1/f of each SM's traffic goes to the next GPU. The rest is local: reading the input and its own connection buffer, and writing the output.

**Table 55. NCCL at 2 ranks and 8 channels, against the probe at 8 CTAs**

| | f | Share of SM traffic over NVLink (1/f) | Traffic per SM (busbw∞ × f ÷ 8) | busbw∞ = NVLink per direction | Share of ~700 GB/s |
|---|---|---|---|---|---|
| probe, peer_write copy | 2 | 50% | 94.3 GB/s | 377 GB/s | 54% |
| all_reduce | 4 | 25% | 88.5 GB/s | 177 GB/s | 25% |
| all_gather | 5 | 20% | 80.6 GB/s | 129 GB/s | 18% |
| reduce_scatter | 5 | 20% | 96.9 GB/s | 155 GB/s | 22% |

- **Same SM rate, different share over NVLink.** Every SM moves about the same 81–97 GB/s. What differs is how much of it crosses NVLink.
- **The SMs are the limit, not the link.** At 8 channels the link is only 18–25% busy.
- **Not specific to NVLink.** smccl, which never crosses NVLink, moves the same per SM: 88.0, 83.8 and 96.9 GB/s (Table 53).
- **Why all_reduce beats the other two:** fusing gives it f = 4 instead of 5 (section 4.1).
- **Why all_gather (129) is below reduce_scatter (155) at the same f = 5:** a stored byte costs the SM about 3× a loaded one, and all_gather makes more stores. The rate depends on the two counts, not on their sum f:

```
busbw at C channels  =  C ÷ (loads/L + stores/S)      loads, stores: per byte sent (Table 38)
```

L and S are the SM's costs for a loaded and a stored byte, fitted to NCCL's unroll 8 at 8 CTAs, the CTA count of the table (GB/s per SM): **L = 195, S = 64.2.**
- **Fit:** from the local path at 8 CTAs and unroll 8 (Table 44): one CTA copies 48.3 GB/s and reduces 38.7.

  ```
  copy:    1/48.3 = 1/L + 1/S
  reduce:  1/38.7 = 2/L + 1/S     →  1/L = 1/38.7 − 1/48.3  →  L = 195,  S = 64.2
  ```

  One CTA gives nearly the same: L = 193, S = 64.6.

- **S** matches stores alone, 62.8 GB/s at every unroll (Table 50): a throughput limit, how fast the SM's store path drains.
- **L is not a load rate anyone measured.** Loads alone are limited by latency instead: loads in flight ÷ round trip, 96.7 GB/s per CTA at unroll 8 and 8 CTAs (Table 49).
  - **L is about twice that, in the same units.** In a copy, about half of each load's wait is hidden behind the stores, so a loaded byte adds only about a third of a stored byte's cost.
  - **Using 96.7 as L** would charge loads their full wait: the serial model. It predicts 38.1 GB/s copied per CTA against 48.3 measured, and 152 against 178 for NCCL's all_reduce with 2 ranks.
  - **The factor of 2 holds at unroll 8 only:** at unroll 4 and 16 it misses the copy by about 10%.
- **Both limits apply,** and the larger cost wins:

  ```
  time per byte = max( loads / (load rate at unroll 8: 96.7 GB/s per SM),   loads/L + stores/S )
  ```

  The table gives the latency limit for each row, at NCCL's unroll 8. It is above the prediction in every row, so the throughput term sets the rate.
- **Unroll:** every row runs at 8 × 16 B per thread.
  - **Probe:** `unroll=8`.
  - **NCCL and smccl:** NCCL's `COLL_UNROLL`, which is 8 on sm_100. smccl compiles NCCL's device code, so it uses the same.
  - **L and S** are fitted from the probe at unroll 8 and 8 CTAs.

**Table 56. Rate at 8 CTAs per GPU, from loads and stores per byte sent (GB/s; everything at unroll 8; NCCL and smccl busbw∞, Table 47)**

| Case | Ranks | Unroll (loads per thread) | Loads per byte sent | Stores per byte sent | Load latency limit, u8 | Predicted, C ÷ (loads/L + stores/S) | Measured | Measured ÷ predicted | smccl measured | smccl ÷ predicted |
|---|---|---|---|---|---|---|---|---|---|---|
| probe peer_write copy | – | 8 (`unroll=8`) | 1 | 1 | 774 | 386 | **386** | 100% | – | – |
| probe ring copy | – | 8 (`unroll=8`) | 1 | 1 | 774 | 386 | **386** | 100% | – | – |
| probe peer_write reduce | – | 8 (`unroll=8`) | 2 | 1 | 387 | 310 | **309** | 100% | – | – |
| NCCL all_reduce | 2 | 8 (`COLL_UNROLL`, sm_100) | 2 | 2 | 387 | 193 | **178** | 92% | 176 | 91% |
| NCCL all_gather | 2 | 8 (`COLL_UNROLL`, sm_100) | 2 | 3 | 387 | 140 | **129** | 92% | 134 | 95% |
| NCCL reduce_scatter | 2 | 8 (`COLL_UNROLL`, sm_100) | 3 | 2 | 258 | 172 | **155** | 90% | 155 | 90% |
| NCCL all_reduce | 4 | 8 (`COLL_UNROLL`, sm_100) | 1.67 | 1.67 | 464 | 232 | **217** | 94% | 201 | 87% |
| NCCL all_gather | 4 | 8 (`COLL_UNROLL`, sm_100) | 1.33 | 2.33 | 580 | 185 | **174** | 94% | 168 | 91% |
| NCCL reduce_scatter | 4 | 8 (`COLL_UNROLL`, sm_100) | 2.33 | 1.33 | 332 | 244 | **222** | 91% | 206 | 84% |

- **The fit predicts the probe.** It was fitted on one local CTA, yet it predicts the probe's peer and ring copies, and its peer reduce, at 8 CTAs over NVLink within 1%.
- **NCCL reaches 90–94% of the prediction** in all six cases. smccl reaches 90–95% with 2 ranks, and 84–91% with 4, when its 32 CTAs start to share one GPU's HBM.
- **The spread between collectives is the store count.** With 2 ranks, all_gather makes 3 stores per byte sent and reduce_scatter 2. The same order appears in smccl.
- **The remaining 6–10%** is the same for every NCCL collective. That fits a protocol cost per step (flags, fences, waits between steps) rather than the data path; this is an inference.

#### Serial or overlapped?

Two ways to combine the memory and NVLink limits, per byte sent:

```
serial (no overlap):   1/busbw = f/M + 1/NVLink
full overlap:            busbw = min(M/f, NVLink)       (the bound above)
```

- **f:** accesses per byte sent (section 4.1). One of them is the store that crosses NVLink; that store's arrival in the receiving GPU's HBM is the same byte, not another access.
- **M:** what the CTAs can move, counting both loads and stores.
  - **Probe peer_write: CTAs × r(1),** the rate of one CTA alone: 93.7 GB/s for copy (f = 2) and 91.8 for reduce (f = 3), from Table 42.
    - A one-way peer write reads only the sender's HBM and writes only the receiver's, so the CTAs never share one HBM for both. Each GPU's HBM carries 1 byte per byte sent, far below its capacity.
    - Only the SMs' own limit applies, and it still counts both the load and the store: one CTA moves 93.7 GB/s locally and 93.8 to the peer.
  - **NCCL: C × r(C),** the local rate with C CTAs sharing one HBM (the mean of copy and reduce, as in "Bounds"). In a ring each GPU's HBM carries its own reads and the writes arriving from the previous GPU, so reads and writes do share it.
- **NVLink:** 715 GB/s one way for the probe's peer_write, 700 GB/s in a ring for NCCL (Table 43).
- **Serial** assumes each byte finishes its memory accesses before it crosses NVLink, with nothing else in flight.
- **Full overlap** assumes HBM and NVLink work at the same time, so the slower one alone sets the rate. This is overlap between resources. Within each thread the load and the store still run in order ("What overlaps, and what does not").
- **Measured:** bytes over NVLink per direction per GPU. For the probe's peer_write that is its NVLink column (Table 43). For NCCL it is busbw∞ (Table 53), which equals what each GPU sends over NVLink.
- **"Where measured sits":** 0% at the serial prediction, 100% at full overlap.
- **Probe peer_write:** one local read and one store to the peer, with no ring, steps or flags. It is the simplest case of what NCCL does on each send. Its rows are listed by CTA count, with NCCL at the same CTAs per GPU (8 and 32 channels).

**Table 57. The probe's peer_write and NCCL against the serial and full-overlap models (GB/s over NVLink)**

| Case | Ranks | CTAs per GPU | f | M | NVLink | Serial | Measured | Full overlap | Where measured sits |
|---|---|---|---|---|---|---|---|---|---|
| probe peer_write copy | – | 1 | 2.00 | 94 | 715 | 44 | **47** | 47 | 102% |
| probe peer_write reduce | – | 1 | 3.00 | 92 | 715 | 29 | **31** | 31 | 101% |
| probe peer_write copy | – | 2 | 2.00 | 187 | 715 | 83 | **94** | 94 | 102% |
| probe peer_write reduce | – | 2 | 3.00 | 184 | 715 | 56 | **61** | 61 | 101% |
| probe peer_write copy | – | 4 | 2.00 | 375 | 715 | 148 | **188** | 187 | 101% |
| probe peer_write reduce | – | 4 | 3.00 | 367 | 715 | 104 | **123** | 122 | 104% |
| probe peer_write copy | – | 8 | 2.00 | 750 | 715 | 246 | **377** | 375 | 102% |
| probe peer_write reduce | – | 8 | 3.00 | 734 | 715 | 182 | **247** | 245 | 104% |
| NCCL all_reduce | 2 | 8 | 4.00 | 729 | 700 | 145 | **177** | 182 | 87% |
| NCCL all_reduce | 4 | 8 | 3.33 | 729 | 700 | 167 | **217** | 219 | 96% |
| NCCL all_gather | 2 | 8 | 5.00 | 729 | 700 | 121 | **129** | 146 | 32% |
| NCCL all_gather | 4 | 8 | 3.67 | 729 | 700 | 155 | **174** | 199 | 43% |
| NCCL reduce_scatter | 2 | 8 | 5.00 | 729 | 700 | 121 | **155** | 146 | above both (135%) |
| NCCL reduce_scatter | 4 | 8 | 3.67 | 729 | 700 | 155 | **222** | 199 | above both (152%) |
| probe peer_write copy | – | 16 | 2.00 | 1,499 | 715 | 366 | **707** | 715 | 98% |
| probe peer_write reduce | – | 16 | 3.00 | 1,468 | 715 | 291 | **493** | 489 | 102% |
| probe peer_write copy | – | 24 | 2.00 | 2,249 | 715 | 437 | **594** | 715 | 57% |
| probe peer_write reduce | – | 24 | 3.00 | 2,202 | 715 | 362 | **624** | 715 | 74% |
| probe peer_write copy | – | 32 | 2.00 | 2,998 | 715 | 484 | **680** | 715 | 85% |
| probe peer_write reduce | – | 32 | 3.00 | 2,936 | 715 | 413 | **618** | 715 | 68% |
| NCCL all_reduce | 2 | 32 | 4.00 | 2,594 | 700 | 337 | **543** | 648 | 66% |
| NCCL all_reduce | 4 | 32 | 3.33 | 2,594 | 700 | 369 | **627** | 700 | 78% |
| NCCL all_gather | 2 | 32 | 5.00 | 2,594 | 700 | 298 | **435** | 519 | 62% |
| NCCL all_gather | 4 | 32 | 3.67 | 2,594 | 700 | 352 | **554** | 700 | 58% |
| NCCL reduce_scatter | 2 | 32 | 5.00 | 2,594 | 700 | 298 | **408** | 519 | 50% |
| NCCL reduce_scatter | 4 | 32 | 3.67 | 2,594 | 700 | 352 | **540** | 700 | 54% |
| probe peer_write copy | – | 48 | 2.00 | 4,498 | 715 | 543 | **706** | 715 | 94% |
| probe peer_write reduce | – | 48 | 3.00 | 4,404 | 715 | 481 | **702** | 715 | 95% |
| probe peer_write copy | – | 64 | 2.00 | 5,997 | 715 | 577 | **714** | 715 | 99% |
| probe peer_write reduce | – | 64 | 3.00 | 5,873 | 715 | 524 | **709** | 715 | 97% |
| probe peer_write copy | – | 96 | 2.00 | 8,995 | 715 | 617 | **701** | 715 | 86% |
| probe peer_write reduce | – | 96 | 3.00 | 8,809 | 715 | 575 | **699** | 715 | 89% |
| probe peer_write copy | – | 128 | 2.00 | 11,994 | 715 | 639 | **715** | 715 | 100% |
| probe peer_write reduce | – | 128 | 3.00 | 11,745 | 715 | 605 | **712** | 715 | 98% |
| probe peer_write copy | – | 148 | 2.00 | 13,868 | 715 | 648 | **716** | 715 | 101% |
| probe peer_write reduce | – | 148 | 3.00 | 13,580 | 715 | 617 | **713** | 715 | 98% |

Findings:
- **The pure peer write is fully overlapped,** and the full-overlap model predicts it:
  - **1–16 CTAs:** measured is within 1% of the prediction (100–101%). The SMs set the rate (46.9 GB/s per CTA for copy, 30.6 for reduce).
  - **16 CTAs:** copy fills the link.
  - **48 or more CTAs:** measured is within 2% of the link's 715 GB/s.

  HBM reads, NVLink transfers and the writes into the receiver's HBM run at the same time on different bytes.
- **The peer write dips at 24–32 CTAs:** measured is only 83–95% of the prediction. Copy reaches 594–680 GB/s and reduce 618–624, against 699–716 with 48 or more CTAs. This is the dip noted under Table 43. It came back in all three rounds of the 2026-11-22 run, at 24 CTAs (section 4.2); its cause is not known.
- **NCCL beats the serial prediction everywhere.** With 4 ranks at 32 channels it reaches 1.5–1.7× it, so HBM and NVLink overlap in NCCL too.
- **NCCL, 8 channels:** all_reduce sits 87–96% of the way to full overlap; the probe's peer write at 8 CTAs sits at 102–104%. all_gather sits lower and reduce_scatter goes above both, which is the per-collective error of r (Table 54), not serialization.
- **NCCL, 32 channels:** 50–78% of the way. That is the 10–29% shortfall found under "Bounds". The pure peer write with the same 32 CTAs sits at 68–85%.
- **Part of NCCL's 32-channel shortfall may be the hardware's.** NCCL at 32 channels runs 32 CTAs per GPU, inside the peer write's dip. NCCL's shortfall is larger than the probe's, so its protocol probably adds the rest. Repeating the probe, and running NCCL at 16, 24 and 48 channels, would separate the two.

#### What overlaps, and what does not

Three rules, used in Table 57:
- **Separate resources overlap.** HBM, NVLink and the receiver's HBM work at the same time on different bytes, so the slowest sets the rate: `min(M/f, NVLink)`. The probe's peer write matches this within 1–2% outside 24–32 CTAs (Table 57).
- **Traffic through one resource shares its capacity, so bytes add.**
  - **HBM reads and writes:** with all 148 SMs, copy (1 read : 1 write) reaches 6.37 TB/s and reduce (2 : 1) 6.60 TB/s, almost the same total.
  - **Why HBM shares:** its data lines carry one direction at a time. Separate read and write capacities would give totals far apart.
  - **One SM's loads and stores:** they share the SM too. One CTA copies 48.4 GB/s and reduces 38.7, well below the 62.8 that independent paths would allow ("Loads, stores and unroll", section 4.2).
- **Within each thread, the code puts the load and the store in order. Reads and writes overlap only across warps (16 per CTA). Hence they are serialized within one warp. This is also how NCCL's threads work (`reduceCopyPacks` in `common_kernel.h`).**
  - Each thread loads 4 × 16 bytes, then stores those 4. Each store waits for its own load, because it needs the data, and the next group's loads wait until these stores are issued.
  - **The first wait is unavoidable:** no copy can store a byte before loading it.
  - **The second is this loop's choice:** pipelined or warp-specialized code would load the next group while storing this one.
  - **Stores are posted,** so a store to the peer costs the thread no more than a local one.
  - **Taking turns is not what costs the time; sharing is.** Double buffering and warp specialization both overlap load and store, and neither is faster (section 4.2). The store's cost is the SM's store drain (63 GB/s per SM), which the loads share.

**Effect on f: count it per resource.** f counts bytes per byte sent on each resource. On HBM and NVLink that count is what they carry. On the SM, loads and stores cost different amounts (a store about 3× a load), so the SM's rate comes from the two counts separately (Table 56), not from their sum.

**Table 58. f per resource, per byte sent**

| Case | Sender's SM (loads + stores) | HBM, per GPU | NVLink | M in Table 57 |
|---|---|---|---|---|
| probe peer_write copy (one way) | 2 | 1 on sender (read), 1 on receiver (write) | 1 | CTAs × r(1) |
| probe peer_write reduce (one way) | 3 | 2 on sender, 1 on receiver | 1 | CTAs × r(1) |
| probe ring copy | 2 | 2 (own read + incoming write) | 1 | CTAs × r(CTAs) |
| NCCL ring, all_reduce, 2 ranks | 4 | 4 | 1 | C × r(C) |

- **One way:** reads and writes land on different GPUs, so each HBM carries at most 2 bytes per byte sent and is never near its limit. Only the SM's f matters, and M comes from one CTA alone, r(1).
- **Ring:** the write leaving for the next GPU is replaced by the one arriving from the previous GPU, so each GPU's HBM carries the same f as its SMs. The C CTAs share their HBM with those incoming writes, so M comes from r(C).
- **The probe agrees:** its ring copy is slightly below the one-way peer write at every CTA count (363 against 377 GB/s at 8 CTAs, 702 against 716 at 148; Table 43).
- **The loop doesn't change the counts:** NCCL-style, double-buffered and warp-specialized copies all make one load and one store per byte copied. Only the time each costs the SM differs, and the measurements show NCCL's loop is as fast as the others.

**What limits one CTA:** loads are limited by their round trip (bytes in flight), and stores by the SM's drain rate. In a copy they share the SM. With NCCL's unroll 8, one CTA copies 48.4 GB/s (section 4.2, "Loads, stores and unroll").

**Warp specialization doesn't help NCCL-style copies on B200.** Measured, it is 2.3× slower, because each role gets half the warps (section 4.2). It would not raise the HBM or NVLink ceilings either. NCCL's Simple protocol doesn't use it: `prims_simple.h` gives single threads only the flag work, and there is no TMA. This document models NCCL-style code.

#### How crossing NVLink costs NCCL this

1. **Not the time each store takes.** At 8 channels the cost is only 2–8%. In the probe, one CTA writes to a peer GPU at 94 GB/s, the same as locally. Stores are posted: the SM does not wait for them to arrive.
2. **The link is busy.** busbw is exactly the bytes each GPU writes over NVLink per second. NCCL's busbw∞ is 58–90% of the ~700 GB/s that SM writes reach at 32 channels, against 18–32% at 8 channels.
3. **A busy link stalls the whole SM, not just its NVLink traffic.** In the Simple protocol the same warps load a slice, store it to the next rank's buffer (over NVLink) and to local buffers, then fence and post a flag. When the link is busy, stores to the peer fill the SM's slots for outstanding stores, and its local loads and stores wait too. So only 1/f of the traffic is remote (20–30%), but it throttles all of it.
4. **The ring sends in bursts, and 24–32 writers lose throughput.** Each channel sends a slice, posts a flag and waits for its neighbour's. Channels tend to send together, so the link sees peaks above its average. The probe shows that even steady writes from 24–32 CTAs get less than with 48 or more (594–680 GB/s for copy against 701–716; Table 57). NCCL's 32 channels sit in that range.
5. **Flags cross NVLink too.** Each step's "data ready" and "buffer free" flags travel between GPUs instead of through one GPU's L2. With 8 steps in flight per connection this mostly overlaps, so it is probably a minor part.

Items 1 and 2 are measured. Items 3–5 are a mechanism that fits the data but is not measured. Two measurements would test it:
- NVLink throughput counters (`nvidia-smi nvlink` or DCGM) sampled during the collective, to show the bursts.
- Nsight Compute stall reasons for NCCL's kernel at 8 and 32 channels, to show stores waiting.

## 5. nccl-tests: NCCL on 8 GPUs against smccl with 8 ranks on 1 GPU (2026-11-27)

NVIDIA's nccl-tests (826b3e6), unchanged, on one NVL8 node of 8 B200s with NCCL, and on one B200 with smccl's NCCL API layer (`libsmccl_nccl.so`), 8 ranks. Run with `modal run modal/nccl_tests_modal.py --max-bytes 512M`; full output in `bench/results/nccl-tests-b200/nccl_tests_B200_20261127-191103.txt`.

**Table 59. Setup: nccl-tests, NCCL and smccl**

| | NCCL | smccl |
|---|---|---|
| Benchmark | nccl-tests 826b3e6, built with the same flags | the same |
| Library | NCCL 2.32.3 (nvidia-nccl-cu13 wheel) | `libsmccl_nccl.so` as `libnccl.so`: NCCL 2.32.3 device code |
| GPUs | 8 × B200, 1 node (NVL8) | 1 × B200 |
| Ranks | 1 process per GPU | 1 process per rank, all on device 0 (`NCCL_TESTS_DEVICE=0`), under MPS (`SMCCL_PROCS=1`) |
| Launch | nccl-tests' launcher-free mode: `NCCL_COMM_ID`, `NCCL_TESTS_COMM_RANK` / `NCCL_TESTS_COMM_NRANKS`, `-t 1 -g 1` | the same |
| Arguments | `-b 8 -e 512M -f 4 -w 5 -n 20 -d float -R 0 -c 1` | the same |
| Ring | NCCL reported each channel as the ring 0 1 2 3 4 5 6 7 | ring 0..7 |

- **Fixed on both sides,** as in section 1: algorithm (`NCCL_ALGO`), protocol (`NCCL_PROTO`) and channels per rank (`NCCL_MIN_CTAS` = `NCCL_MAX_CTAS` = `NCCL_MIN_NCHANNELS` = `NCCL_MAX_NCHANNELS` for NCCL, `SMCCL_NCHANNELS` for smccl); NVLink SHARP off.
- **No buffer registration** (`-R 0`), so NCCL runs neither its symmetric nor its copy-engine kernels.
- **Every result checked** (`-c 1`): 0 wrong values in all 36 runs on each side (5 collectives; Ring, plus Tree for all_reduce; Simple, LL, LL128; 4 and 16 channels per rank).
- **Different by construction:** each NCCL rank has a B200 of its own (148 SMs, its own HBM, NVLink to the others); smccl's 8 ranks share one B200's SMs and HBM, with every connector in that HBM.
- **The machine:** NCCL unpinned (its tuner, NVLS allowed) at 8 GB gives all_reduce 830, all_gather 662, reduce_scatter 686 GB/s busbw, against NVIDIA's published 846, 710, 689 for B200 NVL8 (NCCL's `docs/perf/v2.32.3-1.md`).
- **Times** are nccl-tests' out-of-place times: the mean over 20 calls on rank 0 (nccl-tests reports rank 0's time, not the slowest rank's as in section 1).

**Table 60. nccl-tests, 8 ranks: NCCL on 8 B200s against smccl on 1 B200**

| collective | algo/proto | channels | 8 KB time, NCCL / smccl (µs) | 128 KB time, NCCL / smccl (µs) | 512 MB busbw, NCCL / smccl (GB/s) | smccl / NCCL |
|---|---|---|---|---|---|---|
| all_reduce | Ring/Simple | 4 | 76.3 / 111.4 | 95.5 / 134.4 | 113.6 / 108.0 | 0.95 |
| all_reduce | Ring/Simple | 16 | 80.2 / 113.9 | 113.5 / 136.6 | 442.0 / 260.3 | 0.59 |
| all_reduce | Ring/LL | 4 | 29.5 / 66.5 | 31.2 / 72.4 | 22.9 / 19.6 | 0.85 |
| all_reduce | Ring/LL | 16 | 30.4 / 64.5 | 31.4 / 103.8 | 91.0 / 62.8 | 0.69 |
| all_reduce | Ring/LL128 | 4 | 46.7 / 78.1 | 50.6 / 86.2 | 71.7 / 63.5 | 0.89 |
| all_reduce | Ring/LL128 | 16 | 47.1 / 76.7 | 50.6 / 83.5 | 264.0 / 165.0 | 0.62 |
| all_reduce | Tree/Simple | 4 | 77.2 / 92.0 | 99.7 / 107.2 | 102.0 / 87.0 | 0.85 |
| all_reduce | Tree/Simple | 16 | 76.2 / 93.0 | 94.8 / 104.9 | 361.6 / 225.8 | 0.62 |
| all_reduce | Tree/LL | 4 | 29.4 / 58.0 | 38.8 / 78.1 | 22.4 / 18.7 | 0.83 |
| all_reduce | Tree/LL | 16 | 29.4 / 57.8 | 35.4 / 60.9 | 88.4 / 51.0 | 0.58 |
| all_reduce | Tree/LL128 | 4 | 41.2 / 67.4 | 49.7 / 73.6 | 52.4 / 53.8 | 1.03 |
| all_reduce | Tree/LL128 | 16 | 41.1 / 69.7 | 47.1 / 69.5 | 169.6 / 138.5 | 0.82 |
| all_gather | Ring/Simple | 4 | 45.0 / 84.2 | 55.3 / 96.1 | 94.9 / 90.0 | 0.95 |
| all_gather | Ring/Simple | 16 | 44.7 / 84.3 | 55.1 / 96.3 | 365.9 / 240.9 | 0.66 |
| all_gather | Ring/LL | 4 | 19.3 / 59.0 | 21.1 / 70.3 | 24.3 / 20.4 | 0.84 |
| all_gather | Ring/LL | 16 | 19.9 / 57.0 | 21.4 / 57.3 | 96.6 / 64.3 | 0.67 |
| all_gather | Ring/LL128 | 4 | 27.5 / 66.4 | 29.9 / 68.0 | 76.7 / 70.4 | 0.92 |
| all_gather | Ring/LL128 | 16 | 28.0 / 65.7 | 30.1 / 69.5 | 299.7 / 166.8 | 0.56 |
| reduce_scatter | Ring/Simple | 4 | 43.7 / 83.2 | 56.5 / 98.4 | 125.4 / 116.4 | 0.93 |
| reduce_scatter | Ring/Simple | 16 | 43.9 / 86.4 | 56.4 / 98.9 | 482.4 / 254.9 | 0.53 |
| reduce_scatter | Ring/LL | 4 | 19.5 / 56.7 | 21.1 / 75.3 | 17.6 / 14.5 | 0.82 |
| reduce_scatter | Ring/LL | 16 | 19.0 / 60.3 | 22.0 / 61.2 | 69.7 / 46.7 | 0.67 |
| reduce_scatter | Ring/LL128 | 4 | 32.0 / 73.0 | 34.4 / 70.6 | 71.4 / 66.0 | 0.92 |
| reduce_scatter | Ring/LL128 | 16 | 32.3 / 69.0 | 34.1 / 69.8 | 259.0 / 187.5 | 0.72 |
| broadcast | Ring/Simple | 4 | 15.4 / 43.8 | 21.0 / 46.5 | 97.6 / 96.2 | 0.99 |
| broadcast | Ring/Simple | 16 | 14.8 / 42.5 | 21.0 / 45.3 | 377.5 / 268.8 | 0.71 |
| broadcast | Ring/LL | 4 | 12.5 / 42.8 | 14.8 / 44.0 | 23.4 / 19.5 | 0.84 |
| broadcast | Ring/LL | 16 | 12.3 / 41.4 | 13.0 / 43.4 | 93.7 / 72.7 | 0.78 |
| broadcast | Ring/LL128 | 4 | 18.2 / 44.9 | 19.1 / 46.2 | 82.4 / 72.3 | 0.88 |
| broadcast | Ring/LL128 | 16 | 17.4 / 42.8 | 19.6 / 42.7 | 293.2 / 159.7 | 0.54 |
| reduce | Ring/Simple | 4 | 14.1 / 44.3 | 20.0 / 46.4 | 132.9 / 129.6 | 0.98 |
| reduce | Ring/Simple | 16 | 14.3 / 45.3 | 19.6 / 45.9 | 508.1 / 292.1 | 0.57 |
| reduce | Ring/LL | 4 | 14.2 / 42.5 | 16.5 / 44.7 | 18.9 / 15.8 | 0.83 |
| reduce | Ring/LL | 16 | 14.2 / 41.2 | 12.4 / 43.2 | 75.1 / 50.4 | 0.67 |
| reduce | Ring/LL128 | 4 | 16.9 / 42.3 | 19.5 / 43.9 | 75.9 / 66.0 | 0.87 |
| reduce | Ring/LL128 | 16 | 17.1 / 43.6 | 19.0 / 44.6 | 274.1 / 164.1 | 0.60 |

### Findings

- **At 4 channels per rank, smccl's bandwidth is close to NCCL's:** 0.82–1.03× NCCL's 512 MB busbw across all 18 cases. With 32 CTAs on the GPU, one GPU's HBM is not yet the limit, so each channel moves data about as fast as one of NCCL's.
- **At 16 channels per rank, smccl reaches 0.53–0.82×.** Simple flattens at 255–292 GB/s busbw for smccl, while NCCL reaches 362–508 GB/s: 128 CTAs move all eight ranks' connector traffic through one HBM, where NCCL has eight HBMs (section 4.1's memory-traffic model). The protocols lose about equally (Simple 0.53–0.71×, LL 0.58–0.78×, LL128 0.54–0.82×).
- **smccl adds a near-constant 25–45 µs per call at small sizes:** for example broadcast 15 against 44 µs, all_reduce Ring/LL 30 against 65 µs. It does not depend on size, channels or protocol, so it is not the kernels. It matches the process-per-rank mode's host rendezvous before every collective (section 2.6), plus MPS client scheduling. Moving that per-call agreement onto the GPU would remove most of it.
- **Not compared:** NCCL's default kernels (symmetric, copy-engine, NVLS), which smccl does not implement. The unpinned 8 GB numbers above are NCCL's best for reference.

## 6. Point-to-point and pipeline parallelism (2026-12-09 to 12-14)

smccl runs NCCL's own point-to-point kernel (`sendrecv.h`, vendored verbatim) and schedules transfers as NCCL does on one node: a rank's send to r + d and its receive from r - d share one work item, with the parts on consecutive p2p channels from the round's base.

**Entry points**

- `smcclSendRecv`: the transfers of every rank in one cooperative launch.
- `smcclSendRecvRank`: one rank's part, for a process per rank. The connections are made in the shared connection memory when the communicator is created.
- `ncclSend`, `ncclRecv`, `ncclAlltoAll`, `ncclGather` and `ncclScatter` in the NCCL API layer.

### 6.1 Bandwidth

`examples/nccl_perf.cu`, the same source on both libraries. The full sweep is in `modal/results/nccl_perf_p2p_B200_20261210_001940.txt`.

**Table 61. Point-to-point, nccl_perf (same source): time (µs) and bus bandwidth (GB/s); smccl at 8 channels on one B200, NCCL on n B200s**

| operation | ranks | size | smccl µs | NCCL µs | smccl GB/s | NCCL GB/s |
|---|---|---|---|---|---|---|
| sendrecv | 2 | 8 B | 18.4 | 10.9 | 0.0 | 0.0 |
| sendrecv | 2 | 2 MB | 26.8 | 23.7 | 78.3 | 88.3 |
| sendrecv | 2 | 128 MB | 814.2 | 416.7 | 164.8 | 322.1 |
| sendrecv | 4 | 8 B | 30.1 | 10.1 | 0.0 | 0.0 |
| sendrecv | 4 | 2 MB | 27.0 | 30.9 | 77.8 | 67.8 |
| sendrecv | 4 | 128 MB | 849.2 | 803.1 | 158.1 | 167.1 |
| sendrecv | 8 | 8 B | 57.0 | 40.3 | 0.0 | 0.0 |
| sendrecv | 8 | 2 MB | 51.2 | 41.9 | 41.0 | 50.1 |
| sendrecv | 8 | 128 MB | 990.0 | 803.6 | 135.6 | 167.0 |
| alltoall | 2 | 8 B | 20.0 | 8.9 | 0.0 | 0.0 |
| alltoall | 2 | 2 MB | 21.4 | 21.2 | 48.9 | 49.4 |
| alltoall | 2 | 128 MB | 612.8 | 228.4 | 109.5 | 293.8 |
| alltoall | 4 | 2 MB | 37.7 | 22.1 | 41.7 | 71.2 |
| alltoall | 4 | 128 MB | 713.8 | 232.2 | 141.0 | 433.6 |
| alltoall | 8 | 2 MB | 99.7 | 22.6 | 18.4 | 81.3 |
| alltoall | 8 | 128 MB | 872.9 | 240.1 | 134.5 | 489.2 |

As for collectives, smccl matches NCCL where one GPU's memory can carry the traffic, and falls behind where NCCL spreads the traffic over the links of several GPUs:

- **sendrecv, 4 ranks:** 158 against 167 GB/s at 128 MB.
- **sendrecv, 2 ranks:** 165 against 322 GB/s at 128 MB.
- **alltoall:** 110-141 against 294-489 GB/s at 128 MB.
- **Small messages:** 18-57 µs against 9-40 µs.

### 6.2 Pipeline-parallel training: bit-identical to real NCCL

`bench/pp_bench.py` runs a pipeline-parallel GPT (`smccl/pp.py`) with Megatron's 1F1B schedule or its interleaved 1F1B with 2 model chunks per rank. The model has 16 layers, d 1024, 16 heads, sequence 512 and batch 16, in fp32 with TF32 off and PyTorch's deterministic algorithms. Every rank runs the same rounds of the schedule in every mode, so all runs compute in the same order.

**Table 62. Pipeline-parallel GPT, compared with real NCCL on 2, 4 and 8 B200s**

| schedule | ranks | microbatches | cooperative | green contexts | process per rank (100 % of the SMs) |
|---|---|---|---|---|---|
| 1F1B | 2, 4, 8 | 8, 16 | bit-identical | bit-identical | bit-identical |
| interleaved 1F1B (2 chunks) | 2, 4, 8 | 8, 16 | bit-identical | bit-identical | bit-identical |

- **What is compared:** the exact loss of the first step, and a SHA-256 hash of the bytes of each rank's gradients. `bench/results/pp_digests_b200.json` has them for all 12 configurations.
- **Deterministic algorithms are needed.** Without them, PyTorch's backward through attention gave different gradient bits from run to run at this size, even on one GPU.
- **The bits are checked with 100 % of the SMs per process.** With a smaller share (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), cuBLAS chooses other kernels, and the bits can change.
- **Data:** the batch comes from `bench/pp_data.txt`. Another text gives other digests, so the file must not change.

### 6.3 Pipeline-parallel inference without a framework

`bench/pp_infer.cu` runs GPT transformer blocks forward only: pre-LayerNorm, causal multi-head attention and a GELU MLP, in fp32 without TF32. It is written with cuBLAS and small kernels that use no atomics, without PyTorch. Weights and input come from a hash of (block, tensor, index), so each rank makes the weights of its blocks identically. Rank s holds blocks [s L / n, (s + 1) L / n). For each microbatch, it receives its input from rank s - 1 (`ncclRecv`), runs its blocks and sends the result to rank s + 1 (`ncclSend`). The same source builds against real NCCL and against smccl's NCCL API.

**Table 63. Output of 16 GPT blocks (d 1024, sequence 512, batch 16), compared with one rank that runs every block**

| ranks | microbatches | real NCCL | smccl, green contexts | smccl, process per rank (100 % of the SMs) |
|---|---|---|---|---|
| 2, 4, 8 | 8, 16 | bit-identical | bit-identical | bit-identical |

The hashes of the outputs are in `bench/results/pp_digests_b200.json`. In cooperative mode every rank must join each NCCL API call, so this program needs green contexts or a process per rank.

### 6.4 What runs at the same time

| mode | transfers | compute, training (`pp_bench.py`) | compute, inference (`pp_infer`) |
|---|---|---|---|
| cooperative | all ranks at the same time, one kernel | one rank after another | not possible (every rank must join each call) |
| green contexts | ranks at the same time, one kernel each | one rank after another | ranks can overlap |
| a process per rank (MPS) | ranks at the same time, one kernel each | ranks can overlap | ranks can overlap |

With green contexts, only the transfers run in them. The compute uses the whole GPU.

A program that uses green contexts without smccl's launcher must not make blocking CUDA calls (`cudaMemcpy`, `cudaFree`, ...) in one rank while other ranks launch a collective. Such a call can wait for a kernel that itself waits for a rank not yet launched. The launcher's versions of these calls wait until the launches are done.

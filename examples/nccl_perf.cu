// Collective performance, in the style of nccl-tests, written as plain NCCL
// application code. The same source runs with NCCL (one process per GPU) and
// with smccl (build/nccl_perf, one thread per rank on one GPU).
//
// Inputs from the launcher, as in the nccl_notes.md example:
//   RANK, WORLD_SIZE, LOCAL_RANK, LOCAL_WORLD_SIZE   (NCCL_COMM_ID for NCCL)
// Benchmark settings (optional):
//   PERF_COLLS      comma list of all_reduce, all_gather, reduce_scatter, broadcast,
//                   sendrecv, alltoall (default all_reduce,all_gather,reduce_scatter)
//   PERF_COMM       comm (all ranks, default), node (split by node) or
//                   local_rank (split by localRank)
//   PERF_MIN_BYTES  default 8;  PERF_MAX_BYTES  default 128 MiB (x4 per step)
//   PERF_WARMUP     default 5;  PERF_ITERS      default 20
//
// Size is nccl-tests' "size": bytes per rank for all_reduce, broadcast and
// sendrecv, the whole receive buffer for all_gather, the whole send buffer
// for reduce_scatter and alltoall. sendrecv: every rank sends to rank + 1 and
// receives from rank - 1 in one group call (nccl-tests' sendrecv); alltoall:
// ncclAlltoAll. Time is per operation, the slowest rank's mean over
// PERF_ITERS back-to-back calls. algbw = size / time; busbw = algbw x
// 2(n-1)/n for all_reduce, x (n-1)/n for all_gather, reduce_scatter and
// alltoall, x 1 for broadcast and sendrecv (nccl-tests' factors). Rank 0 prints a table per collective
// and one "csv," line per measurement.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <nccl.h>

#define NCCLCHECK(cmd) do { ncclResult_t r = (cmd); if (r != ncclSuccess) { \
    fprintf(stderr, "rank %d: %s: %s\n", rank, #cmd, ncclGetErrorString(r)); exit(1); } } while (0)
#define CUDACHECK(cmd) do { cudaError_t e = (cmd); if (e != cudaSuccess) { \
    fprintf(stderr, "rank %d: %s: %s\n", rank, #cmd, cudaGetErrorString(e)); exit(1); } } while (0)

static int envInt(const char* name) {
  const char* v = getenv(name);
  if (!v) { fprintf(stderr, "%s is not set\n", name); exit(1); }
  return atoi(v);
}

static long long envLL(const char* name, long long dflt) {
  const char* v = getenv(name);
  return v && *v ? atoll(v) : dflt;
}

static const char* envStr(const char* name, const char* dflt) {
  const char* v = getenv(name);
  return v && *v ? v : dflt;
}

enum { AllReduce, AllGather, ReduceScatter, Broadcast, SendRecv, AlltoAll, kNumColls };
static const char* collNames[] = {"all_reduce", "all_gather", "reduce_scatter", "broadcast", "sendrecv", "alltoall"};

// Elements per call (NCCL's count argument) for an nccl-tests size.
static size_t countFor(int coll, size_t bytes, int n) {
  size_t elems = bytes / sizeof(float);
  return coll == AllGather || coll == ReduceScatter || coll == AlltoAll ? elems / n : elems;
}

static double busFactor(int coll, int n) {
  if (coll == AllReduce) return 2.0 * (n - 1) / n;
  if (coll == Broadcast || coll == SendRecv) return 1.0;
  return (double)(n - 1) / n;
}

int main(void) {
  int rank = envInt("RANK"), nRanks = envInt("WORLD_SIZE");
  int localRank = envInt("LOCAL_RANK"), localRanks = envInt("LOCAL_WORLD_SIZE");
  int node = rank / localRanks;
  CUDACHECK(cudaSetDevice(localRank));

  ncclUniqueId id;
  NCCLCHECK(ncclGetUniqueId(&id));
  ncclComm_t comm, nodeComm, localRankComm;
  NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, rank));
  NCCLCHECK(ncclCommSplit(comm, node, rank, &nodeComm, NULL));
  NCCLCHECK(ncclCommSplit(comm, localRank, rank, &localRankComm, NULL));

  const char* commName = envStr("PERF_COMM", "comm");
  ncclComm_t pc = strcmp(commName, "node") == 0 ? nodeComm
                : strcmp(commName, "local_rank") == 0 ? localRankComm
                : comm;
  int n, version;
  NCCLCHECK(ncclCommCount(pc, &n));
  NCCLCHECK(ncclGetVersion(&version));

  size_t minBytes = (size_t)envLL("PERF_MIN_BYTES", 8);
  size_t maxBytes = (size_t)envLL("PERF_MAX_BYTES", 128LL << 20);
  int warmup = (int)envLL("PERF_WARMUP", 5), iters = (int)envLL("PERF_ITERS", 20);
  int colls[kNumColls], nColls = 0;
  {
    char list[256];
    strncpy(list, envStr("PERF_COLLS", "all_reduce,all_gather,reduce_scatter"), sizeof(list) - 1);
    list[sizeof(list) - 1] = 0;
    // strtok_r: on smccl every rank runs main() as a thread of one process, and strtok's hidden
    // state is shared by them (ranks then raced and some benchmarked fewer collectives).
    char* save = NULL;
    for (char* tok = strtok_r(list, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
      int c = -1;
      for (int k = 0; k < kNumColls; k++)
        if (strcmp(tok, collNames[k]) == 0) c = k;
      if (c < 0) { fprintf(stderr, "PERF_COLLS: unknown collective '%s'\n", tok); exit(1); }
      if (nColls < kNumColls) colls[nColls++] = c;
    }
  }

  float *send, *recv, *times;
  CUDACHECK(cudaMalloc(&send, maxBytes));
  CUDACHECK(cudaMalloc(&recv, maxBytes));
  CUDACHECK(cudaMemset(send, 0, maxBytes));
  CUDACHECK(cudaMalloc(&times, (n + 1) * sizeof(float)));
  CUDACHECK(cudaMemset(times, 0, (n + 1) * sizeof(float)));
  float* hostTimes = (float*)malloc(n * sizeof(float));
  cudaStream_t stream;
  CUDACHECK(cudaStreamCreate(&stream));
  cudaEvent_t start, stop;
  CUDACHECK(cudaEventCreate(&start));
  CUDACHECK(cudaEventCreate(&stop));

  if (rank == 0) {
    printf("# nccl_perf: NCCL version code %d; nRanks %d, localRanks %d, nNodes %d; "
           "PERF_COMM=%s (%d ranks); warmup %d, iters %d\n",
           version, nRanks, localRanks, nRanks / localRanks, commName, n, warmup, iters);
    fflush(stdout);
  }

  for (int ci = 0; ci < nColls; ci++) {
    int coll = colls[ci];
    if (rank == 0) {
      printf("#\n# %s\n# %12s %12s %12s %10s %10s\n", collNames[coll], "size(B)", "count", "time(us)",
             "algbw(GB/s)", "busbw(GB/s)");
      fflush(stdout);
    }
    for (size_t bytes = minBytes; bytes <= maxBytes; bytes *= 4) {
      size_t count = countFor(coll, bytes, n);
      if (count == 0) continue;
      size_t size = coll == AllGather || coll == ReduceScatter || coll == AlltoAll ? count * n * sizeof(float)
                                                                                   : count * sizeof(float);
      for (int it = -warmup; it < iters; it++) {
        if (it == 0) {
          // Start all ranks together: a small all-reduce, then wait for it.
          NCCLCHECK(ncclAllReduce(times, times, 1, ncclFloat, ncclSum, pc, stream));
          CUDACHECK(cudaStreamSynchronize(stream));
          CUDACHECK(cudaEventRecord(start, stream));
        }
        switch (coll) {
        case AllReduce: NCCLCHECK(ncclAllReduce(send, recv, count, ncclFloat, ncclSum, pc, stream)); break;
        case AllGather: NCCLCHECK(ncclAllGather(send, recv, count, ncclFloat, pc, stream)); break;
        case ReduceScatter: NCCLCHECK(ncclReduceScatter(send, recv, count, ncclFloat, ncclSum, pc, stream)); break;
        case Broadcast: NCCLCHECK(ncclBroadcast(send, recv, count, ncclFloat, 0, pc, stream)); break;
        case SendRecv: {
          int me;
          NCCLCHECK(ncclCommUserRank(pc, &me));
          NCCLCHECK(ncclGroupStart());
          NCCLCHECK(ncclSend(send, count, ncclFloat, (me + 1) % n, pc, stream));
          NCCLCHECK(ncclRecv(recv, count, ncclFloat, (me - 1 + n) % n, pc, stream));
          NCCLCHECK(ncclGroupEnd());
          break;
        }
        case AlltoAll: NCCLCHECK(ncclAlltoAll(send, recv, count, ncclFloat, pc, stream)); break;
        }
      }
      CUDACHECK(cudaEventRecord(stop, stream));
      CUDACHECK(cudaStreamSynchronize(stream));
      float ms;
      CUDACHECK(cudaEventElapsedTime(&ms, start, stop));
      float us = ms * 1000.0f / iters;
      // Every rank's time to every rank; rank 0 reports the slowest.
      CUDACHECK(cudaMemcpy(times + n, &us, sizeof(float), cudaMemcpyHostToDevice));
      NCCLCHECK(ncclAllGather(times + n, times, 1, ncclFloat, pc, stream));
      CUDACHECK(cudaStreamSynchronize(stream));
      CUDACHECK(cudaMemcpy(hostTimes, times, n * sizeof(float), cudaMemcpyDeviceToHost));
      if (rank == 0) {
        float worst = 0;
        for (int i = 0; i < n; i++) worst = hostTimes[i] > worst ? hostTimes[i] : worst;
        double algbw = size / (worst * 1e-6) / 1e9;
        double busbw = algbw * busFactor(coll, n);
        printf("  %12zu %12zu %12.2f %10.2f %10.2f\n", size, count, worst, algbw, busbw);
        printf("csv,%s,%zu,%zu,%.3f,%.4f,%.4f\n", collNames[coll], size, count, worst, algbw, busbw);
        fflush(stdout);
      }
    }
  }

  ncclComm_t comms[3] = {localRankComm, nodeComm, comm};
  for (int i = 0; i < 3; i++) {
    NCCLCHECK(ncclCommFinalize(comms[i]));
    NCCLCHECK(ncclCommDestroy(comms[i]));
  }
  cudaFree(send); cudaFree(recv); cudaFree(times);
  free(hostTimes);
  cudaEventDestroy(start); cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
  return 0;
}

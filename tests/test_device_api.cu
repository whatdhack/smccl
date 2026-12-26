// NCCL device API on smccl: windows, LSA pointers and LSA barriers, as
// nccl/docs/examples/07_kernel_fusion/01_rmsnorm_lsa uses them, with barrier timeouts so that a
// missed signal shows as an error instead of a hang.
//
// Each rank fills its window with rank-dependent values; the kernel (one block per token, as in the
// example) syncs an LSA barrier, sums its token over all peers through LSA pointers, writes the sum
// back to every peer, and syncs again; this runs ITERS times with fresh values. Every rank checks
// that every token of its window holds the sum over ranks.
//
//   make build/test_device_api && ./build/test_device_api --ranks 4
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>

#include <nccl.h>
#include "nccl_device.h"

#define CK(x)                                                                                      \
  do {                                                                                             \
    auto r_ = (x);                                                                                 \
    if ((int)r_ != 0) {                                                                            \
      fprintf(stderr, "rank %s: %s failed (%d) at %s:%d\n", getenv("RANK"), #x, (int)r_, __FILE__, \
              __LINE__);                                                                           \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

constexpr int kTokens = 64, kHidden = 1024, kIters = 20;

__device__ unsigned timeouts;

__global__ void sumTokens(ncclWindow_t win, ncclDevComm dc, int iter, bool noTimeout) {
  ncclCoopCta coop;
  ncclLsaBarrierSession<ncclCoopCta> bar{coop, dc, ncclTeamTagLsa(), blockIdx.x};
  unsigned long long const limit = 4000000000ull;  // about 2 s
  if (noTimeout) {  // the example's form: no timeout (polls the abort flag instead)
    bar.sync(coop, cuda::memory_order_acquire);
  } else if (bar.sync(coop, cuda::memory_order_acquire, limit) != ncclSuccess) {
    if (threadIdx.x == 0) {
      atomicAdd(&timeouts, 1);
      printf("rank %d block %d iter %d: first barrier timed out\n", dc.rank, blockIdx.x, iter);
    }
    return;
  }
  int const token = dc.rank * gridDim.x + blockIdx.x;
  size_t const off = (size_t)token * kHidden * sizeof(float);
  float* mine = (float*)ncclGetLocalPointer(win, off);
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float s = mine[i];
    for (int p = 0; p < dc.nRanks; p++)
      if (p != dc.rank) s += ((float*)ncclGetLsaPointer(win, off, p))[i];
    mine[i] = s;
  }
  coop.sync();
  for (int p = 0; p < dc.nRanks; p++)
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ((float*)ncclGetLsaPointer(win, off, p))[i] = mine[i];
  if (noTimeout) {
    bar.sync(coop, cuda::memory_order_release);
  } else if (bar.sync(coop, cuda::memory_order_release, limit) != ncclSuccess && threadIdx.x == 0) {
    atomicAdd(&timeouts, 1);
    printf("rank %d block %d iter %d: second barrier timed out\n", dc.rank, blockIdx.x, iter);
  }
}

int main() {
  int const rank = atoi(getenv("RANK")), n = atoi(getenv("WORLD_SIZE"));
  ncclUniqueId id;
  CK(ncclGetUniqueId(&id));
  CK(cudaSetDevice(0));
  ncclComm_t comm;
  CK(ncclCommInitRank(&comm, n, id, rank));
  size_t const elems = (size_t)kTokens * n * kHidden, bytes = elems * sizeof(float);
  float* d;
  CK(ncclMemAlloc((void**)&d, bytes));
  ncclWindow_t win;
  CK(ncclCommWindowRegister(comm, d, bytes, &win, NCCL_WIN_COLL_SYMMETRIC));
  if (getenv("SMCCL_TEST_NO_MEET") && atoi(getenv("SMCCL_TEST_NO_MEET"))) {
    std::vector<float> h0((size_t)kTokens * n * kHidden);
    for (size_t i = 0; i < h0.size(); i++) h0[i] = (float)((rank + 1) + (i % 7));
    CK(cudaMemcpy(d, h0.data(), bytes, cudaMemcpyHostToDevice));
  }
  // SMCCL_TEST_STREAM_FIRST=1: create the stream before ncclDevCommCreate, as the example does.
  bool const streamFirst = getenv("SMCCL_TEST_STREAM_FIRST") && atoi(getenv("SMCCL_TEST_STREAM_FIRST"));
  cudaStream_t s;
  if (streamFirst) {
    if (getenv("SMCCL_TEST_BLOCKING_STREAM") && atoi(getenv("SMCCL_TEST_BLOCKING_STREAM"))) CK(cudaStreamCreate(&s));
    else CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  }
  ncclDevComm dc;
  ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaBarrierCount = kTokens;
  CK(ncclDevCommCreate(comm, &reqs, &dc));
  // SMCCL_TEST_BLOCKING_STREAM=1: cudaStreamCreate, as the NCCL example does (synchronizes with stream 0).
  bool const blocking = getenv("SMCCL_TEST_BLOCKING_STREAM") && atoi(getenv("SMCCL_TEST_BLOCKING_STREAM"));
  if (!streamFirst) {
    if (blocking) CK(cudaStreamCreate(&s));
    else CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  }
  // SMCCL_TEST_NO_MEET=1: launch the first iteration's kernel right after ncclDevCommCreate, as the example does.
  bool const noMeet = getenv("SMCCL_TEST_NO_MEET") && atoi(getenv("SMCCL_TEST_NO_MEET"));
  // SMCCL_TEST_NO_TIMEOUT=1: barriers without timeout, as the example (a missed signal then hangs).
  bool const noTimeout = getenv("SMCCL_TEST_NO_TIMEOUT") && atoi(getenv("SMCCL_TEST_NO_TIMEOUT"));
  float* scratch;
  CK(cudaMalloc(&scratch, sizeof(float)));
  std::vector<float> h(elems), back(elems);
  int bad = 0;
  for (int it = 0; it < kIters; it++) {
    for (size_t i = 0; i < elems; i++) h[i] = (float)((rank + 1) * (it + 1) + (i % 7));
    if (!(noMeet && it == 0)) {  // with noMeet, iteration 0's data is copied before ncclDevCommCreate (below)
      CK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
      // Every rank's window must hold this iteration's values before any rank's kernel reads it.
      CK(ncclAllReduce(scratch, scratch, 1, ncclFloat, ncclSum, comm, s));  // the ranks meet (and sync)
      CK(cudaStreamSynchronize(s));
    }
    // SMCCL_TEST_RANK0_DELAY_US: rank 0 launches that much later (the example prints first).
    if (rank == 0 && getenv("SMCCL_TEST_RANK0_DELAY_US")) usleep(atoi(getenv("SMCCL_TEST_RANK0_DELAY_US")));
    // SMCCL_TEST_DYN_SMEM=bytes: dynamic shared memory per block (the example uses 1 KB).
    size_t const dyn = getenv("SMCCL_TEST_DYN_SMEM") ? atoi(getenv("SMCCL_TEST_DYN_SMEM")) : 0;
    sumTokens<<<kTokens, 256, dyn, s>>>(win, dc, it, noTimeout);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(back.data(), d, bytes, cudaMemcpyDeviceToHost));
    float sumRanks = 0;
    for (int r = 0; r < n; r++) sumRanks += (float)(r + 1);
    for (size_t i = 0; i < elems; i++) {
      float want = sumRanks * (it + 1) + n * (float)(i % 7);
      if (back[i] != want) {
        if (bad < 3) fprintf(stderr, "rank %d iter %d: element %zu = %g, want %g\n", rank, it, i, back[i], want);
        bad++;
      }
    }
  }
  unsigned to = 0;
  CK(cudaMemcpyFromSymbol(&to, timeouts, sizeof(to)));
  CK(ncclDevCommDestroy(comm, &dc));
  CK(ncclCommWindowDeregister(comm, win));
  CK(ncclMemFree(d));
  CK(cudaFree(scratch));
  CK(ncclCommDestroy(comm));
  if (rank == 0 || bad || to)
    printf("rank %d: %d ranks, %d iterations, %d wrong values, %u barrier timeouts: %s\n", rank, n, kIters, bad, to,
           bad || to ? "FAIL" : "ok");
  return bad || to ? 1 : 0;
}

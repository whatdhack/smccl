// Green contexts for the rank-batched (Python) path: every rank's part of a
// collective runs in its own green context, a set of SMs of its own, instead
// of one cooperative launch for all ranks. Same scheme as the NCCL API layer's
// SMCCL_GREEN_CTX (csrc/nccl_api.cu), for one process driving every rank.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "smccl.h"

extern "C" int smcclSetError(char const* msg);  // comm.cu
extern "C" int smcclP2pConnectOps(smcclComm_t comm, int nOps, smcclP2pOp const* ops, int nChannels);  // comm.cu

namespace {

// Split the SMs ignoring co-scheduling: the default split keeps groups of SMs that thread-block
// clusters can be co-scheduled on and leaves SMs out (B200: 15 groups of 8, 28 SMs unused; GB10: 4 of 8,
// 16 unused). smccl's kernels use no clusters, so groups can come from anywhere (B200: 18 groups of 8, or
// 74 of 2; GB10: 6 of 8, or 24 of 2). See tests/green_split_probe.cu.
constexpr unsigned kSplitFlags = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING;

struct GreenRank {
  CUgreenCtx g = nullptr;
  cudaStream_t stream = nullptr;  // in the green context; the rank's kernels go here
  cudaEvent_t done = nullptr;     // recorded on `stream` after the kernel
  int nSms = 0;
};

int failCu(char const* what, CUresult r) {
  char const* s = nullptr;
  cuGetErrorString(r, &s);
  std::string m = std::string(what) + ": " + (s ? s : "CUDA driver error");
  return smcclSetError(m.c_str());
}

int failRt(char const* what, cudaError_t e) {
  std::string m = std::string(what) + ": " + cudaGetErrorString(e);
  return smcclSetError(m.c_str());
}

}  // namespace

struct smcclGreen {
  std::vector<GreenRank> ranks;
  cudaEvent_t ready = nullptr;  // recorded on the caller's stream; every rank's stream waits for it
  ~smcclGreen() {
    for (GreenRank& g : ranks) {
      if (g.stream) {
        cudaStreamSynchronize(g.stream);
        cudaStreamDestroy(g.stream);
      }
      if (g.done) cudaEventDestroy(g.done);
      if (g.g) cuGreenCtxDestroy(g.g);
    }
    if (ready) cudaEventDestroy(ready);
  }
};

// The device's SMs split into nRanks equal sets, as large as the driver's
// granularity allows; every rank's channels must fit in its set, one CTA per
// SM, or a rank's kernel would wait for SMs while its other CTAs spin on peers.
extern "C" int smcclGreenCreate(int nRanks, int nChannels, smcclGreen_t* out) {
  *out = nullptr;
  int d;
  cudaError_t e = cudaGetDevice(&d);
  if (e != cudaSuccess) return failRt("cudaGetDevice", e);
  CUresult r = cuInit(0);
  if (r != CUDA_SUCCESS) return failCu("cuInit", r);
  CUdevice dev;
  if ((r = cuDeviceGet(&dev, d)) != CUDA_SUCCESS) return failCu("cuDeviceGet", r);
  CUdevResource all;
  if ((r = cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM)) != CUDA_SUCCESS)
    return failCu("cuDeviceGetDevResource", r);
  unsigned nMin = 0;
  if ((r = cuDevSmResourceSplitByCount(nullptr, &nMin, &all, nullptr, kSplitFlags, 1)) != CUDA_SUCCESS)
    return failCu("cuDevSmResourceSplitByCount", r);
  std::vector<CUdevResource> sets(std::max<unsigned>(nMin, (unsigned)nRanks));
  if ((r = cuDevSmResourceSplitByCount(sets.data(), &nMin, &all, nullptr, kSplitFlags, 1)) != CUDA_SUCCESS)
    return failCu("cuDevSmResourceSplitByCount", r);
  unsigned step = nMin > 0 ? sets[0].sm.smCount : 1;
  unsigned per = all.sm.smCount / nRanks / step * step, got = 0;
  for (; per >= step && per >= (unsigned)nChannels; per -= step) {
    got = nRanks;
    if ((r = cuDevSmResourceSplitByCount(sets.data(), &got, &all, nullptr, kSplitFlags, per)) != CUDA_SUCCESS)
      return failCu("cuDevSmResourceSplitByCount", r);
    if (got >= (unsigned)nRanks) break;
  }
  if (got < (unsigned)nRanks || per < (unsigned)nChannels) {
    std::string m = "green contexts: cannot split " + std::to_string(all.sm.smCount) + " SMs into " +
                    std::to_string(nRanks) + " sets of at least " +
                    std::to_string(std::max<unsigned>(step, nChannels)) + " (" + std::to_string(nChannels) +
                    " channels; sets come in steps of " + std::to_string(step) + " SMs)";
    return smcclSetError(m.c_str());
  }
  // Primary context: smcclEnqueueRank then never sets a kernel attribute.
  if (smcclLoadKernels()) return 1;
  auto* gs = new smcclGreen();
  gs->ranks.resize(nRanks);
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  int rc = 0;
  for (int i = 0; i < nRanks && !rc; i++) {
    GreenRank& g = gs->ranks[i];
    CUdevResourceDesc desc;
    if ((r = cuDevResourceGenerateDesc(&desc, &sets[i], 1)) != CUDA_SUCCESS) {
      rc = failCu("cuDevResourceGenerateDesc", r);
      break;
    }
    if ((r = cuGreenCtxCreate(&g.g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM)) != CUDA_SUCCESS) {
      rc = failCu("cuGreenCtxCreate", r);
      break;
    }
    CUstream st;
    if ((r = cuGreenCtxStreamCreate(&st, g.g, CU_STREAM_NON_BLOCKING, 0)) != CUDA_SUCCESS) {
      rc = failCu("cuGreenCtxStreamCreate", r);
      break;
    }
    g.stream = (cudaStream_t)st;
    g.nSms = sets[i].sm.smCount;
    // Load the kernels into the green context now, not at their first launch.
    CUcontext ctx;
    if ((r = cuCtxFromGreenCtx(&ctx, g.g)) != CUDA_SUCCESS) {
      rc = failCu("cuCtxFromGreenCtx", r);
      break;
    }
    cuCtxSetCurrent(ctx);
    rc = smcclLoadKernels();
    cuCtxSetCurrent(prev);
    if (!rc && (e = cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming)) != cudaSuccess)
      rc = failRt("cudaEventCreate", e);
  }
  if (!rc && (e = cudaEventCreateWithFlags(&gs->ready, cudaEventDisableTiming)) != cudaSuccess)
    rc = failRt("cudaEventCreate", e);
  if (rc) {
    delete gs;
    return rc;
  }
  *out = gs;
  return 0;
}

extern "C" int smcclGreenDestroy(smcclGreen_t g) {
  delete g;
  return 0;
}

extern "C" int smcclGreenSms(smcclGreen_t g, int rank) {
  return (g && rank >= 0 && rank < (int)g->ranks.size()) ? g->ranks[rank].nSms : 0;
}

extern "C" int smcclEnqueueGreen(smcclGreen_t g, smcclComm_t comm, int const* rootRanks, int coll, int algo, int proto,
                                 int dtype, int redOp, void const* const* sendbuffs, void* const* recvbuffs,
                                 size_t count, int root, int nChannels, void* stream) {
  smcclConfig cfg;
  if (smcclCommGetConfig(comm, &cfg)) return 1;
  cudaStream_t s = (cudaStream_t)stream;
  cudaError_t e;
  if ((e = cudaEventRecord(g->ready, s)) != cudaSuccess) return failRt("cudaEventRecord", e);
  for (int i = 0; i < cfg.nRanks; i++) {
    int rr = rootRanks[i];
    if (rr < 0 || rr >= (int)g->ranks.size()) return smcclSetError("smcclEnqueueGreen: root rank out of range");
    GreenRank& gr = g->ranks[rr];
    if ((e = cudaStreamWaitEvent(gr.stream, g->ready, 0)) != cudaSuccess) return failRt("cudaStreamWaitEvent", e);
    if (smcclEnqueueRank(comm, i, coll, algo, proto, dtype, redOp, sendbuffs[i], recvbuffs[i], count, root,
                         nChannels, gr.stream))
      return 1;
    if ((e = cudaEventRecord(gr.done, gr.stream)) != cudaSuccess) return failRt("cudaEventRecord", e);
    if ((e = cudaStreamWaitEvent(s, gr.done, 0)) != cudaSuccess) return failRt("cudaStreamWaitEvent", e);
  }
  return 0;
}

extern "C" int smcclSendRecvGreen(smcclGreen_t g, smcclComm_t comm, int const* rootRanks, int nOps,
                                  smcclP2pOp const* ops, int nChannels, void* stream) {
  smcclConfig cfg;
  if (smcclCommGetConfig(comm, &cfg)) return 1;
  // Checks every transfer and makes missing connections first: that blocks in CUDA, and a rank's
  // kernel launched before it would wait for peers this thread has not launched yet.
  if (smcclP2pConnectOps(comm, nOps, ops, nChannels)) return 1;
  std::vector<std::vector<smcclP2pOp>> mine(cfg.nRanks);
  for (int i = 0; i < nOps; i++) {
    if (ops[i].bytes == 0) continue;
    mine[ops[i].src].push_back(ops[i]);
    if (ops[i].dst != ops[i].src) mine[ops[i].dst].push_back(ops[i]);
  }
  for (int i = 0; i < cfg.nRanks; i++)
    if (!mine[i].empty() && (rootRanks[i] < 0 || rootRanks[i] >= (int)g->ranks.size()))
      return smcclSetError("smcclSendRecvGreen: root rank out of range");
  cudaStream_t s = (cudaStream_t)stream;
  cudaError_t e;
  if ((e = cudaEventRecord(g->ready, s)) != cudaSuccess) return failRt("cudaEventRecord", e);
  for (int i = 0; i < cfg.nRanks; i++) {
    if (mine[i].empty()) continue;
    GreenRank& gr = g->ranks[rootRanks[i]];
    if ((e = cudaStreamWaitEvent(gr.stream, g->ready, 0)) != cudaSuccess) return failRt("cudaStreamWaitEvent", e);
    if (smcclSendRecvRank(comm, i, (int)mine[i].size(), mine[i].data(), nChannels, gr.stream)) return 1;
    if ((e = cudaEventRecord(gr.done, gr.stream)) != cudaSuccess) return failRt("cudaEventRecord", e);
    if ((e = cudaStreamWaitEvent(s, gr.done, 0)) != cudaSuccess) return failRt("cudaStreamWaitEvent", e);
  }
  return 0;
}

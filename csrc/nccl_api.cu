// NCCL API on top of smccl, for unmodified NCCL application code.
//
// NCCL runs one rank per process (or per thread). smccl runs every rank of a
// communicator in one cooperative launch inside one process. This library
// bridges the two with one host thread per rank, as in NCCL's
// multi-thread mode, or with one process per rank (SMCCL_PROCS, below):
//   - ncclCommInitRank and ncclCommSplit are collective: each rank's call
//     blocks until every rank of the communicator has made it; the last one
//     creates the smccl communicator(s).
//   - A collective is issued by every rank: each records a "ready" event on its
//     stream and leaves its buffers and stream under the communicator's lock.
//     The last rank to issue it launches one smccl kernel for all of them,
//     outside that lock. If every rank passed the same stream, the kernel goes
//     on that stream and stream order does the rest. Otherwise it goes on rank
//     0's stream, after waiting for the other ranks' ready events, and every
//     rank whose stream differs from rank 0's then waits for a "done" event
//     recorded after the launch. A rank's call returns once the launch has been
//     queued, before the collective has run, so stream semantics are NCCL's;
//     the host threads of the ranks meet once per collective.
//   - With SMCCL_GREEN_CTX=1, each rank has a CUDA green context, its own set
//     of SMs, and launches its own kernel on a stream of that context, ordered
//     after its own stream with events, as NCCL launches one kernel per rank
//     on its internal stream. Ranks still meet on the host, at an atomic
//     counter, before launching, but then all launch at once and none waits
//     for a launch by another. (Without the meeting, as in NCCL, a rank's
//     kernel would spin on a peer whose thread may be in a CUDA call that waits
//     for the GPU, such as cudaMalloc on some systems: a deadlock, since all
//     ranks share one GPU.) Ranks of every
//     communicator split from one ncclCommInitRank communicator keep their
//     green context. Collectives on stream 0 (the legacy default stream, often
//     shared by every rank) still use the launch for all ranks above, and so do
//     collectives inside a group call that also has some on stream 0. Inside a
//     group call, collectives are launched in order of communicator creation,
//     so that every rank runs them in the same order. Each rank must pass a
//     stream of its own: two ranks on one stream would deadlock.
//     A GPU stream never waits for work the host has not queued yet: all ranks
//     share one GPU context, and such a wait deadlocks against CUDA calls that
//     block in the driver (cudaMalloc, cudaMemcpy to pageable memory).
//   - With SMCCL_PROCS=1, each rank is a process of its own (started by the
//     launcher with fork, or by any launcher that runs one process per rank),
//     as in NCCL's usual one-process-per-rank mode. Run it under MPS, or
//     the processes take turns on the GPU (milliseconds per turn). Each process
//     holds one rank of each communicator and launches only that rank's
//     kernel, ordered on its own stream; with SMCCL_GREEN_CTX=1 too, on a
//     stream of a green context holding the rank's set of SMs, else on the
//     caller's stream (then CUDA_MPS_ACTIVE_THREAD_PERCENTAGE can give each
//     process a share of the SMs). The connection memory of a communicator is
//     allocated by its rank 0 and opened by the other ranks with CUDA IPC; each
//     process builds its own device structs. The ranks meet in a POSIX shared
//     memory segment named after the unique id (ncclCommInitRank, ncclCommSplit,
//     before every collective, as with green contexts, and in
//     ncclCommDestroy, so that rank 0 frees the connection memory last).
//   - ncclGroupStart/End: collectives issued inside a group call are issued at
//     ncclGroupEnd, all before the rank waits for any of them, so ranks may
//     order operations on different communicators differently inside a group
//     call, as NCCL allows. They are launched one per communicator, not fused.
//   - ncclSend/ncclRecv: inside a group call, a rank's sends and
//     receives on one communicator become one item, at the position of the
//     first of them; outside a group call, each is an item of its own. Every
//     rank of the communicator must issue the item (nccl-tests' sendrecv and
//     alltoall do), since ranks are matched by issue order; the last rank pairs
//     every send with its peer's receive and launches them all with
//     smcclSendRecv (NCCL's sendrecv.h kernel). At most one send per ordered
//     pair of ranks per item. ncclAlltoAll, ncclGather and ncclScatter are
//     built on them, as NCCL builds them. With SMCCL_PROCS (a process per rank)
//     each rank launches its own part at once, without meeting the others, as
//     NCCL does: only the peers take part. With green contexts in one process
//     only the peers take part too: ranks linked by transfers launch together,
//     once all of them have issued their calls (runP2pGreen). The communicator then makes all its p2p
//     connections when it is created (SMCCL_P2P_CHANNELS, smccl.h).
//   - Errors found when the kernel is launched (ranks that issued different
//     collectives, a failed launch) are reported by the next call on the
//     communicator, as NCCL reports asynchronous errors later.
//
// Ranks of one smccl communicator are matched by issue order: the k-th
// collective of every rank forms one launch, as NCCL requires.
//
// Simulation inputs (not NCCL): localRanks of the communicator created by
// ncclCommInitRank comes from LOCAL_WORLD_SIZE (ranks per node; NCCL derives
// it from host hashes). SMCCL_NCHANNELS sets nChannels (default 1).
// NCCL_ALGO (Ring, Tree, PAT) and NCCL_PROTO (Simple, LL, LL128) are
// comma-separated lists of allowed choices, as in NCCL; each collective uses the
// first algorithm in NCCL_ALGO that it supports, with the first protocol in
// NCCL_PROTO that the pair supports (NCCL's tuner would choose among them by
// cost). The defaults are Ring and Simple. Every data type and built-in
// reduction operator is supported (fp8 with a build for sm_90 or later);
// operators from ncclRedOpCreatePreMulSum are not.

#include <cuda.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device/host.h>  // types of the device API host calls (at the end)
// ncclDevComm, ncclWindow_vidmem: filled in by the host calls. The header also declares device
// functions this file does not use (warning 821, suppressed in the Makefile).
#include <nccl_device/impl/comm__types.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <strings.h>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <nvtx3/nvToolsExt.h>

#include "smccl.h"

namespace {

thread_local std::string lastError;

// NVTX ranges in the domain "smccl", shown by Nsight Systems as an "smccl"
// row under each rank's thread, like NCCL's "NCCL" ranges: one range per API
// call (ncclAllReduce, ...), and inside a collective the steps of this layer:
// issue (leave buffers), launch (last rank only: events and the kernel
// launch), wait (until the launch is queued). The payload is the rank in its
// communicator (-1 where there is none). Without a profiler attached each
// range costs a few nanoseconds.
nvtxDomainHandle_t nvtxDomain() {
  static nvtxDomainHandle_t d = nvtxDomainCreateA("smccl");
  return d;
}

struct NvtxRange {
  NvtxRange(char const* name, int rank = -1) {
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_ASCII;
    a.message.ascii = name;
    a.payloadType = NVTX_PAYLOAD_TYPE_INT32;
    a.payload.iValue = rank;
    nvtxDomainRangePushEx(nvtxDomain(), &a);
  }
  ~NvtxRange() { nvtxDomainRangePop(nvtxDomain()); }
  NvtxRange(NvtxRange const&) = delete;
  NvtxRange& operator=(NvtxRange const&) = delete;
};

ncclResult_t fail(ncclResult_t r, std::string msg) {
  lastError = std::move(msg);
  return r;
}

// smccl's host code is not thread-safe; every call into it holds this lock.
std::mutex smcclMutex;

struct Shared;

// One collective, as issued by every rank of one communicator.
struct Slot {
  int coll = -1, root = 0, algo = 0, proto = 0, dtype = 0, op = 0;
  size_t count = 0;
  int arrived = 0, passed = 0;
  bool mismatch = false;
  bool sameStream = false;  // every rank passed the same stream: launched on it, no events
  cudaStream_t launchStream = nullptr;  // rank 0's stream
  std::atomic<bool> launched{false};
  std::vector<void const*> send;
  std::vector<void*> recv;
  std::vector<cudaStream_t> streams;
  // Point-to-point items: every rank's (send, peer, buffer, bytes).
  std::vector<std::vector<std::tuple<bool, int, void*, size_t>>> p2p;
};

// One ncclCommSplit, as called by every rank of the parent.
struct SplitSlot {
  int arrived = 0, taken = 0;
  std::vector<int> color, key;
  bool done = false;
  ncclResult_t result = ncclSuccess;
  std::string error;
  std::vector<ncclComm_t> out;  // per parent rank; nullptr for NCCL_SPLIT_NOCOLOR
};

// SMCCL_GREEN_CTX=1: one green context per rank (see the top of the file).
bool greenEnabled() {
  static bool on = [] {
    char const* v = getenv("SMCCL_GREEN_CTX");
    return v && *v && strcmp(v, "0") != 0;
  }();
  return on;
}

// The green context of one rank of an ncclCommInitRank communicator, used by
// that rank and by its ranks in every communicator split from it. Only that
// rank's thread uses it.
struct GreenRank {
  CUgreenCtx g = nullptr;
  cudaStream_t stream = nullptr;  // in the green context; the rank's kernels go here
  cudaEvent_t ready = nullptr;    // recorded on the caller's stream; `stream` waits for it
  cudaEvent_t done = nullptr;     // recorded on `stream` after the kernel; the caller's stream waits
  int nSms = 0;
};

struct GreenSet {
  std::vector<GreenRank> ranks;
  ~GreenSet() {
    for (GreenRank& g : ranks) {
      if (g.stream) {
        cudaStreamSynchronize(g.stream);
        cudaStreamDestroy(g.stream);
      }
      if (g.ready) cudaEventDestroy(g.ready);
      if (g.done) cudaEventDestroy(g.done);
      if (g.g) cuGreenCtxDestroy(g.g);
    }
  }
};

// SMCCL_PROCS=1: one process per rank (see the top of the file).
bool procsEnabled() {
  static bool on = [] {
    char const* v = getenv("SMCCL_PROCS");
    return v && *v && strcmp(v, "0") != 0;
  }();
  return on;
}

// SMCCL_PROC_MEET=0 (SMCCL_PROCS without green contexts): a rank launches its
// part of a collective as soon as it issues it, without meeting the other
// ranks first, as NCCL does. Its kernel then spins on its
// connectors until the peers' kernels arrive. That is safe as long as each
// process's blocking CUDA calls (cudaMalloc, cudaMemcpy to pageable memory)
// wait only for that process's own work, which is what MPS gives each client;
// in one process (thread mode, green contexts) they can wait for a peer's
// spinning kernel, so those modes always meet. Every rank must use the same
// setting.
bool procMeetEnabled() {
  static bool on = [] {
    char const* v = getenv("SMCCL_PROC_MEET");
    return !(v && strcmp(v, "0") == 0);
  }();
  return on;
}

constexpr int kMaxProcRanks = 1024;

// The POSIX shared memory segment of one communicator, zeroed when created.
// Counters only grow; they are read and written with __atomic builtins.
struct ProcShm {
  uint32_t attached;    // ranks done with ncclCommInitRank/ncclCommSplit setup
  uint32_t initFailed;  // some rank failed its setup
  uint32_t linksState;  // 0: not yet, 1: links holds the handle, 2: rank 0 failed
  cudaIpcMemHandle_t links;
  uint64_t arrivals;       // collectives issued, summed over ranks
  uint64_t splitArrivals;  // ncclCommSplit calls, summed over ranks
  int splitColor[2][kMaxProcRanks], splitKey[2][kMaxProcRanks];  // by split number mod 2
  uint32_t released;  // ranks other than 0 done with ncclCommDestroy
  // Device API (window registration, ncclDevCommCreate): meetings of the ranks, and each
  // rank's allocation size and offset, by meeting number mod 2.
  uint64_t meetArrivals;  // summed over ranks
  uint64_t meetSize[2][kMaxProcRanks], meetOff[2][kMaxProcRanks];
};

template <class T>
T aload(T* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

// This process's rank of a communicator, and its view of the segment.
struct ProcComm {
  ProcShm* shm = nullptr;
  std::string name;  // of the segment; also the prefix of its splits' names
  int rank = 0, nRanks = 0;
  void* links = nullptr;  // connection memory: rank 0's allocation, or opened with CUDA IPC
  std::string error;      // why links could not be had
  uint64_t nextSplit = 0;
  uint64_t nextMeet = 0;   // device API meetings of this rank (each uses two barriers)
  ~ProcComm() {
    if (shm) munmap(shm, sizeof(ProcShm));
  }
};

// One rank's point-to-point item with green contexts in one process (runP2pGreen).
struct P2pItem {
  std::vector<smcclP2pOp> ops;  // this rank's sends (src == rank) and receives (dst == rank)
  std::vector<uint64_t> seq;    // ops[i] is the seq[i]-th send (receive) from src to dst
  cudaStream_t stream = nullptr;
  ncclResult_t res = ncclSuccess;
  std::string err;
  std::atomic<bool> launched{false};
};

// State shared by the ranks of one communicator.
struct Shared {
  smcclComm_t comm = nullptr;
  int nRanks = 0, localRanks = 0;
  uint64_t id = 0;  // creation order
  // ready[r]: recorded on rank r's stream by rank r when it issues a
  // collective; done: recorded on rank 0's stream after the launch. Reused for
  // every collective: a rank cannot issue its next collective, so nothing can
  // record ready[r] again, until the launch that waited for it is queued (in a
  // group call a rank records it again first, but queues nothing on its stream
  // in between, so either record marks the same point), and waiting for a
  // later record of done is waiting for a later launch.
  std::vector<cudaEvent_t> ready;
  cudaEvent_t done = nullptr;
  // SMCCL_GREEN_CTX: the green contexts, and each rank's rank in the
  // ncclCommInitRank communicator that owns them.
  std::shared_ptr<GreenSet> green;
  std::vector<int> rootRank;
  ncclResult_t asyncError = ncclSuccess;
  std::string asyncMsg;
  std::atomic<bool> failed{false};  // asyncError set; read without the lock
  // SMCCL_GREEN_CTX: arrivals of every rank, and each rank's count of its
  // own (written by that rank's thread only).
  std::atomic<uint64_t> arrivals{0};
  std::vector<uint64_t> rankArrivals;
  // Green contexts in one process: collectives whose set is open in launchGate (opened by the
  // last rank to arrive), and parts launched so far (the last one closes the set).
  std::atomic<uint64_t> setsOpen{0}, partsLaunched{0};
  // Point-to-point with green contexts in one process (runP2pGreen), under p2pMu: the sends and
  // receives issued so far per ordered pair [src * nRanks + dst], and the item each rank is
  // waiting to launch, if any.
  std::mutex p2pMu;
  std::vector<uint64_t> p2pSends, p2pRecvs;
  std::vector<P2pItem*> p2pItems;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<uint64_t> nextColl, nextSplit;  // per rank
  std::map<uint64_t, Slot> colls;
  std::map<uint64_t, SplitSlot> splits;
  int refs = 0;  // ranks that have not called ncclCommDestroy
  std::unique_ptr<ProcComm> proc;  // SMCCL_PROCS: this process's rank, which is the only one here
  // Collective host calls of the device API (window registration, ncclDevCommCreate): the k-th
  // call of every rank meets in meets[k] (meetAll).
  struct Meet {
    std::vector<void*> in, out;
    int arrived = 0, left = 0;
    bool done = false;
    ncclResult_t res = ncclSuccess;
  };
  std::vector<uint64_t> nextMeet;  // per rank
  std::map<uint64_t, Meet> meets;
};

}  // namespace

// One rank of a communicator (ncclComm_t).
struct ncclComm {
  Shared* shared;
  int rank;
};

namespace {

ncclResult_t cudaFail(char const* what, cudaError_t e) {
  return fail(ncclUnhandledCudaError, std::string(what) + ": " + cudaGetErrorString(e));
}

ncclComm_t newRankHandles(Shared* sh, int rank) { return new ncclComm{sh, rank}; }

std::atomic<uint64_t> nextSharedId{0};

ncclResult_t cuFail(char const* what, CUresult r) {
  char const* s = nullptr;
  cuGetErrorString(r, &s);
  return fail(ncclUnhandledCudaError, std::string(what) + ": " + (s ? s : "unknown CUDA driver error"));
}

// Split the SMs ignoring co-scheduling: the default split keeps groups of SMs that thread-block
// clusters can be co-scheduled on and leaves SMs out (B200: 15 groups of 8, 28 SMs unused; GB10: 4 of 8,
// 16 unused). smccl's kernels use no clusters, so groups can come from anywhere (B200: 18 groups of 8, or
// 74 of 2; GB10: 6 of 8, or 24 of 2). See tests/green_split_probe.cu.
constexpr unsigned kSplitFlags = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING;

// One green context per rank: the device's SMs split into nRanks equal sets,
// as large as the driver's granularity allows. Every rank's channels must fit
// in its set, one CTA per SM, or a rank's kernel would wait for SMs while its
// other CTAs spin on peers.
// With only >= 0 (SMCCL_PROCS), create the green context of rank `only` alone.
ncclResult_t greenCreate(int nRanks, int nChannels, int only, std::shared_ptr<GreenSet>* out) {
  int d;
  cudaError_t e = cudaGetDevice(&d);
  if (e != cudaSuccess) return cudaFail("cudaGetDevice", e);
  CUdevice dev;
  CUresult r = cuDeviceGet(&dev, d);
  if (r != CUDA_SUCCESS) return cuFail("cuDeviceGet", r);
  CUdevResource all;
  if ((r = cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM)) != CUDA_SUCCESS)
    return cuFail("cuDeviceGetDevResource", r);
  // Granularity: the size of the sets the driver makes when asked for 1 SM.
  unsigned nMin = 0;
  if ((r = cuDevSmResourceSplitByCount(nullptr, &nMin, &all, nullptr, kSplitFlags, 1)) != CUDA_SUCCESS)
    return cuFail("cuDevSmResourceSplitByCount", r);
  std::vector<CUdevResource> sets(std::max<unsigned>(nMin, (unsigned)nRanks));
  if ((r = cuDevSmResourceSplitByCount(sets.data(), &nMin, &all, nullptr, kSplitFlags, 1)) != CUDA_SUCCESS)
    return cuFail("cuDevSmResourceSplitByCount", r);
  unsigned step = nMin > 0 ? sets[0].sm.smCount : 1;
  unsigned per = all.sm.smCount / nRanks / step * step, got = 0;
  for (; per >= step && per >= (unsigned)nChannels; per -= step) {
    got = nRanks;
    if ((r = cuDevSmResourceSplitByCount(sets.data(), &got, &all, nullptr, kSplitFlags, per)) != CUDA_SUCCESS)
      return cuFail("cuDevSmResourceSplitByCount", r);
    if (got >= (unsigned)nRanks) break;
  }
  if (got < (unsigned)nRanks || per < (unsigned)nChannels)
    return fail(ncclInvalidUsage, "SMCCL_GREEN_CTX: cannot split " + std::to_string(all.sm.smCount) + " SMs into " +
                                      std::to_string(nRanks) + " sets of at least " +
                                      std::to_string(std::max<unsigned>(step, nChannels)) + " (" +
                                      std::to_string(nChannels) + " channels; sets come in steps of " +
                                      std::to_string(step) + " SMs)");
  {
    // Primary context: smcclEnqueueRank then never sets a kernel attribute.
    std::lock_guard<std::mutex> lock(smcclMutex);
    if (smcclLoadKernels()) return fail(ncclInternalError, std::string("smcclLoadKernels: ") + smcclLastError());
  }
  auto gs = std::make_shared<GreenSet>();
  gs->ranks.resize(nRanks);
  CUcontext prev = nullptr;
  cuCtxGetCurrent(&prev);
  for (int i = 0; i < nRanks; i++) {
    if (only >= 0 && i != only) continue;
    GreenRank& g = gs->ranks[i];
    CUdevResourceDesc desc;
    if ((r = cuDevResourceGenerateDesc(&desc, &sets[i], 1)) != CUDA_SUCCESS) return cuFail("cuDevResourceGenerateDesc", r);
    if ((r = cuGreenCtxCreate(&g.g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM)) != CUDA_SUCCESS)
      return cuFail("cuGreenCtxCreate", r);
    CUstream st;
    if ((r = cuGreenCtxStreamCreate(&st, g.g, CU_STREAM_NON_BLOCKING, 0)) != CUDA_SUCCESS)
      return cuFail("cuGreenCtxStreamCreate", r);
    g.stream = (cudaStream_t)st;
    g.nSms = sets[i].sm.smCount;
    // Load the kernels into the green context now, not at their first launch.
    CUcontext ctx;
    if ((r = cuCtxFromGreenCtx(&ctx, g.g)) != CUDA_SUCCESS) return cuFail("cuCtxFromGreenCtx", r);
    cuCtxSetCurrent(ctx);
    int lk;
    {
      std::lock_guard<std::mutex> lock(smcclMutex);
      lk = smcclLoadKernels();
    }
    cuCtxSetCurrent(prev);
    if (lk) return fail(ncclInternalError, std::string("smcclLoadKernels: ") + smcclLastError());
    if ((e = cudaEventCreateWithFlags(&g.ready, cudaEventDisableTiming)) != cudaSuccess ||
        (e = cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming)) != cudaSuccess)
      return cudaFail("cudaEventCreate", e);
  }
  *out = std::move(gs);
  return ncclSuccess;
}

// Green contexts in one process: make every p2p connection now (smcclP2pConnectAll), before the
// ranks' threads send and receive on their own.
ncclResult_t connectP2pGreen(Shared* sh) {
  if (!sh->green || sh->proc) return ncclSuccess;
  std::lock_guard<std::mutex> g(smcclMutex);
  if (smcclP2pConnectAll(sh->comm)) return fail(ncclInternalError, std::string("smcclP2pConnectAll: ") + smcclLastError());
  return ncclSuccess;
}

// Wrap a new smccl communicator.
ncclResult_t makeShared(smcclComm_t sc, int nRanks, Shared** out) {
  auto* sh = new Shared();
  sh->comm = sc;
  sh->nRanks = nRanks;
  sh->id = nextSharedId++;
  sh->rankArrivals.assign(nRanks, 0);
  sh->p2pSends.assign((size_t)nRanks * nRanks, 0);
  sh->p2pRecvs.assign((size_t)nRanks * nRanks, 0);
  sh->p2pItems.assign(nRanks, nullptr);
  smcclConfig cfg;
  smcclCommGetConfig(sc, &cfg);
  sh->localRanks = cfg.localRanks;
  sh->nextColl.assign(nRanks, 0);
  sh->nextSplit.assign(nRanks, 0);
  sh->nextMeet.assign(nRanks, 0);
  sh->refs = nRanks;
  cudaError_t e = cudaSuccess;
  sh->ready.assign(nRanks, nullptr);
  for (int r = 0; r < nRanks && e == cudaSuccess; r++) e = cudaEventCreateWithFlags(&sh->ready[r], cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&sh->done, cudaEventDisableTiming);
  if (e != cudaSuccess) {
    delete sh;
    return cudaFail("communicator setup", e);
  }
  *out = sh;
  return ncclSuccess;
}

// Comma-separated list of names from an NCCL_ALGO / NCCL_PROTO style variable.
ncclResult_t envList(char const* name, std::vector<std::pair<char const*, int>> const& names, int dflt,
                     std::vector<int>* out) {
  out->clear();
  char const* v = getenv(name);
  if (!v || !*v) {
    out->push_back(dflt);
    return ncclSuccess;
  }
  std::string s(v);
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t end = s.find(',', pos);
    if (end == std::string::npos) end = s.size();
    std::string item = s.substr(pos, end - pos);
    bool found = false;
    for (auto& p : names)
      if (strcasecmp(item.c_str(), p.first) == 0) {
        out->push_back(p.second);
        found = true;
      }
    if (!found)
      return fail(ncclInvalidArgument, std::string(name) + ": unknown or unsupported entry '" + item + "'");
    pos = end + 1;
  }
  return ncclSuccess;
}

// Kernels smccl has (csrc/kernels.h).
bool supported(Shared const* sh, int coll, int algo, int proto) {
  if (sh->nRanks == 1) return true;  // a copy, no kernel
  switch (coll) {
  case smcclAllReduce: return algo == smcclAlgoRing || algo == smcclAlgoTree;
  case smcclAllGather:
  case smcclReduceScatter:
    return algo == smcclAlgoRing || (algo == smcclAlgoPat && proto == smcclProtoSimple && sh->localRanks == 1);
  default: return algo == smcclAlgoRing;
  }
}

char const* collName(int coll) {
  switch (coll) {
  case smcclAllReduce: return "AllReduce";
  case smcclAllGather: return "AllGather";
  case smcclReduceScatter: return "ReduceScatter";
  case smcclBroadcast: return "Broadcast";
  default: return "Reduce";
  }
}

// First allowed (algorithm, protocol) that the collective supports.
// op: ncclRedOp_t. PAT is skipped for ncclAvg (see smcclEnqueue in smccl.h).
ncclResult_t chooseAlgoProto(Shared const* sh, int coll, int op, int* algo, int* proto) {
  std::vector<int> algos, protos;
  ncclResult_t r = envList("NCCL_ALGO", {{"ring", smcclAlgoRing}, {"tree", smcclAlgoTree}, {"pat", smcclAlgoPat}},
                           smcclAlgoRing, &algos);
  if (r != ncclSuccess) return r;
  r = envList("NCCL_PROTO", {{"simple", smcclProtoSimple}, {"ll", smcclProtoLL}, {"ll128", smcclProtoLL128}},
              smcclProtoSimple, &protos);
  if (r != ncclSuccess) return r;
  for (int a : algos)
    for (int p : protos)
      if (supported(sh, coll, a, p) && !(a == smcclAlgoPat && op == ncclAvg)) {
        *algo = a;
        *proto = p;
        return ncclSuccess;
      }
  return fail(ncclInvalidUsage, std::string("no algorithm/protocol allowed by NCCL_ALGO and NCCL_PROTO supports ") +
                                    collName(coll) + " on this communicator");
}

// ---- ncclCommInitRank -------------------------------------------------------

struct InitSlot {
  int nRanks = 0, arrived = 0, taken = 0;
  std::vector<char> seen;
  bool done = false;
  ncclResult_t result = ncclSuccess;
  std::string error;
  Shared* shared = nullptr;
};
std::mutex initMutex;
std::condition_variable initCv;
std::map<std::string, InitSlot> inits;  // by unique id bytes

// ---- group calls --------------------------------------------------------------

// One ncclSend or ncclRecv of a rank.
struct P2pReq {
  bool send;
  int peer;
  void* buff;
  size_t bytes;
};
constexpr int kP2p = 5;  // Pending::coll of point-to-point items (ncclFuncSendRecv)

struct Pending {
  ncclComm_t comm;
  int coll;
  int dtype, op;  // ncclDataType_t, ncclRedOp_t (smccl uses the same values)
  void const* send;
  void* recv;
  size_t count;
  int root;
  cudaStream_t stream;
  std::vector<P2pReq> p2p = {};  // coll == kP2p: this rank's sends and receives
};
thread_local int groupDepth = 0;
thread_local std::vector<Pending> groupOps;

// Waiting for another rank. A sleeping thread can take hundreds of
// microseconds to wake, and every system call (sched_yield, a futex on a held
// mutex) costs microseconds in a sandbox such as gVisor, which would dominate
// small collectives. So a waiting rank first spins with a CPU pause and no
// system calls for kPause, then spins with yield up to kSpin, then sleeps.
constexpr auto kPause = std::chrono::microseconds(100);
constexpr auto kSpin = std::chrono::milliseconds(5);

inline void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// Spin until done() or kSpin has passed: pause for kPause, then yield.
template <class F>
void spinUntil(F done) {
  auto const start = std::chrono::steady_clock::now();
  for (unsigned i = 1; !done(); i++) {
    if (i % 64 != 0) {
      cpuRelax();
      continue;
    }
    auto t = std::chrono::steady_clock::now() - start;
    if (t >= kSpin) return;
    if (t >= kPause) std::this_thread::yield();
  }
}

// Lock sh->mu, spinning briefly first: the holder keeps it for a few
// microseconds of bookkeeping, less than it takes to sleep and be woken.
void lockSpin(std::unique_lock<std::mutex>& lk) {
  if (lk.try_lock()) return;
  auto const start = std::chrono::steady_clock::now();
  for (unsigned i = 1;; i++) {
    cpuRelax();
    if (lk.try_lock()) return;
    if (i % 64 == 0 && std::chrono::steady_clock::now() - start >= kPause) break;
  }
  lk.lock();
}

// Wait for pred(): spin briefly, then sleep in short steps.
template <class F>
void waitUntil(F pred) {
  spinUntil(pred);
  while (!pred()) std::this_thread::sleep_for(std::chrono::microseconds(20));
}

// Configuration of the communicator ncclCommInitRank creates (see the top of the file).
smcclConfig initConfig(int nranks) {
  char const* lw = getenv("LOCAL_WORLD_SIZE");
  char const* nc = getenv("SMCCL_NCHANNELS");
  smcclConfig cfg = {};
  cfg.nRanks = nranks;
  cfg.nChannels = nc ? atoi(nc) : 1;
  cfg.localRanks = lw ? atoi(lw) : nranks;
  if (cfg.localRanks < 1 || nranks % cfg.localRanks != 0) cfg.localRanks = nranks;
  cfg.oneCtaPerSm = 1;
  return cfg;
}

// ---- SMCCL_PROCS: one process per rank ---------------------------------------

// Open (creating if needed) the segment `name` for rank `rank` of nRanks.
ncclResult_t procOpen(std::string const& name, int nRanks, int rank, std::unique_ptr<ProcComm>* out) {
  if (nRanks > kMaxProcRanks) return fail(ncclInvalidArgument, "SMCCL_PROCS: at most " + std::to_string(kMaxProcRanks) + " ranks");
  int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0) return fail(ncclSystemError, "shm_open(" + name + "): " + strerror(errno));
  void* m = MAP_FAILED;
  if (ftruncate(fd, sizeof(ProcShm)) == 0) m = mmap(nullptr, sizeof(ProcShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  int err = errno;
  close(fd);
  if (m == MAP_FAILED) return fail(ncclSystemError, "shared memory " + name + ": " + strerror(err));
  auto pc = std::make_unique<ProcComm>();
  pc->shm = (ProcShm*)m;
  pc->name = name;
  pc->rank = rank;
  pc->nRanks = nRanks;
  *out = std::move(pc);
  return ncclSuccess;
}

// smcclLinksAlloc: rank 0 allocates and zeroes the connection memory and
// publishes its CUDA IPC handle; the other ranks wait for it and open it.
void* procLinksAlloc(size_t bytes, void* ctx) {
  auto* pc = (ProcComm*)ctx;
  ProcShm* s = pc->shm;
  cudaError_t e = cudaSuccess;
  if (pc->rank == 0) {
    void* d = nullptr;
    if ((e = cudaMalloc(&d, bytes)) == cudaSuccess && (e = cudaMemset(d, 0, bytes)) == cudaSuccess &&
        (e = cudaDeviceSynchronize()) == cudaSuccess && (e = cudaIpcGetMemHandle(&s->links, d)) == cudaSuccess) {
      pc->links = d;
      __atomic_store_n(&s->linksState, 1u, __ATOMIC_RELEASE);
      return d;
    }
    pc->error = std::string("rank 0: ") + cudaGetErrorString(e);
    if (d) cudaFree(d);
    __atomic_store_n(&s->linksState, 2u, __ATOMIC_RELEASE);
    return nullptr;
  }
  waitUntil([&] { return aload(&s->linksState) != 0; });
  if (aload(&s->linksState) == 2) {
    pc->error = "rank 0 could not allocate it";
    return nullptr;
  }
  void* d = nullptr;
  if ((e = cudaIpcOpenMemHandle(&d, s->links, cudaIpcMemLazyEnablePeerAccess)) != cudaSuccess) {
    pc->error = std::string("cudaIpcOpenMemHandle: ") + cudaGetErrorString(e);
    return nullptr;
  }
  pc->links = d;
  return d;
}

// Release this process's rank of a communicator's connection memory: ranks
// other than 0 close their mapping and say so; rank 0 frees it once they all
// have.
void procReleaseLinks(ProcComm* pc) {
  ProcShm* s = pc->shm;
  if (pc->rank != 0) {
    if (pc->links) cudaIpcCloseMemHandle(pc->links);
    __atomic_fetch_add(&s->released, 1u, __ATOMIC_ACQ_REL);
    return;
  }
  waitUntil([&] { return aload(&s->released) >= (uint32_t)pc->nRanks - 1; });
  if (pc->links) cudaFree(pc->links);
}

// Communicator setup of this process's rank, in segment pc: create the smccl
// communicator with create(alloc, ctx, &comm) and wrap it; then wait for every
// rank, and fail if any did. The segment's name is removed once every rank
// has opened it.
template <class Create>
ncclResult_t procSetup(std::unique_ptr<ProcComm> pc, Create create, Shared** out) {
  ProcComm* p = pc.get();
  ProcShm* s = p->shm;
  smcclComm_t sc = nullptr;
  Shared* sh = nullptr;
  ncclResult_t res = ncclSuccess;
  std::string err;
  int ret;
  {
    std::lock_guard<std::mutex> g(smcclMutex);
    ret = create(procLinksAlloc, (void*)p, &sc);
  }
  if (ret) {
    res = ncclInternalError;
    err = std::string("smccl communicator: ") + smcclLastError() + (p->error.empty() ? "" : " (" + p->error + ")");
  } else if ((res = makeShared(sc, p->nRanks, &sh)) != ncclSuccess) {
    err = lastError;
  }
  if (res != ncclSuccess) __atomic_store_n(&s->initFailed, 1u, __ATOMIC_RELEASE);
  __atomic_fetch_add(&s->attached, 1u, __ATOMIC_ACQ_REL);
  waitUntil([&] { return aload(&s->attached) >= (uint32_t)p->nRanks; });
  if (p->rank == 0) shm_unlink(p->name.c_str());
  if (res == ncclSuccess && aload(&s->initFailed)) {
    res = ncclInternalError;
    err = "SMCCL_PROCS: another rank failed to set up the communicator";
  }
  if (res != ncclSuccess) {
    if (sh) {
      for (cudaEvent_t ev : sh->ready) cudaEventDestroy(ev);
      cudaEventDestroy(sh->done);
      delete sh;
    }
    if (sc) smcclCommDestroy(sc);
    // The connection memory stays: other ranks may hold it.
    return fail(res, err);
  }
  sh->refs = 1;  // the only rank in this process
  sh->proc = std::move(pc);
  *out = sh;
  return ncclSuccess;
}

// Segment names: one per root communicator, from the unique id; splits add their number and color.
std::string procName(ncclUniqueId const& id) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (size_t i = 0; i < sizeof(id.internal); i++) h = (h ^ (unsigned char)id.internal[i]) * 1099511628211ull;
  char buf[48];
  snprintf(buf, sizeof(buf), "/smccl_%016llx", (unsigned long long)h);
  return buf;
}

ncclResult_t procInitRank(ncclComm_t* comm, int nranks, ncclUniqueId const& commId, int rank) {
  smcclConfig cfg = initConfig(nranks);
  std::unique_ptr<ProcComm> pc;
  ncclResult_t r = procOpen(procName(commId), nranks, rank, &pc);
  if (r != ncclSuccess) return r;
  Shared* sh;
  r = procSetup(std::move(pc),
                [&](smcclLinksAlloc a, void* ctx, smcclComm_t* sc) { return smcclCommCreateExt(sc, &cfg, a, ctx); }, &sh);
  if (r != ncclSuccess) return r;
  for (int i = 0; i < nranks; i++) sh->rootRank.push_back(i);
  // A green context of this rank's set only; every rank splits the SMs alike.
  if (greenEnabled() && nranks > 1 && (r = greenCreate(nranks, cfg.nChannels, rank, &sh->green)) != ncclSuccess)
    return r;
  *comm = newRankHandles(sh, rank);
  return ncclSuccess;
}

ncclResult_t procSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm) {
  Shared* sh = comm->shared;
  ProcComm* ppc = sh->proc.get();
  ProcShm* s = ppc->shm;
  int const n = sh->nRanks, r = comm->rank;
  // Split k uses slot k mod 2: a rank writes split k+2 only after every rank
  // has arrived at split k+1, so after every rank has read split k.
  uint64_t seq = ppc->nextSplit++;
  int slot = (int)(seq % 2);
  s->splitColor[slot][r] = color;
  s->splitKey[slot][r] = key;
  __atomic_fetch_add(&s->splitArrivals, 1ull, __ATOMIC_ACQ_REL);
  waitUntil([&] { return aload(&s->splitArrivals) >= (seq + 1) * (uint64_t)n; });
  *newcomm = nullptr;
  if (color == NCCL_SPLIT_NOCOLOR) return ncclSuccess;
  // Ranks of this color, ordered by (key, parent rank), as every rank computes them.
  std::vector<std::pair<int, int>> mine;
  for (int i = 0; i < n; i++)
    if (s->splitColor[slot][i] == color) mine.push_back({s->splitKey[slot][i], i});
  std::sort(mine.begin(), mine.end());
  std::vector<int> ranks;
  int me = 0;
  for (auto& q : mine) {
    if (q.second == r) me = (int)ranks.size();
    ranks.push_back(q.second);
  }
  std::unique_ptr<ProcComm> pc;
  ncclResult_t res = procOpen(ppc->name + "_s" + std::to_string(seq) + "_c" + std::to_string(color),
                              (int)ranks.size(), me, &pc);
  if (res != ncclSuccess) return res;
  Shared* csh;
  res = procSetup(std::move(pc),
                  [&](smcclLinksAlloc a, void* ctx, smcclComm_t* sc) {
                    return smcclCommSplitExt(sh->comm, (int)ranks.size(), ranks.data(), a, ctx, sc);
                  },
                  &csh);
  if (res != ncclSuccess) return res;
  csh->green = sh->green;
  for (int pr : ranks) csh->rootRank.push_back(sh->rootRank[pr]);
  *newcomm = newRankHandles(csh, me);
  return ncclSuccess;
}

void procDestroy(Shared* sh) {
  // Every collective of every rank on this communicator has been issued; let
  // this rank's finish (they end only once the peers' kernels have run).
  int r = sh->proc->rank;
  if (sh->green && sh->green->ranks[sh->rootRank[r]].stream) cudaStreamSynchronize(sh->green->ranks[sh->rootRank[r]].stream);
  cudaDeviceSynchronize();
  {
    std::lock_guard<std::mutex> g(smcclMutex);
    smcclCommDestroy(sh->comm);
  }
  procReleaseLinks(sh->proc.get());
  for (cudaEvent_t ev : sh->ready) cudaEventDestroy(ev);
  cudaEventDestroy(sh->done);
  delete sh;
}

void launch(Shared* sh, Slot* s);

// Issue one collective for this rank: record its ready event (ranks other
// than 0, whose stream the launch may go on), then leave its buffers and
// stream in the collective's slot. The rank holds the lock only for this
// bookkeeping. The last rank to issue the collective launches it
// (launch, below) after releasing the lock. Returns the sequence number to
// pass to waitLaunched.
ncclResult_t issue(Pending const& p, uint64_t* seqOut) {
  Shared* sh = p.comm->shared;
  int const r = p.comm->rank, n = sh->nRanks;
  int algo = 0, proto = 0;
  if (p.coll != kP2p) {
    ncclResult_t res = chooseAlgoProto(sh, p.coll, p.op, &algo, &proto);
    if (res != ncclSuccess) return res;
  }

  Slot* s;
  {
    NvtxRange range("issue", r);  // ends before launch, which has its own range
    if (r != 0) {
      cudaError_t e = cudaEventRecord(sh->ready[r], p.stream);
      if (e != cudaSuccess) return cudaFail("cudaEventRecord", e);
    }
    std::unique_lock<std::mutex> lk(sh->mu, std::defer_lock);
    lockSpin(lk);
    if (sh->asyncError != ncclSuccess) return fail(sh->asyncError, sh->asyncMsg);
    uint64_t seq = ++sh->nextColl[r];
    *seqOut = seq;
    s = &sh->colls[seq];  // map nodes stay put until every rank has passed
    if (s->arrived == 0) {
      s->coll = p.coll;
      s->dtype = p.dtype;
      s->op = p.op;
      s->count = p.count;
      s->root = p.root;
      s->algo = algo;
      s->proto = proto;
      s->send.assign(n, nullptr);
      s->recv.assign(n, nullptr);
      s->streams.assign(n, nullptr);
      s->p2p.assign(n, {});
    } else if (s->coll != p.coll ||
               (p.coll != kP2p && (s->count != p.count || s->root != p.root || s->dtype != p.dtype || s->op != p.op))) {
      s->mismatch = true;
    }
    for (P2pReq const& q : p.p2p) s->p2p[r].emplace_back(q.send, q.peer, q.buff, q.bytes);
    s->send[r] = p.send;
    s->recv[r] = p.recv;
    s->streams[r] = p.stream;
    if (++s->arrived < n) return ncclSuccess;
  }
  // Last rank. Every rank has arrived, so no thread writes the slot until it
  // is marked launched.
  launch(sh, s);
  return ncclSuccess;
}

// Launch one collective for all ranks on rank 0's stream, from the last
// rank's thread, without holding sh->mu. Each rank recorded its ready event
// before arriving and is blocked in issue/waitLaunched/runOps until the
// collective is marked launched, so it has queued nothing on its stream since.
void launch(Shared* sh, Slot* s) {
  int const n = sh->nRanks;
  NvtxRange range("launch");
  bool same = true;
  for (int i = 1; i < n; i++) same = same && s->streams[i] == s->streams[0];
  cudaStream_t st = s->streams[0];
  ncclResult_t err = ncclSuccess;
  std::string msg;
  if (s->mismatch) {
    err = ncclInvalidUsage;
    msg = "ranks issued different collectives (type, count, root, data type or operator) at the same position";
  } else {
    if (!same)
      for (int i = 1; i < n; i++)
        if (s->streams[i] != st) cudaStreamWaitEvent(st, sh->ready[i], 0);
    if (s->coll == kP2p) {
      // Pair each send with the receive its peer posted for it.
      std::vector<smcclP2pOp> ops;
      for (int src = 0; src < n && err == ncclSuccess; src++)
        for (auto const& q : s->p2p[src]) {
          if (!std::get<0>(q)) continue;
          int const dst = std::get<1>(q);
          void* rb = nullptr;
          size_t rbytes = 0;
          int found = 0;
          for (auto const& w : s->p2p[dst])
            if (!std::get<0>(w) && std::get<1>(w) == src) {
              rb = std::get<2>(w);
              rbytes = std::get<3>(w);
              found++;
            }
          if (found != 1 || rbytes != std::get<3>(q)) {
            err = ncclInvalidUsage;
            msg = "ncclSend from rank " + std::to_string(src) + " to rank " + std::to_string(dst) +
                  (found == 0   ? " has no matching ncclRecv"
                   : found > 1 ? ": more than one send per pair of ranks in a group (not supported)"
                               : ": ncclRecv size differs");
            break;
          }
          ops.push_back({src, dst, std::get<2>(q), rb, std::get<3>(q)});
        }
      // Every receive must have had its send.
      size_t nRecv = 0;
      for (int r = 0; r < n; r++)
        for (auto const& w : s->p2p[r]) nRecv += !std::get<0>(w);
      if (err == ncclSuccess && nRecv != ops.size()) {
        err = ncclInvalidUsage;
        msg = "an ncclRecv has no matching ncclSend";
      }
      if (err == ncclSuccess) {
        NvtxRange enqueueRange("smcclSendRecv");
        std::lock_guard<std::mutex> g(smcclMutex);
        if (smcclSendRecv(sh->comm, (int)ops.size(), ops.data(), 0, st)) {
          err = ncclInternalError;
          msg = std::string("smcclSendRecv: ") + smcclLastError();
        }
      }
    } else {
      NvtxRange enqueueRange("smcclEnqueue");  // includes waiting for smcclMutex
      std::lock_guard<std::mutex> g(smcclMutex);
      if (smcclEnqueue(sh->comm, s->coll, s->algo, s->proto, s->dtype, s->op, s->send.data(), s->recv.data(),
                       s->count, s->root, 0, st)) {
        err = ncclInternalError;
        msg = std::string("smcclEnqueue: ") + smcclLastError();
      }
    }
  }
  if (!same) cudaEventRecord(sh->done, st);
  {
    // Under the lock, so that a rank about to sleep in waitLaunched cannot
    // miss the notification.
    std::lock_guard<std::mutex> lk(sh->mu);
    if (err != ncclSuccess && sh->asyncError == ncclSuccess) {
      sh->asyncError = err;
      sh->asyncMsg = msg;
      sh->failed.store(true, std::memory_order_release);
    }
    s->sameStream = same;
    s->launchStream = st;
    s->launched.store(true, std::memory_order_release);
  }
  sh->cv.notify_all();
}

// Wait until collective `seq` is queued, then order the rank's stream after it
// (nothing to do when it was launched on the rank's own stream).
ncclResult_t waitLaunched(Pending const& p, uint64_t seq) {
  Shared* sh = p.comm->shared;
  NvtxRange range("wait", p.comm->rank);
  bool same = true;
  ncclResult_t err;
  std::string msg;
  {
    std::unique_lock<std::mutex> lk(sh->mu, std::defer_lock);
    lockSpin(lk);
    auto it = sh->colls.find(seq);
    if (it != sh->colls.end()) {
      Slot& s = it->second;
      if (!s.launched.load(std::memory_order_acquire)) {
        lk.unlock();
        spinUntil([&] { return s.launched.load(std::memory_order_acquire); });
        // The launching rank sets launched while holding sh->mu; spin rather
        // than sleep on the mutex until it lets go.
        lockSpin(lk);
        sh->cv.wait(lk, [&] { return s.launched.load(std::memory_order_acquire); });
      }
      same = s.sameStream || s.launchStream == p.stream;
      if (++s.passed == sh->nRanks) sh->colls.erase(it);
    }
    err = sh->asyncError;
    msg = sh->asyncMsg;
  }
  if (!same) {
    // The next record of done needs this rank's next collective, so this wait
    // sees this launch's record or a later one.
    cudaError_t e = cudaStreamWaitEvent(p.stream, sh->done, 0);
    if (e != cudaSuccess) return cudaFail("cudaStreamWaitEvent", e);
  }
  if (err != ncclSuccess) return fail(err, msg);
  return ncclSuccess;
}

// Green contexts in one process: keeps the application's blocking CUDA calls (launcher.cu) apart
// from the launches of one set (the ranks' parts of one collective, or of linked transfers). Such
// a call can wait for every stream of the process while it holds a driver lock that a launch
// needs, so between two launches of a set it would wait for a part that cannot finish. A set waits
// for the calls in progress, and new calls wait for the sets. Sets do not exclude each other.
struct LaunchGate {
  std::mutex mu;
  std::condition_variable cv;
  int calls = 0, sets = 0;
  void enterCall() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return sets == 0; });
    calls++;
  }
  void leaveCall() {
    std::lock_guard<std::mutex> lk(mu);
    if (--calls == 0) cv.notify_all();
  }
  void beginSet() {
    std::unique_lock<std::mutex> lk(mu);
    sets++;
    cv.wait(lk, [&] { return calls == 0; });
  }
  void endSet() {
    std::lock_guard<std::mutex> lk(mu);
    if (--sets == 0) cv.notify_all();
  }
};
LaunchGate launchGate;
thread_local bool launchingSet = false;  // this thread launches parts of a set: its own calls pass
thread_local int blockingDepth = 0;

// One rank's part of a collective's set, from the meeting to the end of its launch (also on error).
struct SetPart {
  Shared* sh = nullptr;
  uint64_t target = 0;
  void open(Shared* s, uint64_t t) {
    sh = s;
    target = t;
    launchingSet = true;
  }
  ~SetPart() {
    if (!sh) return;
    launchingSet = false;
    if (sh->partsLaunched.fetch_add(1, std::memory_order_acq_rel) + 1 == target) launchGate.endSet();
  }
};

// Point-to-point with green contexts in one process. Ranks linked by transfers launch together,
// once all of them have issued their calls: for a send and its receive, two ranks; for a ring in
// one group call, every rank. Waiting for a rank's own peers only is not enough: rank 0's kernel
// would wait for rank 1's, which is held back by rank 2, and rank 2 can be in a CUDA call that
// waits for every stream of the process (cudaMemcpy of pageable memory), rank 0's included. The
// last rank to arrive launches every linked rank's part in that rank's green context; only then
// do the ranks' own streams wait for their parts, so no such call ever waits for a part that
// has not been launched. Some calls (cudaFree) wait for the whole GPU and hold a lock that a launch
// needs, so no blocking call may run between the launches of one set either: the launcher's
// versions of these calls go through launchGate (smcclBlockingCall). An application started without
// the launcher must not make them while another rank sends or receives.
ncclResult_t runP2pGreen(Shared* sh, int r, std::vector<smcclP2pOp> ops, cudaStream_t stream) {
  char const* pc = getenv("SMCCL_P2P_CHANNELS");
  if (pc && *pc && atoi(pc) <= 0) return fail(ncclInvalidUsage, "no p2p connections: SMCCL_P2P_CHANNELS=0");
  int const n = sh->nRanks;
  P2pItem mine;
  mine.ops = std::move(ops);
  mine.stream = stream;
  std::vector<int> linked;  // the ranks to launch, if this rank is the last of them to arrive
  std::string sizes;
  {
    NvtxRange range("issue", r);
    std::lock_guard<std::mutex> lk(sh->p2pMu);
    for (auto const& o : mine.ops)
      mine.seq.push_back(o.src == o.dst ? 0 : ++(o.src == r ? sh->p2pSends : sh->p2pRecvs)[o.src * n + o.dst]);
    sh->p2pItems[r] = &mine;
    std::vector<char> seen(n, 0);
    linked.push_back(r);
    seen[r] = 1;
    for (size_t i = 0; i < linked.size(); i++) {
      P2pItem const& a = *sh->p2pItems[linked[i]];
      bool complete = true;
      for (size_t j = 0; j < a.ops.size() && complete; j++) {
        smcclP2pOp const& o = a.ops[j];
        if (o.src == o.dst) continue;
        int const peer = o.src == linked[i] ? o.dst : o.src;
        P2pItem const* b = sh->p2pItems[peer];
        complete = false;
        for (size_t k = 0; b && k < b->ops.size() && !complete; k++)
          if (b->ops[k].src == o.src && b->ops[k].dst == o.dst && b->seq[k] == a.seq[j]) {
            complete = true;
            if (b->ops[k].bytes != o.bytes)
              sizes = "ncclSend from rank " + std::to_string(o.src) + " to rank " + std::to_string(o.dst) +
                      ": ncclRecv size differs";
          }
        if (complete && !seen[peer]) {
          seen[peer] = 1;
          linked.push_back(peer);
        }
      }
      if (!complete) {  // a linked rank has not arrived: it will launch
        linked.clear();
        break;
      }
    }
  }
  if (linked.empty()) {
    NvtxRange range("wait", r);
    waitUntil([&] { return mine.launched.load(std::memory_order_acquire); });
    return mine.res == ncclSuccess ? ncclSuccess : fail(mine.res, mine.err);
  }
  // Every linked rank's thread is waiting (above) until its item is marked launched.
  NvtxRange range("launch", r);
  std::vector<P2pItem*> items;
  for (int q : linked) items.push_back(sh->p2pItems[q]);
  ncclResult_t res = sizes.empty() ? ncclSuccess : fail(ncclInvalidUsage, sizes);
  launchGate.beginSet();
  launchingSet = true;
  for (size_t i = 0; i < linked.size() && res == ncclSuccess; i++) {
    GreenRank& g = sh->green->ranks[sh->rootRank[linked[i]]];
    cudaError_t e;
    if ((e = cudaEventRecord(g.ready, items[i]->stream)) != cudaSuccess ||
        (e = cudaStreamWaitEvent(g.stream, g.ready, 0)) != cudaSuccess)
      res = cudaFail("ordering a point-to-point launch", e);
    else if (smcclSendRecvRank(sh->comm, linked[i], (int)items[i]->ops.size(), items[i]->ops.data(), 0, g.stream))
      res = fail(ncclInternalError, std::string("smcclSendRecvRank: ") + smcclLastError());
    else if ((e = cudaEventRecord(g.done, g.stream)) != cudaSuccess)
      res = cudaFail("cudaEventRecord", e);
  }
  launchingSet = false;
  launchGate.endSet();
  for (size_t i = 0; i < linked.size() && res == ncclSuccess; i++) {
    cudaError_t e = cudaStreamWaitEvent(items[i]->stream, sh->green->ranks[sh->rootRank[linked[i]]].done, 0);
    if (e != cudaSuccess) res = cudaFail("cudaStreamWaitEvent", e);
  }
  std::string const err = res == ncclSuccess ? "" : lastError;
  {
    std::lock_guard<std::mutex> lk(sh->p2pMu);
    for (int q : linked) sh->p2pItems[q] = nullptr;
  }
  for (P2pItem* it : items) {
    if (it == &mine) continue;
    it->res = res;
    it->err = err;
    it->launched.store(true, std::memory_order_release);  // its thread may return, and *it end, from here on
  }
  return res;
}

// SMCCL_GREEN_CTX: this rank launches its own part of the collective in its
// green context, ordered after p.stream, once every rank has arrived, so that
// no kernel waits on work that a rank has not queued yet: a rank still in its
// own code could be in a CUDA call that waits for the GPU (cudaMalloc does on
// some systems), behind a kernel spinning on that rank.
ncclResult_t runRank(Pending const& p) {
  Shared* sh = p.comm->shared;
  int const r = p.comm->rank;
  if (sh->failed.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(sh->mu);
    return fail(sh->asyncError, sh->asyncMsg);
  }
  if (p.coll == kP2p) {
    // This rank's sends and receives: only its peers take part, as in NCCL; the kernels meet on
    // the p2p connectors. SMCCL_PROCS: launched at once, with no meeting on the host (each
    // process's blocking CUDA calls wait for its own work only, under MPS). Green contexts in one
    // process: runP2pGreen. Two transfers to one peer in a group are not supported
    // (smcclSendRecvRank).
    std::vector<smcclP2pOp> ops;
    void* selfSend = nullptr;
    bool hasSelfSend = false;
    for (P2pReq const& q : p.p2p)
      if (q.send && q.peer == r) {
        selfSend = q.buff;
        hasSelfSend = true;
      }
    for (P2pReq const& q : p.p2p) {
      if (q.peer == r) {
        // A send to itself and the receive from itself are one copy.
        if (q.send) continue;
        if (!hasSelfSend) return fail(ncclInvalidUsage, "ncclRecv from this rank itself without the matching ncclSend");
        ops.push_back(smcclP2pOp{r, r, selfSend, q.buff, q.bytes});
        continue;
      }
      ops.push_back(q.send ? smcclP2pOp{r, q.peer, q.buff, nullptr, q.bytes}
                           : smcclP2pOp{q.peer, r, nullptr, q.buff, q.bytes});
    }
    // smcclSendRecvRank needs both buffers non-null; the other side's is never read.
    for (auto& o : ops) {
      if (!o.sendbuff) o.sendbuff = o.recvbuff;
      if (!o.recvbuff) o.recvbuff = (void*)o.sendbuff;
    }
    if (!sh->proc) return runP2pGreen(sh, r, std::move(ops), p.stream);
    NvtxRange range("smcclSendRecvRank", r);
    cudaStream_t st = p.stream;
    GreenRank* g = sh->green ? &sh->green->ranks[sh->rootRank[r]] : nullptr;
    cudaError_t e;
    if (g) {
      if ((e = cudaEventRecord(g->ready, p.stream)) != cudaSuccess) return cudaFail("cudaEventRecord", e);
      if ((e = cudaStreamWaitEvent(g->stream, g->ready, 0)) != cudaSuccess) return cudaFail("cudaStreamWaitEvent", e);
      st = g->stream;
    }
    if (smcclSendRecvRank(sh->comm, r, (int)ops.size(), ops.data(), 0, st))
      return fail(ncclInternalError, std::string("smcclSendRecvRank: ") + smcclLastError());
    if (g) {
      if ((e = cudaEventRecord(g->done, g->stream)) != cudaSuccess) return cudaFail("cudaEventRecord", e);
      if ((e = cudaStreamWaitEvent(p.stream, g->done, 0)) != cudaSuccess) return cudaFail("cudaStreamWaitEvent", e);
    }
    return ncclSuccess;
  }
  int algo, proto;
  ncclResult_t res = chooseAlgoProto(sh, p.coll, p.op, &algo, &proto);
  if (res != ncclSuccess) return res;
  SetPart partOf;
  if (!(sh->proc && !sh->green && !procMeetEnabled())) {
    // Wait until every rank has issued this collective. A rank's arrival k
    // follows its passing barrier k-1, so once n*k arrivals are counted every
    // rank has made exactly k. SMCCL_PROCS: the count is in the segment.
    NvtxRange range("arrive", r);
    uint64_t target = ++sh->rankArrivals[r] * sh->nRanks;
    if (sh->proc) {
      uint64_t* a = &sh->proc->shm->arrivals;
      __atomic_fetch_add(a, 1ull, __ATOMIC_ACQ_REL);
      waitUntil([&] { return aload(a) >= target; });
    } else {
      uint64_t const k = target / sh->nRanks;
      if (sh->arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == target) {
        launchGate.beginSet();
        sh->setsOpen.store(k, std::memory_order_release);
      } else {
        waitUntil([&] { return sh->setsOpen.load(std::memory_order_acquire) >= k; });
      }
      partOf.open(sh, target);
    }
  }
  NvtxRange range("launch", r);
  if (!sh->green) {
    // SMCCL_PROCS without green contexts: straight onto the caller's stream.
    NvtxRange enqueueRange("smcclEnqueue", r);
    if (smcclEnqueueRank(sh->comm, r, p.coll, algo, proto, p.dtype, p.op, p.send, p.recv, p.count, p.root, 0,
                         p.stream))
      return fail(ncclInternalError, std::string("smcclEnqueueRank: ") + smcclLastError());
    return ncclSuccess;
  }
  GreenRank& g = sh->green->ranks[sh->rootRank[r]];
  cudaError_t e;
  if ((e = cudaEventRecord(g.ready, p.stream)) != cudaSuccess) return cudaFail("cudaEventRecord", e);
  if ((e = cudaStreamWaitEvent(g.stream, g.ready, 0)) != cudaSuccess) return cudaFail("cudaStreamWaitEvent", e);
  {
    NvtxRange enqueueRange("smcclEnqueue", r);
    if (smcclEnqueueRank(sh->comm, r, p.coll, algo, proto, p.dtype, p.op, p.send, p.recv, p.count, p.root, 0,
                         g.stream))
      return fail(ncclInternalError, std::string("smcclEnqueueRank: ") + smcclLastError());
  }
  if ((e = cudaEventRecord(g.done, g.stream)) != cudaSuccess) return cudaFail("cudaEventRecord", e);
  if ((e = cudaStreamWaitEvent(p.stream, g.done, 0)) != cudaSuccess) return cudaFail("cudaStreamWaitEvent", e);
  return ncclSuccess;
}

// A group call issues all its collectives before waiting for any. With green
// contexts, each rank launches its own part instead, in communicator creation
// order, unless some collective is on stream 0. With SMCCL_PROCS, always (a
// process's stream 0 is its own).
ncclResult_t runOps(std::vector<Pending> const& opsIn) {
  // A rank's point-to-point calls on one communicator become one item, at the
  // position of the first of them.
  std::vector<Pending> ops;
  std::map<ncclComm_t, size_t> p2pAt;
  for (Pending const& p : opsIn) {
    if (p.coll != kP2p) {
      ops.push_back(p);
      continue;
    }
    auto it = p2pAt.find(p.comm);
    if (it == p2pAt.end()) {
      p2pAt[p.comm] = ops.size();
      ops.push_back(p);
    } else {
      Pending& q = ops[it->second];
      q.p2p.insert(q.p2p.end(), p.p2p.begin(), p.p2p.end());
      if (q.stream != p.stream)
        return fail(ncclInvalidUsage, "ncclSend/ncclRecv of one group on one communicator need one stream");
    }
  }
  bool green = !ops.empty();
  for (Pending const& p : ops)
    green = green && (p.comm->shared->proc || (p.comm->shared->green && p.stream != nullptr));
  if (green) {
    std::vector<Pending> sorted(ops);
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](Pending const& a, Pending const& b) { return a.comm->shared->id < b.comm->shared->id; });
    for (Pending const& p : sorted) {
      ncclResult_t r = runRank(p);
      if (r != ncclSuccess) return r;
    }
    return ncclSuccess;
  }
  std::vector<uint64_t> seqs(ops.size());
  for (size_t i = 0; i < ops.size(); i++) {
    ncclResult_t r = issue(ops[i], &seqs[i]);
    if (r != ncclSuccess) return r;
  }
  for (size_t i = 0; i < ops.size(); i++) {
    ncclResult_t r = waitLaunched(ops[i], seqs[i]);
    if (r != ncclSuccess) return r;
  }
  return ncclSuccess;
}

ncclResult_t collective(ncclComm_t comm, int coll, void const* send, void* recv, size_t count,
                        ncclDataType_t datatype, ncclRedOp_t op, int root, cudaStream_t stream) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  if (smcclTypeSize(datatype) == 0) return fail(ncclInvalidArgument, "unsupported data type");
  if ((int)op < 0 || (int)op >= ncclNumOps)
    return fail(ncclInvalidArgument, "unsupported reduction operator (smccl has the built-in ones only)");
  if (root < 0 || root >= comm->shared->nRanks) return fail(ncclInvalidArgument, "root out of range");
  Pending p{comm, coll, (int)datatype, (int)op, send, recv, count, root, stream};
  if (groupDepth > 0) {
    groupOps.push_back(p);
    return ncclSuccess;
  }
  return runOps({p});
}

// ----------------------------------------------------------------------------- device API
//
// NCCL's device API addresses a peer's copy of a window as
//   lsaFlatBase + lsaRank(peer) * stride4G * 4 GiB + offset
// (nccl_device/impl/core__funcs.h), so the windows of the ranks of an LSA
// team (a node) must sit in one virtual address range at a fixed stride. As
// NCCL does, ncclMemAlloc allocates with the CUDA VMM API, and registration
// maps each rank's physical memory a second time, into its slot of a range
// reserved for the team. Thread mode only: the ranks share one address space,
// so every rank's allocation handle is valid in the thread that maps it.

// One ncclMemAlloc allocation: its physical memory and mapped size.
struct VmmAlloc {
  CUmemGenericAllocationHandle h;
  size_t size;
};
std::mutex vmmMu;
std::map<uintptr_t, VmmAlloc> vmmAllocs;  // by base address

CUmemAllocationProp vmmProp() {
  CUmemAllocationProp p = {};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  // Exportable as a file descriptor: with a process per rank, peers import it (procSymRegister).
  p.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  int dev = 0;
  cudaGetDevice(&dev);
  p.location.id = dev;
  return p;
}

size_t vmmGranularity() {
  static size_t g = [] {
    CUmemAllocationProp p = vmmProp();
    size_t v = 0;
    cuMemGetAllocationGranularity(&v, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    return v ? v : (size_t)2 << 20;
  }();
  return g;
}

ncclResult_t vmmMap(CUdeviceptr va, size_t size, CUmemGenericAllocationHandle h) {
  CUresult r = cuMemMap(va, size, 0, h, 0);
  if (r != CUDA_SUCCESS) return cuFail("cuMemMap", r);
  CUmemAccessDesc a = {};
  a.location = vmmProp().location;
  a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  r = cuMemSetAccess(va, size, &a, 1);
  return r == CUDA_SUCCESS ? ncclSuccess : cuFail("cuMemSetAccess", r);
}

ncclResult_t vmmAlloc(size_t size, void** ptr) {
  cudaFree(nullptr);  // the primary context, current in this thread
  size_t g = vmmGranularity();
  size_t sz = (std::max<size_t>(size, 1) + g - 1) / g * g;
  CUmemAllocationProp p = vmmProp();
  CUmemGenericAllocationHandle h;
  CUresult r = cuMemCreate(&h, sz, &p, 0);
  if (r != CUDA_SUCCESS) return cuFail("cuMemCreate", r);
  CUdeviceptr va;
  r = cuMemAddressReserve(&va, sz, g, 0, 0);
  if (r != CUDA_SUCCESS) {
    cuMemRelease(h);
    return cuFail("cuMemAddressReserve", r);
  }
  ncclResult_t res = vmmMap(va, sz, h);
  if (res != ncclSuccess) {
    cuMemAddressFree(va, sz);
    cuMemRelease(h);
    return res;
  }
  std::lock_guard<std::mutex> lk(vmmMu);
  vmmAllocs[(uintptr_t)va] = {h, sz};
  *ptr = (void*)va;
  return ncclSuccess;
}

ncclResult_t vmmFree(void* ptr) {
  VmmAlloc a;
  {
    std::lock_guard<std::mutex> lk(vmmMu);
    auto it = vmmAllocs.find((uintptr_t)ptr);
    if (it == vmmAllocs.end()) return fail(ncclInvalidArgument, "ncclMemFree: not an ncclMemAlloc pointer");
    a = it->second;
    vmmAllocs.erase(it);
  }
  cuMemUnmap((CUdeviceptr)ptr, a.size);
  cuMemAddressFree((CUdeviceptr)ptr, a.size);
  cuMemRelease(a.h);
  return ncclSuccess;
}

// The allocation that contains p: its base and VmmAlloc.
bool vmmFind(void const* p, uintptr_t* base, VmmAlloc* a) {
  std::lock_guard<std::mutex> lk(vmmMu);
  auto it = vmmAllocs.upper_bound((uintptr_t)p);
  if (it == vmmAllocs.begin()) return false;
  --it;
  if ((uintptr_t)p >= it->first + it->second.size) return false;
  *base = it->first;
  *a = it->second;
  return true;
}

// The k-th call of every rank of comm meets here. The last rank to arrive runs
// last(in, out) under the communicator's lock (in[r]: what rank r passed; out[r]:
// what rank r gets back) and wakes the others. A collective host call, as
// ncclCommWindowRegister and ncclDevCommCreate are in NCCL.
template <typename F>
ncclResult_t meetAll(ncclComm_t comm, void* in, void** out, F last) {
  Shared* sh = comm->shared;
  int const r = comm->rank, n = sh->nRanks;
  std::unique_lock<std::mutex> lk(sh->mu);
  uint64_t const seq = sh->nextMeet[r]++;
  Shared::Meet& m = sh->meets[seq];  // std::map: the reference stays valid
  if (m.in.empty()) {
    m.in.assign(n, nullptr);
    m.out.assign(n, nullptr);
  }
  m.in[r] = in;
  if (++m.arrived == n) {
    m.res = last(m.in, m.out);
    m.done = true;
    sh->cv.notify_all();
  } else {
    sh->cv.wait(lk, [&] { return m.done; });
  }
  ncclResult_t res = m.res;
  if (out) *out = m.out[r];
  if (++m.left == n) sh->meets.erase(seq);
  return res;
}

// The address range of one LSA team (node): its ranks' allocations mapped at
// base + lsaRank * stride, stride a multiple of 4 GiB.
struct SymRange {
  CUdeviceptr base = 0;
  size_t stride = 0;
  int n = 0;
  std::vector<size_t> sizes;  // mapped bytes per slot
  // Process per rank: this process's own range; the peers' allocations it imported.
  bool proc = false;
  std::vector<CUmemGenericAllocationHandle> imported;
};

// ---- process per rank: file descriptors of VMM allocations over Unix datagram sockets
// (SCM_RIGHTS), in the abstract namespace, named after the communicator, meeting and rank.

int udsBind(std::string const& name) {
  int s = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (s < 0) return -1;
  sockaddr_un a = {};
  a.sun_family = AF_UNIX;
  size_t const len = std::min(name.size(), sizeof(a.sun_path) - 2);
  memcpy(a.sun_path + 1, name.data(), len);  // sun_path[0] = 0: abstract
  if (bind(s, (sockaddr*)&a, (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + len)) != 0) {
    close(s);
    return -1;
  }
  return s;
}

bool udsSendFd(int s, std::string const& to, int fd, int rank) {
  sockaddr_un a = {};
  a.sun_family = AF_UNIX;
  size_t const len = std::min(to.size(), sizeof(a.sun_path) - 2);
  memcpy(a.sun_path + 1, to.data(), len);
  iovec io = {&rank, sizeof(rank)};
  char ctl[CMSG_SPACE(sizeof(int))] = {};
  msghdr m = {};
  m.msg_name = &a;
  m.msg_namelen = (socklen_t)(offsetof(sockaddr_un, sun_path) + 1 + len);
  m.msg_iov = &io;
  m.msg_iovlen = 1;
  m.msg_control = ctl;
  m.msg_controllen = sizeof(ctl);
  cmsghdr* c = CMSG_FIRSTHDR(&m);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &fd, sizeof(int));
  return sendmsg(s, &m, 0) == (ssize_t)sizeof(rank);
}

bool udsRecvFd(int s, int* rank, int* fd) {
  iovec io = {rank, sizeof(*rank)};
  char ctl[CMSG_SPACE(sizeof(int))] = {};
  msghdr m = {};
  m.msg_iov = &io;
  m.msg_iovlen = 1;
  m.msg_control = ctl;
  m.msg_controllen = sizeof(ctl);
  if (recvmsg(s, &m, 0) != (ssize_t)sizeof(*rank)) return false;
  cmsghdr* c = CMSG_FIRSTHDR(&m);
  if (!c || c->cmsg_type != SCM_RIGHTS) return false;
  memcpy(fd, CMSG_DATA(c), sizeof(int));
  return true;
}

// Every rank of the communicator arrives at barrier b of its device API meetings.
void procBarrier(ProcComm* pc, uint64_t b) {
  uint64_t* a = &pc->shm->meetArrivals;
  __atomic_fetch_add(a, 1ull, __ATOMIC_ACQ_REL);
  uint64_t const target = b * (uint64_t)pc->nRanks;
  waitUntil([&] { return aload(a) >= target; });
}

struct HostWin;
ncclResult_t windowDescriptor(ncclComm_t comm, HostWin* hw, size_t off, int flags);

// A registered window (or a device communicator's resource window) of one rank.
struct HostWin {
  std::shared_ptr<SymRange> range;  // shared by the ranks of the node
  ncclWindow_vidmem* dev = nullptr;  // the ncclWindow_t the kernels get (device memory)
  void* user = nullptr;
  size_t size = 0;
  // Set by windowDescriptor, for the host-side pointer queries (ncclGet{Lsa,Peer}DevicePointer):
  char* flatBase = nullptr;  // lsaRank 0's copy of the window; lsaRank i's is at + i * range->stride
  int worldRank = 0, localRanks = 1;
};

// The device descriptor of this rank's window (the ncclWindow_t its kernels get).
ncclResult_t windowDescriptor(ncclComm_t comm, HostWin* hw, size_t off, int flags) {
  int const L = comm->shared->localRanks, r = comm->rank;
  ncclWindow_vidmem w;
  memset(&w, 0, sizeof(w));
  w.winHost = hw;
  w.lsaFlatBase = (char*)hw->range->base + off;
  w.lsaRank = r % L;
  w.worldRank = r;
  w.stride4G = (uint32_t)(hw->range->stride >> 32);
  w.winFlags = (uint32_t)flags;
  hw->flatBase = (char*)w.lsaFlatBase;
  hw->worldRank = r;
  hw->localRanks = L;
  cudaError_t e = cudaMalloc(&hw->dev, sizeof(w));
  if (e == cudaSuccess) e = cudaMemcpy(hw->dev, &w, sizeof(w), cudaMemcpyHostToDevice);
  // A copy from pageable memory may return before its DMA has finished, and a caller's zeroing
  // (ncclDevCommCreate's barrier state) may still be in flight: finish this rank's device work
  // before the ranks part. No kernel of the application runs now: every rank is in this call.
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  return e == cudaSuccess ? ncclSuccess : cudaFail("window descriptor", e);
}

// Process per rank: every rank of the node imports the others' allocations (file descriptors
// over Unix sockets) and maps them, with its own, into a range of its own address space.
// Collective. Every rank decides success from the same shared data, so none waits for a
// descriptor that a failed rank will not send.
ncclResult_t procSymRegister(ncclComm_t comm, void* buff, size_t size, int flags, HostWin** out) {
  Shared* sh = comm->shared;
  ProcComm* pc = sh->proc.get();
  int const n = sh->nRanks, L = sh->localRanks, r = comm->rank, node = r / L, lr = r % L;
  uintptr_t base = 0;
  VmmAlloc a{};
  bool const ok = vmmFind(buff, &base, &a);
  size_t const off = (uintptr_t)buff - base;
  uint64_t const k = pc->nextMeet++;
  int const par = (int)(k % 2);
  std::string const prefix = "smccl" + pc->name + ":" + std::to_string(k) + ":";
  int const sock = udsBind(prefix + std::to_string(r));
  if (sock >= 0) {
    timeval tv = {60, 0};  // a peer that never sends: fail instead of hanging
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }
  pc->shm->meetSize[par][r] = (ok && sock >= 0) ? a.size : 0;
  pc->shm->meetOff[par][r] = off;
  procBarrier(pc, 2 * k + 1);  // every rank's socket exists and its entries are written

  ncclResult_t res = ncclSuccess;
  for (int i = 0; i < n && res == ncclSuccess; i++) {
    if (pc->shm->meetSize[par][i] == 0)
      res = fail(ncclInvalidArgument, "window buffer of rank " + std::to_string(i) +
                                          " was not allocated with ncclMemAlloc, or its socket failed");
    else if (pc->shm->meetOff[par][i] != pc->shm->meetOff[par][0])
      res = fail(ncclInvalidArgument, "window buffers at different offsets in their ncclMemAlloc allocations");
  }
  auto rg = std::make_shared<SymRange>();
  rg->proc = true;
  rg->n = L;
  if (res == ncclSuccess) {
    std::vector<CUmemGenericAllocationHandle> h(L);
    h[lr] = a.h;
    int fd = -1;
    CUresult cr = cuMemExportToShareableHandle(&fd, a.h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    if (cr != CUDA_SUCCESS) res = cuFail("cuMemExportToShareableHandle", cr);
    // Send even after a failure would be pointless; peers then time out (60 s) and fail too.
    for (int i = 0; i < L && res == ncclSuccess; i++)
      if (i != lr && !udsSendFd(sock, prefix + std::to_string(node * L + i), fd, r))
        res = fail(ncclSystemError, std::string("sending a window handle: ") + strerror(errno));
    for (int got = 0; got < L - 1 && res == ncclSuccess; got++) {
      int pr = -1, pfd = -1;
      if (!udsRecvFd(sock, &pr, &pfd) || pr < node * L || pr >= (node + 1) * L) {
        res = fail(ncclSystemError, "receiving a window handle from a peer failed or timed out");
        break;
      }
      CUmemGenericAllocationHandle ih;
      cr = cuMemImportFromShareableHandle(&ih, (void*)(uintptr_t)pfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      close(pfd);
      if (cr != CUDA_SUCCESS) {
        res = cuFail("cuMemImportFromShareableHandle", cr);
        break;
      }
      h[pr % L] = ih;
      rg->imported.push_back(ih);
    }
    if (fd >= 0) close(fd);
    if (res == ncclSuccess) {
      size_t maxSize = 0;
      for (int i = 0; i < L; i++) maxSize = std::max<size_t>(maxSize, pc->shm->meetSize[par][node * L + i]);
      size_t const G4 = (size_t)1 << 32;
      rg->stride = (maxSize + G4 - 1) / G4 * G4;
      cr = cuMemAddressReserve(&rg->base, rg->stride * L, vmmGranularity(), 0, 0);
      if (cr != CUDA_SUCCESS) res = cuFail("cuMemAddressReserve (window)", cr);
      for (int i = 0; i < L && res == ncclSuccess; i++) {
        size_t const sz = pc->shm->meetSize[par][node * L + i];
        res = vmmMap(rg->base + i * rg->stride, sz, h[i]);
        if (res == ncclSuccess) rg->sizes.push_back(sz);
      }
    }
  }
  if (sock >= 0) close(sock);
  auto* hw = new HostWin();
  hw->range = rg;
  hw->user = buff;
  hw->size = size;
  if (res == ncclSuccess) res = windowDescriptor(comm, hw, off, flags);
  procBarrier(pc, 2 * k + 2);  // every rank has mapped its range and written its descriptor
  if (res != ncclSuccess) {
    for (size_t i = 0; i < rg->sizes.size(); i++) cuMemUnmap(rg->base + i * rg->stride, rg->sizes[i]);
    if (rg->base) cuMemAddressFree(rg->base, rg->stride * L);
    for (auto ih : rg->imported) cuMemRelease(ih);
    if (hw->dev) cudaFree(hw->dev);
    delete hw;
    return res;
  }
  *out = hw;
  return ncclSuccess;
}

// Collective: every rank of comm registers buff (from ncclMemAlloc, the same
// offset within its allocation on every rank). Fills *out with this rank's window.
ncclResult_t symRegister(ncclComm_t comm, void* buff, size_t size, int flags, HostWin** out) {
  Shared* sh = comm->shared;
  if (sh->proc) return procSymRegister(comm, buff, size, flags, out);
  struct Contrib {
    VmmAlloc a;
    size_t off;
    bool ok;
  } c{};
  uintptr_t base = 0;
  c.ok = vmmFind(buff, &base, &c.a);
  c.off = (uintptr_t)buff - base;
  int const L = sh->localRanks;
  void* got = nullptr;
  ncclResult_t res = meetAll(comm, &c, &got, [&](std::vector<void*>& in, std::vector<void*>& outs) -> ncclResult_t {
    int const n = (int)in.size();
    for (int i = 0; i < n; i++) {
      auto* ci = (Contrib*)in[i];
      if (!ci->ok)
        return fail(ncclInvalidArgument, "window buffer of rank " + std::to_string(i) +
                                             " was not allocated with ncclMemAlloc (smccl maps it into a "
                                             "symmetric range)");
      if (ci->off != ((Contrib*)in[0])->off)
        return fail(ncclInvalidArgument, "window buffers at different offsets in their ncclMemAlloc allocations");
    }
    for (int node = 0; node < n / L; node++) {
      auto rg = std::make_shared<SymRange>();
      size_t maxSize = 0;
      for (int i = 0; i < L; i++) maxSize = std::max(maxSize, ((Contrib*)in[node * L + i])->a.size);
      size_t const G4 = (size_t)1 << 32;
      rg->stride = (maxSize + G4 - 1) / G4 * G4;
      rg->n = L;
      CUresult cr = cuMemAddressReserve(&rg->base, rg->stride * L, vmmGranularity(), 0, 0);
      if (cr != CUDA_SUCCESS) return cuFail("cuMemAddressReserve (window)", cr);
      for (int i = 0; i < L; i++) {
        Contrib* ci = (Contrib*)in[node * L + i];
        ncclResult_t e = vmmMap(rg->base + i * rg->stride, ci->a.size, ci->a.h);
        if (e != ncclSuccess) return e;
        rg->sizes.push_back(ci->a.size);
      }
      for (int i = 0; i < L; i++) outs[node * L + i] = new std::shared_ptr<SymRange>(rg);
    }
    return ncclSuccess;
  });
  if (res != ncclSuccess) return res;
  auto* hw = new HostWin();
  auto* rgp = (std::shared_ptr<SymRange>*)got;
  hw->range = *rgp;
  delete rgp;
  hw->user = buff;
  hw->size = size;
  ncclResult_t e = windowDescriptor(comm, hw, c.off, flags);
  // Meet again after every rank's blocking CUDA calls (cudaMalloc, cudaMemcpy): a rank that
  // returned first could otherwise launch a kernel that spins in an LSA barrier on a rank still
  // inside such a call, which (one shared context) waits for that kernel: a deadlock.
  ncclResult_t res2 = meetAll(comm, nullptr, nullptr,
                              [](std::vector<void*>&, std::vector<void*>&) { return ncclSuccess; });
  if (e != ncclSuccess) {
    delete hw;
    return e;
  }
  if (res2 != ncclSuccess) return res2;
  *out = hw;
  return ncclSuccess;
}

// Collective: the ranks deregister their windows of one symRegister. Thread mode: the last
// unmaps the node ranges; process per rank: each unmaps its own range and drops its imports.
ncclResult_t symDeregister(ncclComm_t comm, HostWin* hw) {
  ncclResult_t res = ncclSuccess;
  if (comm->shared->proc) {
    ProcComm* pc = comm->shared->proc.get();
    uint64_t const k = pc->nextMeet++;
    procBarrier(pc, 2 * k + 1);  // no rank uses the windows any more
    SymRange* rg = hw->range.get();
    for (size_t i = 0; i < rg->sizes.size(); i++) cuMemUnmap(rg->base + i * rg->stride, rg->sizes[i]);
    cuMemAddressFree(rg->base, rg->stride * rg->n);
    for (auto ih : rg->imported) cuMemRelease(ih);
    cudaFree(hw->dev);
    delete hw;
    procBarrier(pc, 2 * k + 2);
    return ncclSuccess;
  }
  res = meetAll(comm, hw, nullptr, [&](std::vector<void*>& in, std::vector<void*>&) -> ncclResult_t {
    std::vector<SymRange*> done;
    for (void* p : in) {
      SymRange* rg = ((HostWin*)p)->range.get();
      if (std::find(done.begin(), done.end(), rg) != done.end()) continue;
      done.push_back(rg);
      for (int i = 0; i < rg->n; i++) cuMemUnmap(rg->base + i * rg->stride, rg->sizes[i]);
      cuMemAddressFree(rg->base, rg->stride * rg->n);
    }
    return ncclSuccess;
  });
  cudaFree(hw->dev);
  delete hw;
  return res;
}

// ncclDevCommCreate's per-rank state, found again by ncclDevCommDestroy.
struct DevCommState {
  HostWin* resource = nullptr;
  void* buffer = nullptr;  // ncclMemAlloc'ed resource buffer
};
std::mutex devCommMu;
std::map<void*, DevCommState> devComms;  // by the resource window's device descriptor
std::map<void*, HostWin*> userWindows;   // ncclCommWindowRegister windows, by ncclWindow_t

}  // namespace

extern "C" {

ncclResult_t ncclGetVersion(int* version) {
  *version = NCCL_VERSION_CODE;
  return ncclSuccess;
}

const char* ncclGetErrorString(ncclResult_t result) {
  switch (result) {
  case ncclSuccess: return "no error";
  case ncclUnhandledCudaError: return "unhandled cuda error";
  case ncclSystemError: return "unhandled system error";
  case ncclInternalError: return "internal error";
  case ncclInvalidArgument: return "invalid argument";
  case ncclInvalidUsage: return "invalid usage";
  default: return "unknown result code";
  }
}

const char* ncclGetLastError(ncclComm_t) { return lastError.c_str(); }

// With NCCL_COMM_ID set, every caller gets the same id, as in NCCL; otherwise
// a random one, which the application must share among its ranks.
ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  memset(id->internal, 0, sizeof(id->internal));
  char const* commId = getenv("NCCL_COMM_ID");
  if (commId && *commId) {
    strncpy(id->internal, commId, sizeof(id->internal) - 1);
    return ncclSuccess;
  }
  std::random_device rd;
  for (size_t i = 0; i < sizeof(id->internal); i++) id->internal[i] = (char)rd();
  return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank) {
  NvtxRange range("ncclCommInitRank", rank);
  if (nranks < 1 || rank < 0 || rank >= nranks) return fail(ncclInvalidArgument, "rank or nranks out of range");
  if (procsEnabled()) return procInitRank(comm, nranks, commId, rank);
  std::string key(commId.internal, sizeof(commId.internal));
  std::unique_lock<std::mutex> lk(initMutex);
  InitSlot& s = inits[key];
  if (s.nRanks == 0) {
    s.nRanks = nranks;
    s.seen.assign(nranks, 0);
  }
  if (s.nRanks != nranks) return fail(ncclInvalidUsage, "ranks passed different nranks for one unique id");
  if (s.seen[rank]++) return fail(ncclInvalidUsage, "rank " + std::to_string(rank) + " initialized twice");
  if (++s.arrived == nranks) {
    smcclConfig cfg = initConfig(nranks);
    smcclComm_t sc = nullptr;
    int ret;
    {
      std::lock_guard<std::mutex> g(smcclMutex);
      ret = smcclCommCreate(&sc, &cfg);
    }
    if (ret) {
      s.result = ncclInternalError;
      s.error = std::string("smcclCommCreate: ") + smcclLastError();
    } else if ((s.result = makeShared(sc, nranks, &s.shared)) != ncclSuccess) {
      s.error = lastError;
    } else {
      for (int i = 0; i < nranks; i++) s.shared->rootRank.push_back(i);
      if (greenEnabled() && nranks > 1 &&
          ((s.result = greenCreate(nranks, cfg.nChannels, -1, &s.shared->green)) != ncclSuccess ||
           (s.result = connectP2pGreen(s.shared)) != ncclSuccess))
        s.error = lastError;
    }
    s.done = true;
    initCv.notify_all();
  }
  initCv.wait(lk, [&] { return s.done; });
  ncclResult_t r = s.result;
  std::string err = s.error;
  Shared* sh = s.shared;
  if (++s.taken == nranks) inits.erase(key);
  lk.unlock();
  if (r != ncclSuccess) return fail(r, err);
  *comm = newRankHandles(sh, rank);
  return ncclSuccess;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t*) {
  NvtxRange range("ncclCommSplit", comm ? comm->rank : -1);
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  if (color < 0 && color != NCCL_SPLIT_NOCOLOR) return fail(ncclInvalidArgument, "color must be >= 0 or NCCL_SPLIT_NOCOLOR");
  if (comm->shared->proc) return procSplit(comm, color, key, newcomm);
  Shared* sh = comm->shared;
  int const n = sh->nRanks, r = comm->rank;
  std::unique_lock<std::mutex> lk(sh->mu);
  uint64_t seq = sh->nextSplit[r]++;
  SplitSlot& s = sh->splits[seq];
  if (s.arrived == 0) {
    s.color.assign(n, 0);
    s.key.assign(n, 0);
    s.out.assign(n, nullptr);
  }
  s.color[r] = color;
  s.key[r] = key;
  if (++s.arrived == n) {
    // Ranks of each color, ordered by (key, parent rank).
    std::map<int, std::vector<std::pair<int, int>>> byColor;
    for (int i = 0; i < n; i++)
      if (s.color[i] != NCCL_SPLIT_NOCOLOR) byColor[s.color[i]].push_back({s.key[i], i});
    for (auto& kv : byColor) {
      std::sort(kv.second.begin(), kv.second.end());
      std::vector<int> ranks;
      for (auto& p : kv.second) ranks.push_back(p.second);
      smcclComm_t child = nullptr;
      int ret;
      {
        std::lock_guard<std::mutex> g(smcclMutex);
        ret = smcclCommSplit(sh->comm, (int)ranks.size(), ranks.data(), &child);
      }
      if (ret) {
        s.result = ncclInvalidUsage;
        s.error = std::string("smcclCommSplit: ") + smcclLastError();
        break;
      }
      Shared* csh;
      if ((s.result = makeShared(child, (int)ranks.size(), &csh)) != ncclSuccess) {
        s.error = lastError;
        break;
      }
      csh->green = sh->green;
      for (int pr : ranks) csh->rootRank.push_back(sh->rootRank[pr]);
      if ((s.result = connectP2pGreen(csh)) != ncclSuccess) {
        s.error = lastError;
        break;
      }
      for (size_t i = 0; i < ranks.size(); i++) s.out[ranks[i]] = newRankHandles(csh, (int)i);
    }
    s.done = true;
    sh->cv.notify_all();
  }
  sh->cv.wait(lk, [&] { return s.done; });
  ncclResult_t res = s.result;
  std::string err = s.error;
  *newcomm = res == ncclSuccess ? s.out[r] : nullptr;
  if (++s.taken == n) sh->splits.erase(seq);
  lk.unlock();
  if (res != ncclSuccess) return fail(res, err);
  return ncclSuccess;
}

ncclResult_t ncclCommCount(const ncclComm_t comm, int* count) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  *count = comm->shared->nRanks;
  return ncclSuccess;
}

ncclResult_t ncclCommUserRank(const ncclComm_t comm, int* rank) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  *rank = comm->rank;
  return ncclSuccess;
}

ncclResult_t ncclCommCuDevice(const ncclComm_t comm, int* device) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  return cudaGetDevice(device) == cudaSuccess ? ncclSuccess : fail(ncclUnhandledCudaError, "cudaGetDevice");
}

// Collectives are complete once the streams that issued them are; there is
// nothing else to flush. Reports an asynchronous error, if any.
ncclResult_t ncclCommFinalize(ncclComm_t comm) {
  NvtxRange range("ncclCommFinalize", comm ? comm->rank : -1);
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  std::lock_guard<std::mutex> lk(comm->shared->mu);
  if (comm->shared->asyncError != ncclSuccess) return fail(comm->shared->asyncError, comm->shared->asyncMsg);
  return ncclSuccess;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  NvtxRange range("ncclCommDestroy", comm ? comm->rank : -1);
  if (!comm) return ncclSuccess;
  Shared* sh = comm->shared;
  delete comm;
  bool last;
  {
    std::lock_guard<std::mutex> lk(sh->mu);
    last = --sh->refs == 0;
  }
  if (!last) return ncclSuccess;
  if (sh->proc) {
    procDestroy(sh);
    return ncclSuccess;
  }
  // Every rank has issued all its collectives on this communicator; with
  // green contexts, let them finish before freeing its device state.
  if (sh->green)
    for (int r : sh->rootRank) cudaStreamSynchronize(sh->green->ranks[r].stream);
  {
    std::lock_guard<std::mutex> g(smcclMutex);
    smcclCommDestroy(sh->comm);
  }
  for (cudaEvent_t ev : sh->ready) cudaEventDestroy(ev);
  cudaEventDestroy(sh->done);
  delete sh;
  return ncclSuccess;
}

// launcher.cu: an application thread enters (leaves) a CUDA call that can wait for every stream.
extern "C" void smcclBlockingCall(int enter) {
  static bool const on = greenEnabled() && !procsEnabled();
  if (!on || launchingSet) return;
  if (enter) {
    if (blockingDepth++ == 0) launchGate.enterCall();
  } else if (--blockingDepth == 0) {
    launchGate.leaveCall();
  }
}

ncclResult_t ncclGroupStart() {
  NvtxRange range("ncclGroupStart");
  if (groupDepth++ == 0) groupOps.clear();
  return ncclSuccess;
}

ncclResult_t ncclGroupEnd() {
  NvtxRange range("ncclGroupEnd");
  if (groupDepth == 0) return fail(ncclInvalidUsage, "ncclGroupEnd without ncclGroupStart");
  if (--groupDepth > 0) return ncclSuccess;
  std::vector<Pending> ops;
  ops.swap(groupOps);
  return runOps(ops);
}

ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                           ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
  NvtxRange range("ncclAllReduce", comm ? comm->rank : -1);
  return collective(comm, smcclAllReduce, sendbuff, recvbuff, count, datatype, op, 0, stream);
}

ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                           ncclComm_t comm, cudaStream_t stream) {
  NvtxRange range("ncclAllGather", comm ? comm->rank : -1);
  return collective(comm, smcclAllGather, sendbuff, recvbuff, sendcount, datatype, ncclSum, 0, stream);
}

ncclResult_t ncclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                               ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
  NvtxRange range("ncclReduceScatter", comm ? comm->rank : -1);
  return collective(comm, smcclReduceScatter, sendbuff, recvbuff, recvcount, datatype, op, 0, stream);
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                           ncclComm_t comm, cudaStream_t stream) {
  NvtxRange range("ncclBroadcast", comm ? comm->rank : -1);
  return collective(comm, smcclBroadcast, sendbuff, recvbuff, count, datatype, ncclSum, root, stream);
}

ncclResult_t ncclReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                        int root, ncclComm_t comm, cudaStream_t stream) {
  NvtxRange range("ncclReduce", comm ? comm->rank : -1);
  return collective(comm, smcclReduce, sendbuff, recvbuff, count, datatype, op, root, stream);
}

// ---- the rest of the NCCL API that nccl-tests links against -------------------
//
// Implemented: what NCCL applications call on the default path. The config
// of ncclCommInitRankConfig is not used (smccl has no tunables there, and
// communicators are always blocking: initialization is complete on return).

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank,
                                    ncclConfig_t*) {
  return ncclCommInitRank(comm, nranks, commId, rank);
}

// Errors of launched collectives (smccl reports them at the next call, as
// NCCL reports asynchronous errors).
ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* asyncError) {
  if (!comm || !asyncError) return fail(ncclInvalidArgument, "comm or asyncError is NULL");
  std::lock_guard<std::mutex> lk(comm->shared->mu);
  *asyncError = comm->shared->asyncError;
  return ncclSuccess;
}

// Nothing can be stopped midway on the host side: the kernels of a failed
// collective were already aborted by smcclWait, or never launched.
ncclResult_t ncclCommAbort(ncclComm_t comm) { return ncclCommDestroy(comm); }

// Plain device memory: smccl moves data through its connections, so buffers
// need no special allocation or registration (ncclCommRegister is accepted
// and has no effect).
// CUDA VMM memory, as in NCCL: windows map it a second time into a symmetric range.
ncclResult_t ncclMemAlloc(void** ptr, size_t size) {
  if (!ptr) return fail(ncclInvalidArgument, "ncclMemAlloc: ptr is NULL");
  return vmmAlloc(size, ptr);
}

ncclResult_t ncclMemFree(void* ptr) {
  if (!ptr) return ncclSuccess;
  return vmmFree(ptr);
}

ncclResult_t ncclCommRegister(const ncclComm_t comm, void* buff, size_t, void** handle) {
  if (!comm || !handle) return fail(ncclInvalidArgument, "comm or handle is NULL");
  *handle = buff;
  return ncclSuccess;
}

ncclResult_t ncclCommDeregister(const ncclComm_t comm, void*) {
  return comm ? ncclSuccess : fail(ncclInvalidArgument, "comm is NULL");
}

// Not supported: these return ncclInvalidUsage with the reason in
// ncclGetLastError. One-sided host operations (ncclPutSignal, ncclWaitSignal)
// and user reduction operators are not ported. The device API has LSA
// barriers only.
static ncclResult_t unsupported(char const* what, char const* why) {
  return fail(ncclInvalidUsage, std::string(what) + " is not supported by smccl (" + why + ")");
}

// Point-to-point (see the top of the file).
static ncclResult_t p2pCall(bool send, void* buff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                            cudaStream_t stream) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  int const ts = smcclTypeSize(datatype);
  if (ts == 0) return fail(ncclInvalidArgument, "unsupported data type");
  if (peer < 0 || peer >= comm->shared->nRanks) return fail(ncclInvalidArgument, "peer out of range");
  Pending p{comm, kP2p, (int)datatype, 0, nullptr, nullptr, 0, 0, stream};
  p.p2p.push_back({send, peer, buff, count * ts});
  if (groupDepth > 0) {
    groupOps.push_back(p);
    return ncclSuccess;
  }
  return runOps({p});
}

ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  NvtxRange range("ncclSend", comm ? comm->rank : -1);
  return p2pCall(true, (void*)sendbuff, count, datatype, peer, comm, stream);
}
ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  NvtxRange range("ncclRecv", comm ? comm->rank : -1);
  return p2pCall(false, recvbuff, count, datatype, peer, comm, stream);
}

// Built on ncclSend/ncclRecv in one group call, as NCCL builds them.
ncclResult_t ncclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                          ncclComm_t comm, cudaStream_t stream) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  size_t const bytes = count * smcclTypeSize(datatype);
  ncclGroupStart();
  for (int r = 0; r < comm->shared->nRanks; r++) {
    ncclSend((char const*)sendbuff + r * bytes, count, datatype, r, comm, stream);
    ncclRecv((char*)recvbuff + r * bytes, count, datatype, r, comm, stream);
  }
  return ncclGroupEnd();
}
ncclResult_t ncclGather(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                        ncclComm_t comm, cudaStream_t stream) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  size_t const bytes = count * smcclTypeSize(datatype);
  ncclGroupStart();
  if (comm->rank == root)
    for (int r = 0; r < comm->shared->nRanks; r++)
      ncclRecv((char*)recvbuff + r * bytes, count, datatype, r, comm, stream);
  ncclSend(sendbuff, count, datatype, root, comm, stream);
  return ncclGroupEnd();
}
ncclResult_t ncclScatter(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                         ncclComm_t comm, cudaStream_t stream) {
  if (!comm) return fail(ncclInvalidArgument, "comm is NULL");
  size_t const bytes = count * smcclTypeSize(datatype);
  ncclGroupStart();
  if (comm->rank == root)
    for (int r = 0; r < comm->shared->nRanks; r++)
      ncclSend((char const*)sendbuff + r * bytes, count, datatype, r, comm, stream);
  ncclRecv(recvbuff, count, datatype, root, comm, stream);
  return ncclGroupEnd();
}
ncclResult_t ncclRedOpCreatePreMulSum(ncclRedOp_t*, void*, ncclDataType_t, ncclScalarResidence_t, ncclComm_t) {
  return unsupported("ncclRedOpCreatePreMulSum", "user reduction operators");
}
ncclResult_t ncclRedOpDestroy(ncclRedOp_t, ncclComm_t) {
  return unsupported("ncclRedOpDestroy", "user reduction operators");
}
// Collective, as in NCCL. buff must come from ncclMemAlloc.
ncclResult_t ncclCommWindowRegister(ncclComm_t comm, void* buff, size_t size, ncclWindow_t* win, int flags) {
  NvtxRange range("ncclCommWindowRegister", comm ? comm->rank : -1);
  if (!comm || !win) return fail(ncclInvalidArgument, "ncclCommWindowRegister: comm or win is NULL");
  HostWin* hw = nullptr;
  ncclResult_t res = symRegister(comm, buff, size, flags, &hw);
  if (res != ncclSuccess) return res;
  {
    std::lock_guard<std::mutex> lk(devCommMu);
    userWindows[hw->dev] = hw;
  }
  *win = hw->dev;
  return ncclSuccess;
}
// Collective: every rank deregisters its window of the same registration.
ncclResult_t ncclCommWindowDeregister(ncclComm_t comm, ncclWindow_t win) {
  NvtxRange range("ncclCommWindowDeregister", comm ? comm->rank : -1);
  if (!comm) return fail(ncclInvalidArgument, "ncclCommWindowDeregister: comm is NULL");
  HostWin* hw;
  {
    std::lock_guard<std::mutex> lk(devCommMu);
    auto it = userWindows.find(win);
    if (it == userWindows.end()) return fail(ncclInvalidArgument, "ncclCommWindowDeregister: unknown window");
    hw = it->second;
    userWindows.erase(it);
  }
  return symDeregister(comm, hw);
}
ncclResult_t ncclWinGetUserPtr(ncclComm_t, ncclWindow_t win, void** ptr) {
  std::lock_guard<std::mutex> lk(devCommMu);
  auto it = userWindows.find(win);
  if (it == userWindows.end() || !ptr) return fail(ncclInvalidArgument, "ncclWinGetUserPtr: unknown window");
  *ptr = it->second->user;
  return ncclSuccess;
}
ncclResult_t ncclPutSignal(const void*, size_t, ncclDataType_t, int, ncclWindow_t, size_t, int, int, unsigned int,
                           ncclComm_t, cudaStream_t) {
  return unsupported("ncclPutSignal", "one-sided operations are not ported");
}
ncclResult_t ncclWaitSignal(int, ncclWaitSignalDesc_t*, ncclComm_t, cudaStream_t) {
  return unsupported("ncclWaitSignal", "one-sided operations are not ported");
}
// The device API with LSA teams only: an LSA team is a node (localRanks consecutive
// ranks), whose ranks reach each other's windows by load and store. No multimem
// (NVLS), no GIN (network), no CFT. Thread mode and process per rank (SMCCL_PROCS=1).
ncclResult_t ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props) {
  if (!comm || !props) return fail(ncclInvalidArgument, "ncclCommQueryProperties: comm or props is NULL");
  if (props->size < sizeof(ncclCommProperties_t) || props->magic != NCCL_API_MAGIC)
    return fail(ncclInvalidArgument, "ncclCommQueryProperties: use NCCL_COMM_PROPERTIES_INITIALIZER");
  Shared* sh = comm->shared;
  size_t const size = props->size;
  unsigned const magic = props->magic, version = props->version;
  memset(props, 0, sizeof(ncclCommProperties_t));
  props->size = size;
  props->magic = magic;
  props->version = version;
  props->rank = comm->rank;
  props->nRanks = sh->nRanks;
  props->cudaDev = 0;
  props->nvmlDev = 0;
  props->deviceApiSupport = true;
  props->multimemSupport = false;
  props->ginType = NCCL_GIN_TYPE_NONE;
  props->nLsaTeams = sh->nRanks / sh->localRanks;
  props->hostRmaSupport = false;
  props->railedGinType = NCCL_GIN_TYPE_NONE;
  props->commHash = sh->id;
  props->ginConnectionType = NCCL_GIN_CONNECTION_NONE;
  props->devCommRuntimeVersionSize = sizeof(ncclDevComm);
  return ncclSuccess;
}

// Collective, as in NCCL. Supports LSA barriers (lsaBarrierCount); other resources fail.
ncclResult_t ncclDevCommCreate(ncclComm_t comm, ncclDevCommRequirements_t const* reqs, ncclDevComm_t* out) {
  NvtxRange range("ncclDevCommCreate", comm ? comm->rank : -1);
  if (!comm || !reqs || !out) return fail(ncclInvalidArgument, "ncclDevCommCreate: NULL argument");
  if (reqs->magic != NCCL_API_MAGIC) return fail(ncclInvalidArgument, "ncclDevCommCreate: use NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER");
  char const* missing = reqs->lsaMultimem                                  ? "lsaMultimem (NVLS)"
                        : reqs->barrierCount > 0                           ? "barrierCount (use lsaBarrierCount)"
                        : reqs->railGinBarrierCount > 0                    ? "railGinBarrierCount (GIN)"
                        : reqs->worldGinBarrierCount > 0                   ? "worldGinBarrierCount (GIN)"
                        : reqs->ginForceEnable || reqs->ginSignalCount > 0 ? "GIN"
                        : reqs->ginCounterCount > 0                        ? "GIN counters"
                        : reqs->lsaLLA2ABlockCount > 0                     ? "LL all-to-all"
                        : reqs->cftCaps || reqs->cftBarrierCount > 0       ? "CFT"
                        : reqs->resourceRequirementsList                   ? "resourceRequirementsList"
                        : reqs->teamRequirementsList                       ? "teamRequirementsList"
                                                                           : nullptr;
  if (missing)
    return fail(ncclInvalidUsage, std::string("ncclDevCommCreate: smccl supports LSA barriers only, not ") +
                                      missing);
  Shared* sh = comm->shared;
  int const L = sh->localRanks, nB = std::max(reqs->lsaBarrierCount, 0);
  // Resource buffer: 128 B for the abort flag (handle 0), then the LSA barrier state
  // (handle 1): epochs and inboxes, (3 + L) * nB words (nccl_device/impl/lsa_barrier__types.h).
  size_t const barrierBytes = ((size_t)(3 + L) * nB * sizeof(uint32_t) + 127) / 128 * 128;
  size_t const bytes = 128 + barrierBytes;
  void* buf = nullptr;
  ncclResult_t res = vmmAlloc(bytes, &buf);
  if (res != ncclSuccess) return res;
  cudaError_t e = cudaMemset(buf, 0, bytes);
  if (e != cudaSuccess) return cudaFail("cudaMemset (device communicator)", e);
  HostWin* hw = nullptr;
  res = symRegister(comm, buf, bytes, NCCL_WIN_COLL_SYMMETRIC, &hw);
  if (res != ncclSuccess) {
    vmmFree(buf);
    return res;
  }
  ncclDevComm dc;
  memset(&dc, 0, sizeof(dc));
  dc.magic = NCCL_API_MAGIC;
  dc.version = NCCL_VERSION_CODE;
  dc.rank = comm->rank;
  dc.nRanks = sh->nRanks;
  dc.nRanks_rcp32 = nccl::utility::idivRcp32((uint32_t)sh->nRanks);
  dc.lsaRank = comm->rank % L;
  dc.lsaSize = L;
  dc.lsaSize_rcp32 = nccl::utility::idivRcp32((uint32_t)L);
  dc.resourceWindow = hw->dev;
  dc.resourceWindow_inlined.lsaFlatBase = (char*)hw->range->base;
  dc.resourceWindow_inlined.stride4G = (uint32_t)(hw->range->stride >> 32);
  dc.lsaBarrier.bufHandle = 1;
  dc.lsaBarrier.nBarriers = nB;
  dc.abortFlag = (uint32_t*)buf;  // handle 0: stays 0
  *out = dc;
  std::lock_guard<std::mutex> lk(devCommMu);
  devComms[hw->dev] = {hw, buf};
  return ncclSuccess;
}

// Collective: every rank destroys its device communicator of the same ncclDevCommCreate.
ncclResult_t ncclDevCommDestroy(ncclComm_t comm, ncclDevComm_t const* dc) {
  NvtxRange range("ncclDevCommDestroy", comm ? comm->rank : -1);
  if (!comm || !dc) return fail(ncclInvalidArgument, "ncclDevCommDestroy: NULL argument");
  DevCommState st;
  {
    std::lock_guard<std::mutex> lk(devCommMu);
    auto it = devComms.find(dc->resourceWindow);
    if (it == devComms.end()) return fail(ncclInvalidArgument, "ncclDevCommDestroy: unknown device communicator");
    st = it->second;
    devComms.erase(it);
  }
  ncclResult_t res = symDeregister(comm, st.resource);
  ncclResult_t res2 = vmmFree(st.buffer);
  return res != ncclSuccess ? res : res2;
}
// Host-side pointer queries on a registered window, as the device functions compute them.
ncclResult_t ncclGetLsaDevicePointer(ncclWindow_t win, size_t offset, int lsaRank, void** out) {
  std::lock_guard<std::mutex> lk(devCommMu);
  auto it = userWindows.find(win);
  if (it == userWindows.end() || !out) return fail(ncclInvalidArgument, "ncclGetLsaDevicePointer: unknown window");
  HostWin const* hw = it->second;
  if (lsaRank < 0 || lsaRank >= hw->localRanks) return fail(ncclInvalidArgument, "ncclGetLsaDevicePointer: bad lsaRank");
  *out = hw->flatBase + (size_t)lsaRank * hw->range->stride + offset;
  return ncclSuccess;
}
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t win, size_t offset, int peer, void** out) {
  int L, me;
  {
    std::lock_guard<std::mutex> lk(devCommMu);
    auto it = userWindows.find(win);
    if (it == userWindows.end() || !out) return fail(ncclInvalidArgument, "ncclGetPeerDevicePointer: unknown window");
    L = it->second->localRanks;
    me = it->second->worldRank;
  }
  if (peer / L != me / L)  // only the LSA team (the node) is load/store accessible
    return fail(ncclInvalidArgument, "ncclGetPeerDevicePointer: peer " + std::to_string(peer) + " is not in this rank's LSA team");
  return ncclGetLsaDevicePointer(win, offset, peer % L, out);
}

// Teams (host side), as their device versions: world = every rank; LSA = the node; rail = the
// ranks with this rank's localRank, one per node.
ncclTeam_t ncclTeamWorld(ncclComm_t comm) {
  ncclTeam_t t;
  memset(&t, 0, sizeof(t));
  if (!comm) return t;
  t.nRanks = comm->shared->nRanks;
  t.rank = comm->rank;
  t.stride = 1;
  return t;
}
ncclTeam_t ncclTeamRail(ncclComm_t comm) {
  ncclTeam_t t;
  memset(&t, 0, sizeof(t));
  if (!comm) return t;
  int const L = comm->shared->localRanks;
  t.nRanks = comm->shared->nRanks / L;
  t.rank = comm->rank / L;
  t.stride = L;
  return t;
}
int ncclTeamRankToWorld(ncclComm_t comm, ncclTeam_t team, int rank) {
  return comm ? comm->rank + (rank - team.rank) * team.stride : -1;
}
int ncclTeamRankToLsa(ncclComm_t comm, ncclTeam_t team, int rank) {
  return comm ? comm->rank % comm->shared->localRanks + (rank - team.rank) * team.stride : -1;
}

// This rank's LSA team: its node.
ncclTeam_t ncclTeamLsa(ncclComm_t comm) {
  ncclTeam_t t;
  memset(&t, 0, sizeof(t));
  if (!comm) return t;
  t.nRanks = comm->shared->localRanks;
  t.rank = comm->rank % comm->shared->localRanks;
  t.stride = 1;
  return t;
}

}  // extern "C"

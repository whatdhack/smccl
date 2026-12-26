// Host side of smccl. Replaces NCCL's init.cc, graph/, transport/ and
// enqueue/ for the single-GPU case:
//   - topology: one ring per channel over ranks 0..n-1; trees from ncclGetDtree
//     across nodes plus a chain inside each node (graph/connect.cc).
//   - transport: connectors laid out as in transport/p2p.cc for two ranks in
//     one process (sender's head, receiver's tail and buffers).
//   - enqueue: channel partition (scheduleCollTasksToPlan) and chunk size
//     (calcCollChunking) for one collective per launch, ring/tree only.
// Code marked "from enqueue.cc" is copied from NCCL 2.32.3 with the
// task/comm fields replaced by arguments.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "collectives.h"
#include "device.h"
#include "kernels.h"
#include "smccl.h"

ncclResult_t ncclGetDtree(int nranks, int rank, int* s0, int* d0_0, int* d0_1, int* parentChildType0, int* s1,
                          int* d1_0, int* d1_1, int* parentChildType1);

#define SMCCL_KERNEL(sym, coll, algo, proto, redop, ty) __global__ void sym(char const* args, size_t stride);
#include "kernels.inc"
#undef SMCCL_KERNEL
__global__ void smccl_struct_sizes(size_t* out);

namespace {

thread_local std::string lastError;

int fail(char const* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  lastError = buf;
  return 1;
}

#define CUDA_TRY(call)                                                                  \
  do {                                                                                  \
    cudaError_t e_ = (call);                                                            \
    if (e_ != cudaSuccess) return fail("%s: %s (%s:%d)", #call, cudaGetErrorString(e_), \
                                       __FILE__, __LINE__);                             \
  } while (0)

constexpr size_t kArgsStride = 4096;  // ncclDevKernelArgs4K capacity
constexpr size_t kCtrlBytes = 256;    // ncclSendMem / ncclRecvMem control block
constexpr size_t kLinkAlign = 4096;

// Control blocks with the field offsets of ncclSendMem / ncclRecvMem
// (include/comm.h): counters on separate 128-byte lines.
struct SendCtrl {
  uint64_t head;
  char pad1[128 - sizeof(uint64_t)];
  void* ptrExchange;
  uint64_t redOpArgExchange[2];
};
struct RecvCtrl {
  uint64_t tail;
};

// Every generated kernel (csrc/gen_kernels.py): devRedOp and dtype are -1 for
// the byte-copy kernels of AllGather and Broadcast.
struct KernelEntry {
  int coll, algo, proto, devRedOp, dtype;
  void* fn;
};
KernelEntry const kKernels[] = {
#define SMCCL_KERNEL(sym, coll, algo, proto, redop, ty) {coll, algo, proto, redop, ty, (void*)sym},
#include "kernels.inc"
#undef SMCCL_KERNEL
};

// As NCCL's generate.py (equivalent_primary): signed integers use the
// unsigned kernel.
int kernelType(int dtype) {
  switch (dtype) {
  case smcclInt8: return smcclUint8;
  case smcclInt32: return smcclUint32;
  case smcclInt64: return smcclUint64;
  default: return dtype;
  }
}

void* findKernel(int coll, int algo, int proto, int devRedOp, int dtype) {
  bool copy = coll == smcclAllGather || coll == smcclBroadcast || coll == ncclFuncSendRecv;
  int ty = copy ? -1 : kernelType(dtype);
  int op = copy ? -1 : devRedOp;
  for (KernelEntry const& k : kKernels)
    if (k.coll == coll && k.algo == algo && k.proto == proto && k.devRedOp == op && k.dtype == ty) return k.fn;
  return nullptr;
}

// Device reduction operator and its scalar argument, from enqueue.cc
// (hostToDevRedOp) for the built-in operators.
int hostToDevRedOp(int op, int dtype, int nRanks, int* devOp, uint64_t* arg) {
  union {
    __half f16;
    float f32;
    double f64;
    __nv_bfloat16 bf16;
    __nv_fp8_storage_t f8;
    uint64_t u64;
  };
  u64 = 0;
  int nbits = 8 * smcclTypeSize(dtype);
  if (nbits <= 0) return fail("unsupported data type %d", dtype);
  uint64_t allBits = uint64_t(-1) >> (64 - nbits);
  uint64_t signBit = allBits ^ (allBits >> 1);
  bool datatypeSigned = false;
  *arg = 0;
  switch (op) {
  case smcclSum: *devOp = ncclDevSum; return 0;
  case smcclProd: *devOp = ncclDevProd; return 0;
  case smcclMin:
  case smcclMax:
    *devOp = ncclDevMinMax;
    // The xormask used by FuncMinMax<[u]int> is the XOR of the sign bit for
    // signed (opposed to unsigned) types and all the bits for max (opposed to min).
    if (dtype == smcclInt8 || dtype == smcclInt32 || dtype == smcclInt64) *arg ^= signBit;
    *arg ^= op == smcclMax ? allBits : 0;
    return 0;
  case smcclAvg:
    switch (dtype) {
    case smcclInt8:
    case smcclInt32:
    case smcclInt64:
      datatypeSigned = true;
      // fall through
    case smcclUint8:
    case smcclUint32:
    case smcclUint64:
      *devOp = ncclDevSumPostDiv;
      u64 = (uint64_t)nRanks << 1 | datatypeSigned;
      break;
    case smcclFloat8e4m3:
      *devOp = ncclDevPreMulSum;
      f8 = __nv_cvt_float_to_fp8(float(1.0 / nRanks), __NV_SATFINITE, __NV_E4M3);
      break;
    case smcclFloat8e5m2:
      *devOp = ncclDevPreMulSum;
      f8 = __nv_cvt_float_to_fp8(float(1.0 / nRanks), __NV_SATFINITE, __NV_E5M2);
      break;
    case smcclFloat16:
      *devOp = ncclDevPreMulSum;
      f16 = __float2half(float(1.0 / nRanks));
      break;
    case smcclBfloat16:
      *devOp = ncclDevPreMulSum;
      bf16 = __float2bfloat16(float(1.0 / nRanks));
      break;
    case smcclFloat32:
      *devOp = ncclDevPreMulSum;
      f32 = float(1.0 / nRanks);
      break;
    case smcclFloat64:
      *devOp = ncclDevPreMulSum;
      f64 = 1.0 / nRanks;
      break;
    }
    *arg = u64;
    return 0;
  default: return fail("unsupported reduction operator %d", op);
  }
}

int chunkStepsFor(int func) {  // from task_posttuning.cc
  switch (func) {
  case ncclFuncAllReduce: return ALLREDUCE_CHUNKSTEPS;
  case ncclFuncAllGather: return ALLGATHER_CHUNKSTEPS;
  case ncclFuncReduceScatter: return REDUCESCATTER_CHUNKSTEPS;
  case ncclFuncBroadcast: return BROADCAST_CHUNKSTEPS;
  default: return 1;
  }
}

int trafficPerByteFor(int func, int nRanks) {  // from enqueue.cc
  switch (func) {
  case ncclFuncAllReduce: return 2;
  case ncclFuncAllGather: return nRanks;
  case ncclFuncReduceScatter: return nRanks;
  default: return 1;
  }
}

size_t maxSendRecvCount(int func, int nRanks, size_t count) {  // from enqueue.h
  return func == ncclFuncAllGather || func == ncclFuncReduceScatter ? nRanks * count : count;
}

int log2iHost(long long n) {
  int l = 0;
  while (n >>= 1) l++;
  return l;
}

}  // namespace

constexpr int kArgSlots = 16;

// State shared by a communicator and every communicator split from it (cf.
// NCCL's splitShare): the abort flag, and staging for kernel arguments. A
// launch can include ranks of several communicators only if they share this.
struct smcclShared {
  int refs = 0;
  uint32_t* hAbort = nullptr;
  uint32_t* dAbort = nullptr;
  bool broken = false;
  // Argument blobs of one launch: written to pinned host memory, copied to the
  // device on the launch stream. A slot whose device copy already holds the
  // same blob, last used on the same stream, is launched from directly (kernels
  // only read it). Otherwise slots rotate, and a slot is overwritten only after
  // the launch that last used it has completed.
  struct Slot {
    char* h = nullptr;
    char* d = nullptr;
    size_t bytes = 0;
    cudaEvent_t done = nullptr;
    bool used = false;
    cudaStream_t stream = nullptr;
    size_t used_bytes = 0;       // bytes of each kArgsStride blob the kernels read
    std::vector<char> contents;  // those bytes of every blob currently in d
  };
  Slot slots[kArgSlots];
  int nextSlot = 0;
  std::vector<char> scratch;
};

struct smcclComm {
  smcclConfig cfg;
  smcclShared* shared = nullptr;
  int nNodes = 1;
  int arch = 0;
  int nSms = 0;
  int smemPerSm = 0, smemOptin = 0, smemReserved = 0;
  int buffSizes[NCCL_NUM_PROTOCOLS];

  char* dStructs = nullptr;  // comms, peers, peer pointers, rank tables
  ncclKernelCommAndChannels* dComms = nullptr;
  ncclDevChannelPeer* dPeers = nullptr;  // [rank][channel][peer], in dStructs
  // Point-to-point connectors (send[1]/recv[1]), made on first use:
  // (channel, src, dst) -> connector memory.
  std::map<std::tuple<int, int, int>, char*> p2pLinks;
  // p2p channels whose connections were all made at once: at creation (smcclCommCreateExt) or by
  // smcclP2pConnectAll. 0: none (smcclCommCreateExt), or made on first use (otherwise).
  int p2pChannels = 0;
  char* dLinks = nullptr;
  smcclLinksAlloc linksAlloc = nullptr;  // smcclCommCreateExt: dLinks comes from the caller
  void* linksCtx = nullptr;
  cudaEvent_t event = nullptr;
  int lastLaunch[4] = {0, 0, 0, 0};
  // smcclEnqueueRank: argument slots of each rank, used only by that rank's
  // calls, so ranks can launch from their own threads at the same time.
  // Allocated with the communicator: cudaHostAlloc waits behind running
  // kernels, which may be spinning on the calling rank's peers.
  char* hRankArgs = nullptr;
  char* dRankArgs = nullptr;
  struct RankSlots {
    smcclShared::Slot slots[4];
    int next = 0;
    std::vector<char> scratch;
    // CUDA graph capture, opt-in with SMCCL_CAPTURE_ARGS=<entries>: a
    // launch captured into a graph keeps an argument blob of its own for the
    // graph's lifetime (each replay copies it again from capH), so it takes the
    // next entry and never gives it back while the communicator lives. Rotating
    // slots cannot be used: capture forbids waiting for their events, and a
    // replay would copy whatever a reused slot then holds. Allocated at this
    // rank's first launch outside capture (capture forbids allocating); meant
    // for process per rank, where that allocation waits for this process's work
    // only.
    char* capH = nullptr;
    char* capD = nullptr;
    int capN = 0;
    int capNext = 0;
  };
  std::vector<RankSlots> rankSlots;  // [nRanks]
};

namespace {

// Ring and tree neighbours of every (channel, rank), following
// graph/connect.cc with identity intra-node order and the balanced tree pattern.
struct Topology {
  std::vector<ncclRing> ring;  // [c][r], userRanks/rankToIndex filled later
  std::vector<std::vector<int>> ringOrder;  // [c] -> ranks in ring order
  std::vector<ncclTree> tree;  // [c][r]
};

int buildTopology(smcclComm* comm, Topology* t) {
  int const n = comm->cfg.nRanks, G = comm->cfg.nChannels, localRanks = comm->cfg.localRanks, nNodes = comm->nNodes;
  t->ring.assign(G * n, ncclRing{});
  t->tree.assign(G * n, ncclTree{});
  t->ringOrder.assign(G, std::vector<int>(n));
  for (int c = 0; c < G; c++) {
    for (int i = 0; i < n; i++) t->ringOrder[c][i] = i;
    for (int r = 0; r < n; r++) {
      ncclRing& ring = t->ring[c * n + r];
      ring.prev = (r - 1 + n) % n;
      ring.next = (r + 1) % n;
      ring.index = r;  // ring distance from rank 0
    }
  }
  // Trees. NCCL computes nChannels/2 base channels and duplicates them; the
  // duplicate uses the second tree of the double binary tree.
  int depth = n / nNodes - 1 + log2iHost(nNodes);
  int nBase = G >= 2 ? G / 2 : 1;
  for (int c = 0; c < G; c++) {
    int which = c >= nBase ? 1 : 0;
    for (int r = 0; r < n; r++) {
      ncclTree& tr = t->tree[c * n + r];
      tr.depth = depth;
      tr.up = -1;
      for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) tr.down[i] = -1;
      // Chain inside the node.
      int i = r % localRanks;
      tr.up = i == 0 ? -1 : r - 1;
      tr.down[0] = i == localRanks - 1 ? -1 : r + 1;
    }
    // Across nodes: parent attaches at intra[0], children at intra[1]
    // (balanced pattern; intra[0] when the node has one rank).
    auto ttp = [&](int nd) { return nd * localRanks; };                                 // treeToParent
    auto ttc0 = [&](int nd) { return nd * localRanks + std::min(1, localRanks - 1); };  // treeToChild0
    auto ttc1 = [&](int nd) { return nd * localRanks; };                                // treeToChild1
    for (int node = 0; node < nNodes; node++) {
      int u[2], d0[2], d1[2], ct[2];
      ncclGetDtree(nNodes, node, &u[0], &d0[0], &d1[0], &ct[0], &u[1], &d0[1], &d1[1], &ct[1]);
      int parentRank = ttp(node), child0Rank = ttc0(node), child1Rank = ttc1(node);
      auto ttc = [&](int nd, int type) { return type == 0 ? ttc0(nd) : ttc1(nd); };
      auto setDown = [&](ncclTree& tr, int d) {
        if (d == -1) return 0;
        int x = 0;
        while (x < NCCL_MAX_TREE_ARITY && tr.down[x] >= 0) x++;
        if (x == NCCL_MAX_TREE_ARITY) return fail("tree node has more than %d children", NCCL_MAX_TREE_ARITY);
        tr.down[x] = ttp(d);
        return 0;
      };
      if (u[which] != -1) t->tree[c * n + parentRank].up = ttc(u[which], ct[which]);
      if (setDown(t->tree[c * n + child0Rank], d0[which])) return 1;
      if (setDown(t->tree[c * n + child1Rank], d1[which])) return 1;
    }
  }
  return 0;
}

}  // namespace

extern "C" char const* smcclLastError(void) { return lastError.c_str(); }

// For the other translation units of the library (green.cu): set the last error, return 1.
extern "C" int smcclSetError(char const* msg) {
  lastError = msg;
  return 1;
}

extern "C" void smcclLastLaunch(smcclComm_t comm, int out[4]) { memcpy(out, comm->lastLaunch, sizeof(comm->lastLaunch)); }

namespace {

int checkStructSizes() {
  // The host writes NCCL structs that the kernels read; check that host and
  // device compilation agree on their sizes.
  static bool checked = false;
  if (checked) return 0;
  size_t* d;
  size_t dev_sizes[7];
  size_t host_sizes[7] = {sizeof(ncclConnInfo),           sizeof(ncclDevChannelPeer), sizeof(ncclDevChannel),
                          sizeof(ncclKernelCommAndChannels), sizeof(ncclDevWorkColl),  sizeof(ncclDevKernelArgs),
                          sizeof(ncclDevWorkBatch)};
  CUDA_TRY(cudaMalloc(&d, sizeof(dev_sizes)));
  smccl_struct_sizes<<<1, 1>>>(d);
  CUDA_TRY(cudaMemcpy(dev_sizes, d, sizeof(dev_sizes), cudaMemcpyDeviceToHost));
  CUDA_TRY(cudaFree(d));
  for (int i = 0; i < 7; i++)
    if (dev_sizes[i] != host_sizes[i])
      return fail("struct size mismatch at %d: host %zu device %zu", i, host_sizes[i], dev_sizes[i]);
  checked = true;
  return 0;
}

int sharedCreate(smcclShared** out) {
  auto* sh = new smcclShared();
  *out = sh;
  sh->refs = 1;
  CUDA_TRY(cudaHostAlloc(&sh->hAbort, sizeof(uint32_t), cudaHostAllocMapped));
  *sh->hAbort = 0;
  CUDA_TRY(cudaHostGetDevicePointer((void**)&sh->dAbort, sh->hAbort, 0));
  for (auto& slot : sh->slots) CUDA_TRY(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
  return 0;
}

void sharedRelease(smcclShared* sh) {
  if (!sh || --sh->refs > 0) return;
  for (auto& slot : sh->slots) {
    if (slot.done) {
      if (slot.used) cudaEventSynchronize(slot.done);
      cudaEventDestroy(slot.done);
    }
    cudaFreeHost(slot.h);
    cudaFree(slot.d);
  }
  cudaFreeHost(sh->hAbort);
  delete sh;
}

void commFree(smcclComm* comm) {
  cudaFree(comm->dStructs);
  for (auto& l : comm->p2pLinks)
    if (l.second) cudaFree(l.second);
  if (!comm->linksAlloc) cudaFree(comm->dLinks);
  if (comm->event) cudaEventDestroy(comm->event);
  for (auto& rs : comm->rankSlots) {
    for (auto& slot : rs.slots)
      if (slot.done) {
        if (slot.used) cudaEventSynchronize(slot.done);
        cudaEventDestroy(slot.done);
      }
    if (rs.capH) cudaFreeHost(rs.capH);
    if (rs.capD) cudaFree(rs.capD);
  }
  cudaFreeHost(comm->hRankArgs);
  cudaFree(comm->dRankArgs);
  sharedRelease(comm->shared);
  delete comm;
}

// Channels of connections made ahead of use: the largest power of two <= G and
// <= SMCCL_P2P_CHANNELS (default 8); 0 makes none.
int p2pChannelCap(int G) {
  char const* v = getenv("SMCCL_P2P_CHANNELS");
  int const cap = std::min(G, v && *v ? atoi(v) : 8);
  int pc = 0;
  if (cap > 0) {
    pc = 1;
    while (pc * 2 <= cap) pc *= 2;
  }
  return pc;
}

// Topology, connectors and device structs of a communicator whose cfg and
// shared are set.
int commSetup(smcclComm* comm) {
  smcclConfig const& cfg = comm->cfg;
  int dev;
  cudaDeviceProp prop;
  CUDA_TRY(cudaGetDevice(&dev));
  CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
  if (!prop.cooperativeLaunch) return fail("device does not support cooperative launch");

  comm->nNodes = cfg.nRanks / cfg.localRanks;
  comm->arch = prop.major * 100 + prop.minor * 10;
  comm->smemPerSm = prop.sharedMemPerMultiprocessor;
  comm->smemOptin = prop.sharedMemPerBlockOptin;
  comm->smemReserved = prop.reservedSharedMemPerBlock;
  comm->nSms = prop.multiProcessorCount;
  int const defaults[NCCL_NUM_PROTOCOLS] = {  // from init.cc
    NCCL_LL_LINES_PER_THREAD * NCCL_LL_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(union ncclLLFifoLine),
    NCCL_LL128_ELEMS_PER_THREAD * NCCL_LL128_MAX_NTHREADS * NCCL_STEPS * (int)sizeof(uint64_t), 1 << 22};
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) comm->buffSizes[p] = cfg.buffSizes[p] > 0 ? cfg.buffSizes[p] : defaults[p];

  int const n = cfg.nRanks, G = cfg.nChannels;
  Topology topo;
  if (buildTopology(comm, &topo)) return 1;

  // Directed links (channel, src, dst) used by rings and trees. A ring link and
  // a tree link between the same pair share one connector, as in NCCL.
  std::set<std::tuple<int, int, int>> linkSet;
  for (int c = 0; c < G; c++)
    for (int r = 0; r < n; r++) {
      if (n > 1) linkSet.insert({c, r, topo.ring[c * n + r].next});
      ncclTree const& tr = topo.tree[c * n + r];
      if (tr.up >= 0) {
        linkSet.insert({c, r, tr.up});
        linkSet.insert({c, tr.up, r});
      }
    }
  // PAT (transport/generic.cc ncclTransportPatConnect, one rank per node):
  // connect each rank to nodes at distance +/- 2^k in both directions.
  if (cfg.localRanks == 1)
    for (int mask = 1; mask < comm->nNodes; mask <<= 1)
      for (int c = 0; c < G; c++)
        for (int r = 0; r < n; r++) {
          linkSet.insert({c, r, (r + mask) % n});
          linkSet.insert({c, r, (r - mask + n) % n});
        }
  std::vector<std::tuple<int, int, int>> links(linkSet.begin(), linkSet.end());

  size_t buffTotal = 0;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) buffTotal += comm->buffSizes[p];
  size_t linkBytes = (2 * kCtrlBytes + buffTotal + kLinkAlign - 1) / kLinkAlign * kLinkAlign;
  // Process per rank (connection memory from the caller): p2p connectors of every ordered pair on
  // the first p2pChannels channels, made now, after the ring/tree links, since a process cannot
  // make them later in memory its peers have opened. Same layout in every process.
  std::vector<std::tuple<int, int, int>> p2pLinksAt;
  size_t const p2pLinkBytes =
      (2 * kCtrlBytes + comm->buffSizes[NCCL_PROTO_SIMPLE] + kLinkAlign - 1) / kLinkAlign * kLinkAlign;
  if (comm->linksAlloc) {
    int const pc = p2pChannelCap(G);
    comm->p2pChannels = pc;
    for (int c = 0; c < pc; c++)
      for (int s = 0; s < n; s++)
        for (int d = 0; d < n; d++)
          if (s != d) p2pLinksAt.push_back({c, s, d});
  }

  // Device struct pool.
  size_t offComms = 0;
  size_t offPeers = offComms + n * sizeof(ncclKernelCommAndChannels);
  size_t offPeerPtrs = offPeers + (size_t)n * G * n * sizeof(ncclDevChannelPeer);
  size_t offUserRanks = offPeerPtrs + (size_t)n * G * (n + 1) * sizeof(ncclDevChannelPeer*);
  size_t offRankToIndex = offUserRanks + (size_t)n * G * n * sizeof(int);
  size_t offIdentity = offRankToIndex + (size_t)n * G * n * sizeof(int);
  size_t structBytes = offIdentity + n * sizeof(int);

  CUDA_TRY(cudaMalloc(&comm->dStructs, structBytes));
  size_t const linksTotal = std::max<size_t>(1, links.size()) * linkBytes + p2pLinksAt.size() * p2pLinkBytes;
  if (comm->linksAlloc) {
    comm->dLinks = (char*)comm->linksAlloc(linksTotal, comm->linksCtx);
    if (!comm->dLinks) return fail("connection memory (%zu bytes) from the caller: allocation failed", linksTotal);
  } else {
    CUDA_TRY(cudaMalloc(&comm->dLinks, linksTotal));
    CUDA_TRY(cudaMemset(comm->dLinks, 0, linksTotal));
  }
  CUDA_TRY(cudaEventCreateWithFlags(&comm->event, cudaEventDisableTiming));
  comm->rankSlots.resize(n);
  int const perRank = sizeof(comm->rankSlots[0].slots) / sizeof(comm->rankSlots[0].slots[0]);
  CUDA_TRY(cudaHostAlloc(&comm->hRankArgs, (size_t)n * perRank * kArgsStride, cudaHostAllocDefault));
  CUDA_TRY(cudaMalloc(&comm->dRankArgs, (size_t)n * perRank * kArgsStride));
  for (int r = 0; r < n; r++)
    for (int i = 0; i < perRank; i++) {
      smcclShared::Slot& slot = comm->rankSlots[r].slots[i];
      CUDA_TRY(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
      slot.h = comm->hRankArgs + ((size_t)r * perRank + i) * kArgsStride;
      slot.d = comm->dRankArgs + ((size_t)r * perRank + i) * kArgsStride;
      slot.bytes = kArgsStride;
    }

  char* base = comm->dStructs;
  comm->dComms = (ncclKernelCommAndChannels*)(base + offComms);
  ncclDevChannelPeer* dPeers = (ncclDevChannelPeer*)(base + offPeers);
  comm->dPeers = dPeers;
  ncclDevChannelPeer** dPeerPtrs = (ncclDevChannelPeer**)(base + offPeerPtrs);
  int* dUserRanks = (int*)(base + offUserRanks);
  int* dRankToIndex = (int*)(base + offRankToIndex);
  int* dIdentity = (int*)(base + offIdentity);

  std::vector<char> hStructs(structBytes, 0);
  auto* hComms = (ncclKernelCommAndChannels*)(hStructs.data() + offComms);
  auto* hPeers = (ncclDevChannelPeer*)(hStructs.data() + offPeers);
  auto* hPeerPtrs = (ncclDevChannelPeer**)(hStructs.data() + offPeerPtrs);
  auto* hUserRanks = (int*)(hStructs.data() + offUserRanks);
  auto* hRankToIndex = (int*)(hStructs.data() + offRankToIndex);
  auto* hIdentity = (int*)(hStructs.data() + offIdentity);
  for (int r = 0; r < n; r++) hIdentity[r] = r;

  // Connectors (transport/p2p.cc, same-process case).
  for (size_t l = 0; l < links.size(); l++) {
    int c, src, dst;
    std::tie(c, src, dst) = links[l];
    char* link = comm->dLinks + l * linkBytes;
    auto* sendCtrl = (SendCtrl*)link;
    auto* recvCtrl = (RecvCtrl*)(link + kCtrlBytes);
    char* buff = link + 2 * kCtrlBytes;
    ncclConnInfo conn;
    memset(&conn, 0, sizeof(conn));
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      conn.buffs[p] = buff;
      buff += comm->buffSizes[p];
    }
    conn.tail = &recvCtrl->tail;
    conn.head = &sendCtrl->head;
    conn.ptrExchange = &sendCtrl->ptrExchange;
    conn.redOpArgExchange = sendCtrl->redOpArgExchange;
    conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
    hPeers[((size_t)src * G + c) * n + dst].send[0] = conn;
    hPeers[((size_t)dst * G + c) * n + src].recv[0] = conn;
  }
  // The p2p connectors made now (process per rank), at index 1 as p2pConnect makes them.
  for (size_t l = 0; l < p2pLinksAt.size(); l++) {
    int c, src, dst;
    std::tie(c, src, dst) = p2pLinksAt[l];
    char* link = comm->dLinks + std::max<size_t>(1, links.size()) * linkBytes + l * p2pLinkBytes;
    comm->p2pLinks[p2pLinksAt[l]] = nullptr;  // in dLinks: not freed on its own
    auto* sendCtrl = (SendCtrl*)link;
    auto* recvCtrl = (RecvCtrl*)(link + kCtrlBytes);
    ncclConnInfo conn;
    memset(&conn, 0, sizeof(conn));
    conn.buffs[NCCL_PROTO_SIMPLE] = link + 2 * kCtrlBytes;
    conn.tail = &recvCtrl->tail;
    conn.head = &sendCtrl->head;
    conn.ptrExchange = &sendCtrl->ptrExchange;
    conn.redOpArgExchange = sendCtrl->redOpArgExchange;
    conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
    hPeers[((size_t)src * G + c) * n + dst].send[1] = conn;
    hPeers[((size_t)dst * G + c) * n + src].recv[1] = conn;
  }

  for (int r = 0; r < n; r++) {
    ncclKernelComm& kc = hComms[r].comm;
    kc.rank = r;
    kc.nRanks = n;
    kc.node = r / cfg.localRanks;
    kc.nNodes = comm->nNodes;
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) kc.buffSizes[p] = comm->buffSizes[p];
    kc.p2pChunkSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
    kc.isAllNvlink = 1;
    kc.denseToUserRank = dIdentity;
    kc.rankToLocalRank = dIdentity;
    kc.abortFlag = comm->shared->dAbort;
    kc.channels = comm->dComms[r].channels;
    for (int c = 0; c < MAXCHANNELS; c++) {
      ncclDevChannel& ch = hComms[r].channels[c];
      ch.ring.prev = ch.ring.next = -1;
      ch.tree.up = -1;
      for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) ch.tree.down[i] = -1;
      if (c >= G) continue;
      size_t rc = (size_t)r * G + c;
      for (int p = 0; p < n; p++) hPeerPtrs[rc * (n + 1) + p] = dPeers + rc * n + p;
      hPeerPtrs[rc * (n + 1) + n] = nullptr;
      ch.peers = dPeerPtrs + rc * (n + 1);
      ch.ring = topo.ring[c * n + r];
      // userRanks: ring order starting from this rank (channel.cc setupChannel).
      std::vector<int> const& order = topo.ringOrder[c];
      int ixRank = int(std::find(order.begin(), order.end(), r) - order.begin());
      for (int i = 0; i < n; i++) {
        hUserRanks[rc * n + i] = order[(i + ixRank) % n];
        hRankToIndex[rc * n + order[(i + ixRank) % n]] = i;
      }
      ch.ring.userRanks = dUserRanks + rc * n;
      ch.ring.rankToIndex = dRankToIndex + rc * n;
      ch.tree = topo.tree[c * n + r];
    }
  }
  CUDA_TRY(cudaMemcpy(comm->dStructs, hStructs.data(), structBytes, cudaMemcpyHostToDevice));
  return 0;
}

int commInit(smcclConfig const& cfg, smcclShared* shared, smcclLinksAlloc alloc, void* ctx, smcclComm** out) {
  if (checkStructSizes()) return 1;
  smcclComm* comm = new smcclComm();
  comm->cfg = cfg;
  comm->shared = shared;
  comm->linksAlloc = alloc;
  comm->linksCtx = ctx;
  shared->refs++;
  if (commSetup(comm)) {
    std::string err = lastError;
    commFree(comm);
    lastError = err;
    return 1;
  }
  *out = comm;
  return 0;
}

}  // namespace

extern "C" int smcclCommCreate(smcclComm_t* out, smcclConfig const* config) {
  return smcclCommCreateExt(out, config, nullptr, nullptr);
}

extern "C" int smcclCommCreateExt(smcclComm_t* out, smcclConfig const* config, smcclLinksAlloc alloc, void* ctx) {
  smcclConfig cfg = *config;
  if (cfg.nRanks < 1) return fail("nRanks must be >= 1");
  if (cfg.nChannels < 1 || cfg.nChannels > MAXCHANNELS) return fail("nChannels must be in [1, %d]", MAXCHANNELS);
  if (cfg.localRanks <= 0) cfg.localRanks = cfg.nRanks;
  if (cfg.nRanks % cfg.localRanks != 0) return fail("localRanks must divide nRanks");
  smcclShared* shared = nullptr;
  if (sharedCreate(&shared)) {
    std::string err = lastError;
    sharedRelease(shared);
    lastError = err;
    return 1;
  }
  int ret = commInit(cfg, shared, alloc, ctx, out);
  sharedRelease(shared);  // the communicator holds its own reference
  return ret;
}

extern "C" int smcclCommSplit(smcclComm_t parent, int nRanks, int const* ranks, smcclComm_t* child) {
  return smcclCommSplitExt(parent, nRanks, ranks, nullptr, nullptr, child);
}

extern "C" int smcclCommSplitExt(smcclComm_t parent, int nRanks, int const* ranks, smcclLinksAlloc alloc, void* ctx,
                                 smcclComm_t* child) {
  int const pn = parent->cfg.nRanks, pLocal = parent->cfg.localRanks;
  if (parent->shared->broken) return fail("parent communicator was aborted");
  if (nRanks < 1 || nRanks > pn) return fail("split: nRanks must be in [1, %d]", pn);
  std::vector<char> seen(pn, 0);
  for (int i = 0; i < nRanks; i++) {
    if (ranks[i] < 0 || ranks[i] >= pn) return fail("split: rank %d out of range [0, %d)", ranks[i], pn);
    if (seen[ranks[i]]++) return fail("split: rank %d listed twice", ranks[i]);
  }
  // Nodes of the child: runs of consecutive entries on the same parent node.
  int runLen = 0;
  std::set<int> nodesSeen;
  for (int i = 0; i < nRanks;) {
    int node = ranks[i] / pLocal, j = i;
    while (j < nRanks && ranks[j] / pLocal == node) j++;
    if (!nodesSeen.insert(node).second)
      return fail("split: ranks of parent node %d are not consecutive in the rank list", node);
    if (runLen != 0 && j - i != runLen)
      return fail("split: nodes contribute different numbers of ranks (%d and %d)", runLen, j - i);
    runLen = j - i;
    i = j;
  }
  smcclConfig cfg = parent->cfg;
  cfg.nRanks = nRanks;
  cfg.localRanks = runLen;
  return commInit(cfg, parent->shared, alloc, ctx, child);
}

extern "C" int smcclCommGetConfig(smcclComm_t comm, smcclConfig* config) {
  *config = comm->cfg;
  return 0;
}

extern "C" int smcclCommDestroy(smcclComm_t comm) {
  if (comm) commFree(comm);
  return 0;
}

namespace {

// From enqueue.cc calcCollChunking, ring/tree cases.
uint32_t collChunkSize(smcclComm* comm, int func, int algo, int proto, size_t nBytes, int nChannels) {
  size_t grainSize = ncclProtoGrainSize(proto);
  int stepSize = comm->buffSizes[proto] / NCCL_STEPS;
  int chunkSteps = (proto == NCCL_PROTO_SIMPLE && algo == NCCL_ALGO_RING) ? chunkStepsFor(func) : 1;
  int chunkSize = stepSize * chunkSteps;
  if (proto == NCCL_PROTO_LL) chunkSize /= 2;
  if (proto == NCCL_PROTO_LL128) chunkSize = (chunkSize / NCCL_LL128_LINEELEMS) * NCCL_LL128_DATAELEMS;
  if (algo == NCCL_ALGO_TREE && proto == NCCL_PROTO_LL128) {
    int nNodes = comm->nNodes;
    float ppn = comm->cfg.nRanks / (float)nNodes;
    float nstepsLL128 = 1 + log2iHost(nNodes) + 0.1 * ppn;
    while (nBytes / (nChannels * chunkSize) < nstepsLL128 * 64 / ppn && chunkSize > 131072) chunkSize /= 2;
    while (nBytes / (nChannels * chunkSize) < nstepsLL128 * 16 / ppn && chunkSize > 32768) chunkSize /= 2;
  } else if (func == ncclFuncAllGather && algo == NCCL_ALGO_PAT) {
    while (chunkSize * nChannels * 32 > nBytes && chunkSize > 65536) chunkSize /= 2;
  } else if (func == ncclFuncReduceScatter && algo == NCCL_ALGO_PAT) {
    while (chunkSize * nChannels * 16 > nBytes && chunkSize > 65536) chunkSize /= 2;
  }
  chunkSize = chunkSize / grainSize * grainSize;
  return chunkSize;
}

// From enqueue.cc scheduleCollTasksToPlan, non-collnet branch, for a plan
// holding one task. nUse caps the channels the task may spread over
// (task->nMaxChannels); comm->cfg.nChannels plays nMaxChannels[kind].
void partitionColl(smcclComm* comm, int func, int algo, int proto, size_t count, int elementSize, int nUse,
                   ncclDevWorkColl* devWork) {
  int const nRanks = comm->cfg.nRanks;
  int const nMaxChannelsKind = comm->cfg.nChannels;
  constexpr size_t MinTrafficPerChannel = 32 << 10;
  size_t taskTrafficBytes = count * elementSize * trafficPerByteFor(func, nRanks);
  size_t trafficBytesKind = std::max(MinTrafficPerChannel, taskTrafficBytes);
  int nChannelsKind = std::min(nUse, nMaxChannelsKind);
  size_t trafficPerChannel = divUp(trafficBytesKind / nChannelsKind, 16) * 16;
  int channelId = 0;
  size_t currentTraffic = 0;

  int trafficPerByte = trafficPerByteFor(func, nRanks);
  if (proto == NCCL_PROTO_LL) trafficPerByte *= 4;
  size_t cellSize = divUp(divUp(MinTrafficPerChannel, (size_t)trafficPerByte), 16) * 16;
  int elementsPerCell = cellSize / elementSize;
  size_t cells = divUp(count * elementSize, cellSize);
  size_t trafficPerCell = cellSize * trafficPerByte;
  size_t cellsPerChannel = std::min(cells, divUp(trafficPerChannel, trafficPerCell));
  size_t cellsLo;
  if (channelId + 1 == nMaxChannelsKind) {
    cellsLo = cells;
  } else {
    cellsLo = std::min(cells, divUp((trafficPerChannel - currentTraffic), trafficPerCell));
  }
  int nMidChannels = (cells - cellsLo) / cellsPerChannel;
  size_t cellsHi = (cells - cellsLo) % cellsPerChannel;
  int nChannels = (cellsLo != 0 ? 1 : 0) + nMidChannels + (cellsHi != 0 ? 1 : 0);
  if (nMaxChannelsKind < channelId + nChannels) {
    nMidChannels = nMaxChannelsKind - channelId - 2;
    cellsPerChannel = (cells - cellsLo) / (nMidChannels + 1);
    cellsHi = cellsPerChannel + (cells - cellsLo) % (nMidChannels + 1);
  }
  if (cellsHi == 0 && nMidChannels != 0) {
    cellsHi = cellsPerChannel;
    nMidChannels -= 1;
  }
  if (cellsLo == 0) {
    channelId += 1;
    if (nMidChannels == 0) {
      cellsLo = cellsHi;
      cellsHi = 0;
    } else {
      cellsLo = cellsPerChannel;
      nMidChannels -= 1;
    }
  }
  size_t countMid = nMidChannels != 0 ? cellsPerChannel * elementsPerCell : 0;
  size_t countLo = cellsLo * elementsPerCell;
  size_t countHi = cellsHi * elementsPerCell;
  (countHi != 0 ? countHi : countLo) -= cells * elementsPerCell - count;

  nChannels = (countLo != 0 ? 1 : 0) + nMidChannels + (cellsHi != 0 ? 1 : 0);

  devWork->channelLo = channelId;
  devWork->channelHi = channelId + nChannels - 1;
  devWork->cbd.countLo = countLo;
  devWork->cbd.countMid = countMid;
  devWork->cbd.countHi = countHi;

  size_t globalBytesPerElement = elementSize * maxSendRecvCount(func, nRanks, 1);
  size_t grainSize = ncclProtoGrainSize(proto);
  if (countLo != 0)
    devWork->cbd.chunkGrainsLo = collChunkSize(comm, func, algo, proto, globalBytesPerElement * countLo, 1) / grainSize;
  if (countHi != 0)
    devWork->cbd.chunkGrainsHi = collChunkSize(comm, func, algo, proto, globalBytesPerElement * countHi, 1) / grainSize;
  if (nMidChannels != 0)
    devWork->cbd.chunkGrainsMid =
      collChunkSize(comm, func, algo, proto, globalBytesPerElement * countMid, 1) / grainSize;
  devWork->direct = 0;
}

// Threads per CTA (tuning_general.cc defaults plus the adjustments in
// ncclTopoGetAlgoInfo).
int nThreadsFor(int algo, int proto) {
  int nt = proto == NCCL_PROTO_SIMPLE ? NCCL_SIMPLE_MAX_NTHREADS
         : proto == NCCL_PROTO_LL     ? NCCL_LL_MAX_NTHREADS
                                      : NCCL_LL128_MAX_NTHREADS;
  if (proto == NCCL_PROTO_SIMPLE && algo == NCCL_ALGO_RING) nt += WARP_SIZE;
  if (proto == NCCL_PROTO_SIMPLE && algo == NCCL_ALGO_TREE) nt += 4 * WARP_SIZE;
  if (algo == NCCL_ALGO_TREE) nt = NCCL_MAX_NTHREADS;
  if (algo == NCCL_ALGO_PAT) nt = NCCL_MAX_NTHREADS;
  return nt;
}

}  // namespace

namespace {

// One collective, ready to launch.
struct Op {
  smcclComm* comm;
  void* kernel;
  int nCh, nThreads, dynSmem, maxCtas;  // maxCtas: co-resident CTAs of this kernel
  cudaStream_t stream;
  uint64_t channelMask;
  int coll;
  ncclDevWorkColl work;
  std::vector<void const*> send;
  std::vector<void*> recv;
  size_t copyBytes = 0;  // nRanks == 1: the collective is a copy of this many bytes, no kernel
  // Point-to-point: each rank's whole argument blob, built by prepareP2p (all
  // the same size); empty for collectives, whose blobs fillArgs writes.
  std::vector<std::vector<char>> blobs;
};

// Per-kernel attributes, queried once.
struct KernelInfo {
  cudaFuncAttributes attr;
  int dynSet = -1;                          // MaxDynamicSharedMemorySize set (only ever raised)
  std::map<std::pair<int, int>, int> perSm;  // (threads, dyn smem) -> CTAs per SM
};

// Guards the kernelInfo cache: smcclEnqueueRank runs for several ranks at once.
std::mutex kernelInfoMutex;

int kernelInfo(void* kernel, KernelInfo** out) {
  static std::map<void*, KernelInfo> cache;
  auto it = cache.find(kernel);
  if (it == cache.end()) {
    KernelInfo ki;
    CUDA_TRY(cudaFuncGetAttributes(&ki.attr, kernel));
    it = cache.emplace(kernel, ki).first;
  }
  *out = &it->second;
  return 0;
}

thread_local int groupDepth = 0;
thread_local std::vector<Op> groupOps;
thread_local std::string groupError;

int prepareOp(smcclComm* comm, int coll, int algo, int proto, int dtype, int redOp, void const* const* sendbuffs,
              void* const* recvbuffs, size_t count, int root, int nChannels, cudaStream_t stream, Op* op) {
  int typeSize = smcclTypeSize(dtype);
  if (typeSize == 0) return fail("unsupported data type %d", dtype);
  if (comm->cfg.nRanks == 1) {
    // As NCCL (enqueue.cc): with one rank every collective copies its input to
    // its output (count elements), with no kernel, whatever the algorithm and
    // protocol.
    if (redOp < 0 || redOp >= smcclNumOps) return fail("unsupported reduction operator %d", redOp);
    op->comm = comm;
    op->stream = stream;
    op->coll = coll;
    op->send.assign(sendbuffs, sendbuffs + 1);
    op->recv.assign(recvbuffs, recvbuffs + 1);
    op->copyBytes = count * typeSize;
    return 0;
  }
  int const n = comm->cfg.nRanks;
  // As enqueue.cc: AllGather and Broadcast move bytes (int8, FuncCopy), so
  // count is in bytes; the reduction operator is not used.
  bool copy = coll == smcclAllGather || coll == smcclBroadcast;
  int devOp = ncclDevSum;
  uint64_t opArg = 0;
  if (copy) {
    count *= typeSize;
    typeSize = 1;
  } else if (hostToDevRedOp(redOp, dtype, n, &devOp, &opArg)) {
    return 1;
  }
  void* kernel = findKernel(coll, algo, proto, devOp, dtype);
  if (!kernel)
    return fail("no kernel for coll=%d algo=%d proto=%d dtype=%d redOp=%d", coll, algo, proto, dtype, redOp);
  if (algo == NCCL_ALGO_PAT && (comm->cfg.localRanks != 1 || comm->cfg.nRanks < 2))
    return fail("PAT needs localRanks == 1 and nRanks >= 2 (one-rank-per-node path)");
  // NCCL 2.32's PAT reduce-scatter (prims_simple.h, patReduce) calls
  // reduceCopy with PreOpSrcs = 0 and postOp = false, so ncclAvg's scaling
  // (PreMulSum, SumPostDiv) is never applied: the result would be the sum.
  if (algo == NCCL_ALGO_PAT && (devOp == ncclDevPreMulSum || devOp == ncclDevSumPostDiv))
    return fail("PAT does not apply ncclAvg (NCCL's patReduce skips the pre/post op); use Ring");
  int const elementSize = typeSize;
  int nUse = nChannels > 0 ? std::min(nChannels, comm->cfg.nChannels) : comm->cfg.nChannels;

  ncclDevWorkColl& work = op->work;
  memset(&work, 0, sizeof(work));
  partitionColl(comm, coll, algo, proto, count, elementSize, nUse, &work);
  int nt = nThreadsFor(algo, proto);
  work.nWarps = nt / WARP_SIZE;
  work.root = root;
  work.redOpArg = opArg;
  work.redOpArgIsPtr = 0;
  work.isOneRPN = comm->cfg.localRanks == 1;
  op->nCh = work.channelHi - work.channelLo + 1;
  op->channelMask = 0;
  for (int c = work.channelLo; c <= work.channelHi; c++) op->channelMask |= 1ull << c;

  size_t offWork = (sizeof(ncclDevKernelArgs) + op->nCh * sizeof(ncclDevWorkBatch) + 15) / 16 * 16;
  if (offWork + sizeof(ncclDevWorkColl) > kArgsStride) return fail("kernel args exceed %zu bytes", kArgsStride);

  std::lock_guard<std::mutex> kiLock(kernelInfoMutex);
  KernelInfo* ki;
  if (kernelInfo(kernel, &ki)) return 1;
  cudaFuncAttributes const& attr = ki->attr;
  int dyn = ncclShmemDynamicSize(comm->arch);
  if (comm->cfg.oneCtaPerSm) {
    // Two CTAs fit on an SM if 2 * (static + dynamic + reserved) <= smemPerSm.
    int pad = comm->smemPerSm / 2 - comm->smemReserved - (int)attr.sharedSizeBytes + 16;
    dyn = std::max(dyn, pad);
  }
  dyn = (dyn + 15) / 16 * 16;
  if ((int)attr.sharedSizeBytes + dyn > comm->smemOptin)
    return fail("shared memory %zu + %d exceeds %d", attr.sharedSizeBytes, dyn, comm->smemOptin);
  if (ki->dynSet < dyn) {
    CUDA_TRY(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    ki->dynSet = dyn;
  }
  int& perSm = ki->perSm[{nt, dyn}];
  if (perSm == 0) CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, nt, dyn));
  op->comm = comm;
  op->kernel = kernel;
  op->nThreads = nt;
  op->dynSmem = dyn;
  op->maxCtas = perSm * comm->nSms;
  op->stream = stream;
  op->coll = coll;
  op->send.assign(sendbuffs, sendbuffs + n);
  op->recv.assign(recvbuffs, recvbuffs + n);
  if (op->nCh * n > op->maxCtas)
    return fail("%d ranks x %d channels exceed the %d CTAs a cooperative launch can hold", n, op->nCh, op->maxCtas);
  return 0;
}

// Kernel arguments of rank r of op, at blob (zeroed by the caller):
// ncclDevKernelArgs, one work batch per channel at offBatches, the work at
// offWork.
void fillArgs(Op const& op, int r, size_t offBatches, size_t offWork, char* blob) {
  auto* args = (ncclDevKernelArgs*)blob;
  args->comm = &op.comm->dComms[r].comm;
  args->channelMask = op.channelMask;
  args->workStorageType = ncclDevWorkStorageTypeArgs;
  args->workMask = 0;
  args->workBuf = nullptr;
  auto* batches = (ncclDevWorkBatch*)(blob + offBatches);
  for (int b = 0; b < op.nCh; b++) {
    batches[b].nextJump = 0;
    batches[b].nextExtends = 0;
    batches[b].workType = ncclDevWorkTypeColl;
    batches[b].funcId = 0;
    batches[b].func = op.coll;
    batches[b].offsetBase = offWork;
    batches[b].offsetBitset = 1;
  }
  auto* w = (ncclDevWorkColl*)(blob + offWork);
  *w = op.work;
  w->sendbuff = (void*)op.send[r];
  w->recvbuff = op.recv[r];
}

bool fusable(Op const& a, Op const& b) {
  return a.kernel == b.kernel && a.nCh == b.nCh && a.nThreads == b.nThreads && a.dynSmem == b.dynSmem &&
         a.stream == b.stream && a.comm->shared == b.comm->shared;
}

// One cooperative launch for ops[idx[0..]]: blockIdx.y runs over the ranks of
// each op in turn.
int launch(std::vector<Op> const& ops, std::vector<int> const& idx) {
  Op const& first = ops[idx[0]];
  smcclShared* sh = first.comm->shared;
  int nRanks = 0;
  for (int i : idx) nRanks += ops[i].comm->cfg.nRanks;
  size_t bytes = (size_t)nRanks * kArgsStride;

  size_t offBatches = sizeof(ncclDevKernelArgs);
  size_t offWork = (offBatches + first.nCh * sizeof(ncclDevWorkBatch) + 15) / 16 * 16;
  size_t used = offWork + sizeof(ncclDevWorkColl);  // kernels read only this prefix of each blob
  for (int i : idx)
    if (!ops[i].blobs.empty()) used = std::max(used, ops[i].blobs[0].size());
  std::vector<char>& blobs = sh->scratch;
  blobs.assign((size_t)nRanks * used, 0);
  int y = 0;
  for (int i : idx) {
    Op const& op = ops[i];
    for (int r = 0; r < op.comm->cfg.nRanks; r++, y++) {
      if (!op.blobs.empty())
        memcpy(blobs.data() + (size_t)y * used, op.blobs[r].data(), op.blobs[r].size());
      else
        fillArgs(op, r, offBatches, offWork, blobs.data() + (size_t)y * used);
    }
  }
  smcclShared::Slot* match = nullptr;
  for (auto& sl : sh->slots)
    if (sl.used && sl.stream == first.stream && sl.used_bytes == used && sl.contents == blobs) match = &sl;
  smcclShared::Slot& slot = match ? *match : sh->slots[sh->nextSlot];
  if (!match) {
    sh->nextSlot = (sh->nextSlot + 1) % kArgSlots;
    if (slot.used) CUDA_TRY(cudaEventSynchronize(slot.done));
    slot.used = false;
    slot.contents.clear();
    if (slot.bytes < bytes) {
      cudaFreeHost(slot.h);
      cudaFree(slot.d);
      slot.h = slot.d = nullptr;
      slot.bytes = 0;
      CUDA_TRY(cudaHostAlloc(&slot.h, bytes, cudaHostAllocDefault));
      CUDA_TRY(cudaMalloc(&slot.d, bytes));
      slot.bytes = bytes;
    }
    for (int r = 0; r < nRanks; r++)
      memcpy(slot.h + (size_t)r * kArgsStride, blobs.data() + (size_t)r * used, used);
    // Copy up to the last rank's prefix; bytes between prefixes are not read.
    CUDA_TRY(cudaMemcpyAsync(slot.d, slot.h, (size_t)(nRanks - 1) * kArgsStride + used, cudaMemcpyHostToDevice,
                             first.stream));
    slot.contents.swap(blobs);
    slot.used_bytes = used;
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(first.nCh, nRanks, 1);
  cfg.blockDim = dim3(first.nThreads, 1, 1);
  cfg.dynamicSmemBytes = first.dynSmem;
  cfg.stream = first.stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  char const* argsPtr = slot.d;
  size_t stride = kArgsStride;
  void* kargs[] = {(void*)&argsPtr, (void*)&stride};
  cudaError_t e = cudaLaunchKernelExC(&cfg, first.kernel, kargs);
  // Record even on failure so that the slot's event matches the copy above.
  CUDA_TRY(cudaEventRecord(slot.done, first.stream));
  slot.used = true;
  slot.stream = first.stream;
  if (e != cudaSuccess) return fail("cudaLaunchKernelExC: %s", cudaGetErrorString(e));
  for (int i : idx) {
    int* ll = ops[i].comm->lastLaunch;
    ll[0] = first.nCh;
    ll[1] = nRanks;
    ll[2] = first.nThreads;
    ll[3] = first.dynSmem;
  }
  return 0;
}

// Pack ops into as few launches as possible. An op joins the first launch
// that is fusable, has room, and comes after every launch already holding its
// communicator; launches are issued in order, so each communicator's ops stay
// in enqueue order.
int launchAll(std::vector<Op> const& ops) {
  std::vector<std::vector<int>> launches;
  std::vector<int> ctas;
  std::vector<std::pair<smcclComm*, int>> lastOf;  // communicator -> last launch holding it
  std::vector<int> copies;
  for (int i = 0; i < (int)ops.size(); i++) {
    Op const& op = ops[i];
    if (op.comm->shared->broken) return fail("communicator was aborted; create a new one");
    if (op.copyBytes) {
      copies.push_back(i);
      continue;
    }
    int start = 0;
    for (auto& lo : lastOf)
      if (lo.first == op.comm) start = std::max(start, lo.second + 1);
    int need = op.nCh * op.comm->cfg.nRanks, L = -1;
    for (int l = start; l < (int)launches.size() && L < 0; l++)
      if (fusable(ops[launches[l][0]], op) && ctas[l] + need <= op.maxCtas) L = l;
    if (L < 0) {
      L = (int)launches.size();
      launches.emplace_back();
      ctas.push_back(0);
    }
    launches[L].push_back(i);
    ctas[L] += need;
    lastOf.push_back({op.comm, L});
  }
  for (auto const& idx : launches)
    if (launch(ops, idx)) return 1;
  // One-rank communicators: their ops are only copies, so issuing them after
  // the launches keeps every communicator's order.
  for (int i : copies) {
    Op const& op = ops[i];
    if (op.send[0] != op.recv[0])
      CUDA_TRY(cudaMemcpyAsync(op.recv[0], op.send[0], op.copyBytes, cudaMemcpyDeviceToDevice, op.stream));
  }
  return 0;
}

// ---- Point-to-point ----

// Connectors of (channel c, src -> dst) at index 1, as transport/p2p.cc sets
// up p2p connections (Primitives<..., P2p=1> in sendrecv.h use connIndex 1;
// rings and trees use 0). Made on first use, as NCCL connects p2p peers
// lazily. Only the Simple buffer: smcclSendRecv never selects LL.
int p2pConnect(smcclComm* comm, int c, int src, int dst) {
  auto key = std::make_tuple(c, src, dst);
  if (comm->p2pLinks.count(key)) return 0;
  if (comm->linksAlloc)
    return fail("no p2p connection %d -> %d on channel %d: with smcclCommCreateExt they are made at creation, on "
                "%d channels (SMCCL_P2P_CHANNELS)", src, dst, c, comm->p2pChannels);
  size_t const buffBytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
  size_t const bytes = 2 * kCtrlBytes + buffBytes;
  char* link;
  CUDA_TRY(cudaMalloc(&link, bytes));
  comm->p2pLinks[key] = link;
  CUDA_TRY(cudaMemset(link, 0, bytes));
  ncclConnInfo conn;
  memset(&conn, 0, sizeof(conn));
  auto* sendCtrl = (SendCtrl*)link;
  auto* recvCtrl = (RecvCtrl*)(link + kCtrlBytes);
  conn.buffs[NCCL_PROTO_SIMPLE] = link + 2 * kCtrlBytes;
  conn.tail = &recvCtrl->tail;
  conn.head = &sendCtrl->head;
  conn.ptrExchange = &sendCtrl->ptrExchange;
  conn.redOpArgExchange = sendCtrl->redOpArgExchange;
  conn.stepSize = buffBytes / NCCL_STEPS;
  int const n = comm->cfg.nRanks, G = comm->cfg.nChannels;
  ncclDevChannelPeer* sp = comm->dPeers + ((size_t)src * G + c) * n + dst;
  ncclDevChannelPeer* rp = comm->dPeers + ((size_t)dst * G + c) * n + src;
  CUDA_TRY(cudaMemcpy(&sp->send[1], &conn, sizeof(conn), cudaMemcpyHostToDevice));
  CUDA_TRY(cudaMemcpy(&rp->recv[1], &conn, sizeof(conn), cudaMemcpyHostToDevice));
  return 0;
}

// Launch shape of a kernel (as in prepareOp): dynamic shared memory and the
// CTAs a cooperative launch can hold.
int kernelShape(smcclComm* comm, void* kernel, int nt, int* dynOut, int* maxCtas) {
  std::lock_guard<std::mutex> kiLock(kernelInfoMutex);
  KernelInfo* ki;
  if (kernelInfo(kernel, &ki)) return 1;
  int dyn = ncclShmemDynamicSize(comm->arch);
  if (comm->cfg.oneCtaPerSm) {
    int pad = comm->smemPerSm / 2 - comm->smemReserved - (int)ki->attr.sharedSizeBytes + 16;
    dyn = std::max(dyn, pad);
  }
  dyn = (dyn + 15) / 16 * 16;
  if ((int)ki->attr.sharedSizeBytes + dyn > comm->smemOptin)
    return fail("shared memory %zu + %d exceeds %d", ki->attr.sharedSizeBytes, dyn, comm->smemOptin);
  if (ki->dynSet < dyn) {
    CUDA_TRY(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    ki->dynSet = dyn;
  }
  int& perSm = ki->perSm[{nt, dyn}];
  if (perSm == 0) CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, nt, dyn));
  *dynOut = dyn;
  *maxCtas = perSm * comm->nSms;
  return 0;
}

// Parts (channels) a transfer is split over: at least 32 KB each, as many as
// the p2p channels allow. Sender and receiver compute it from the same bytes.
int p2pParts(size_t bytes, int nP2p) {
  size_t const parts = (bytes + (32 << 10) - 1) / (32 << 10);
  return (int)std::min<size_t>(std::max<size_t>(parts, 1), nP2p);
}

// The kernel arguments of every rank for one smcclSendRecv call, following
// enqueue.cc's p2p scheduling for one node: round d pairs rank r's send to
// r + d with its receive from r - d in one ncclDevWorkP2p; the round's first
// channel is ncclP2pChannelBaseForRound (bit-reversed round); a transfer's
// parts go to consecutive channels from there (ncclP2pChannelForPart). Each
// channel's works are listed in batches of at most
// NCCL_MAX_DEV_WORK_P2P_PER_BATCH, chained with nextJump; block x starts at
// batch x.
int prepareP2p(smcclComm* comm, int nOps, smcclP2pOp const* ops, int nChannels, cudaStream_t stream, Op* op,
               int rankOnly = -1) {
  int const n = comm->cfg.nRanks, G = comm->cfg.nChannels;
  int cap = nChannels > 0 ? std::min(nChannels, G) : G;
  if (comm->linksAlloc && comm->p2pChannels == 0)
    return fail("no p2p channels (SMCCL_P2P_CHANNELS=0 when the communicator was made)");
  if (comm->p2pChannels) cap = std::min(cap, comm->p2pChannels);
  int nP2p = 1;
  while (nP2p * 2 <= cap) nP2p *= 2;
  int const logP2p = log2Up(nP2p);
  // sendOf[r * n + d], recvOf[r * n + d]: index of the transfer of round d, or -1.
  std::vector<int> sendOf((size_t)n * n, -1), recvOf((size_t)n * n, -1);
  for (int i = 0; i < nOps; i++) {
    smcclP2pOp const& o = ops[i];
    if (o.src < 0 || o.src >= n || o.dst < 0 || o.dst >= n)
      return fail("transfer %d: ranks %d -> %d out of range (%d ranks)", i, o.src, o.dst, n);
    if (o.bytes == 0) continue;
    if (!o.sendbuff || !o.recvbuff) return fail("transfer %d: null buffer", i);
    int const d = (o.dst - o.src + n) % n;
    if (sendOf[(size_t)o.src * n + d] >= 0)
      return fail("transfers %d and %d both go from rank %d to rank %d", sendOf[(size_t)o.src * n + d], i, o.src,
                  o.dst);
    sendOf[(size_t)o.src * n + d] = i;
    recvOf[(size_t)o.dst * n + d] = i;
  }
  for (int i = 0; i < nOps; i++) {
    smcclP2pOp const& o = ops[i];
    if (o.bytes == 0 || o.src == o.dst) continue;
    int const d = (o.dst - o.src + n) % n;
    int const base = reverseBits(d & (nP2p - 1), logP2p);
    for (int p = 0; p < p2pParts(o.bytes, nP2p); p++)
      if (p2pConnect(comm, ncclP2pChannelForPart(nP2p, base, p), o.src, o.dst)) return 1;
  }
  void* kernel = findKernel(ncclFuncSendRecv, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE, -1, -1);
  if (!kernel) return fail("no SendRecv kernel");
  int const nt = NCCL_MAX_NTHREADS;
  int dyn, maxCtas;
  if (kernelShape(comm, kernel, nt, &dyn, &maxCtas)) return 1;
  if (nP2p * (rankOnly >= 0 ? 1 : n) > maxCtas)
    return fail("%d ranks x %d channels exceed the %d CTAs a cooperative launch can hold", n, nP2p, maxCtas);
  uint8_t const chunk = u32fp8Encode(comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS);

  // Every rank's works and its batches.
  std::vector<std::vector<ncclDevWorkP2p>> works(n);
  std::vector<std::vector<ncclDevWorkBatch>> batches(n);
  size_t maxBlob = 0;
  size_t const offBatches = sizeof(ncclDevKernelArgs);
  for (int r = 0; r < n; r++) {
    for (int d = 0; d < n; d++) {
      int const s = sendOf[(size_t)r * n + d], v = recvOf[(size_t)r * n + d];
      if (s < 0 && v < 0) continue;
      ncclDevWorkP2p w;
      memset(&w, 0, sizeof(w));
      w.nP2pChannels = nP2p;
      w.channelBase = reverseBits(d & (nP2p - 1), logP2p);
      w.sendRank = w.recvRank = -1;
      if (s >= 0) {
        w.sendRank = ops[s].dst;
        w.sendAddr = (void*)ops[s].sendbuff;
        w.sendBytes = ops[s].bytes;
        w.nSendChannels = p2pParts(ops[s].bytes, nP2p);
        w.sendChunkSize_u32fp8 = chunk;
      }
      if (v >= 0) {
        w.recvRank = ops[v].src;
        w.recvAddr = ops[v].recvbuff;
        w.recvBytes = ops[v].bytes;
        w.nRecvChannels = p2pParts(ops[v].bytes, nP2p);
        w.recvChunkSize_u32fp8 = chunk;
      }
      works[r].push_back(w);
    }
    if (works[r].size() > 64) return fail("rank %d: %zu p2p works exceed 64", r, works[r].size());
    // Per channel: the works with a part on it, in batches of at most 8.
    std::vector<std::vector<std::vector<int>>> chBatches(nP2p);
    for (int c = 0; c < nP2p; c++) {
      std::vector<int> mine;
      for (int i = 0; i < (int)works[r].size(); i++) {
        ncclDevWorkP2p const& w = works[r][i];
        int const part = (c - w.channelBase) & (nP2p - 1);
        if (part < w.nSendChannels || part < w.nRecvChannels) mine.push_back(i);
      }
      for (size_t b = 0; b < mine.size() || b == 0; b += NCCL_MAX_DEV_WORK_P2P_PER_BATCH)
        chBatches[c].emplace_back(mine.begin() + std::min(b, mine.size()),
                                  mine.begin() + std::min(b + NCCL_MAX_DEV_WORK_P2P_PER_BATCH, mine.size()));
    }
    // Heads at index c, further batches appended, linked by nextJump.
    std::vector<ncclDevWorkBatch>& bs = batches[r];
    bs.assign(nP2p, ncclDevWorkBatch{});
    for (int c = 0; c < nP2p; c++) {
      int prev = c;
      for (size_t b = 0; b < chBatches[c].size(); b++) {
        int ix = c;
        if (b > 0) {
          ix = (int)bs.size();
          bs.emplace_back();
          bs[prev].nextJump = ix - prev;
        }
        ncclDevWorkBatch& batch = bs[ix];
        batch.workType = ncclDevWorkTypeP2p;
        batch.funcId = 0;
        batch.func = ncclFuncSendRecv;
        batch.offsetBitset = 0;
        for (int i : chBatches[c][b]) batch.offsetBitset |= 1ull << i;
        prev = ix;
      }
    }
    size_t const offWork = (offBatches + bs.size() * sizeof(ncclDevWorkBatch) + 15) / 16 * 16;
    for (auto& b : bs) b.offsetBase = offWork;
    maxBlob = std::max(maxBlob, offWork + works[r].size() * sizeof(ncclDevWorkP2p));
  }
  if (maxBlob > kArgsStride) return fail("p2p kernel arguments of %zu bytes exceed %zu", maxBlob, kArgsStride);
  op->blobs.assign(n, std::vector<char>(maxBlob, 0));
  for (int r = 0; r < n; r++) {
    char* blob = op->blobs[r].data();
    auto* args = (ncclDevKernelArgs*)blob;
    args->comm = &comm->dComms[r].comm;
    args->channelMask = (nP2p == 64) ? ~0ull : ((1ull << nP2p) - 1);
    args->workStorageType = ncclDevWorkStorageTypeArgs;
    memcpy(blob + offBatches, batches[r].data(), batches[r].size() * sizeof(ncclDevWorkBatch));
    size_t const offWork = batches[r][0].offsetBase;
    memcpy(blob + offWork, works[r].data(), works[r].size() * sizeof(ncclDevWorkP2p));
  }
  op->comm = comm;
  op->kernel = kernel;
  op->nCh = nP2p;
  op->nThreads = nt;
  op->dynSmem = dyn;
  op->maxCtas = maxCtas;
  op->stream = stream;
  op->coll = ncclFuncSendRecv;
  op->channelMask = (nP2p == 64) ? ~0ull : ((1ull << nP2p) - 1);
  return 0;
}

// Launch rank `rank`'s part of op (its kernel arguments in blob, `used` bytes) on `stream`, one
// launch of its channels (smcclEnqueueRank, smcclSendRecvRank).
int launchRank(smcclComm* comm, int rank, Op const& op, std::vector<char>& blob, size_t used, cudaStream_t stream) {
  smcclComm::RankSlots& rs = comm->rankSlots[rank];
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  CUDA_TRY(cudaStreamIsCapturing(stream, &capture));
  if (capture == cudaStreamCaptureStatusNone && !rs.capH) {
    char const* v = getenv("SMCCL_CAPTURE_ARGS");
    int n = v ? atoi(v) : 0;
    if (n > 0) {
      CUDA_TRY(cudaHostAlloc(&rs.capH, (size_t)n * kArgsStride, cudaHostAllocDefault));
      CUDA_TRY(cudaMalloc(&rs.capD, (size_t)n * kArgsStride));
      rs.capN = n;
    }
  }
  if (capture != cudaStreamCaptureStatusNone) {
    if (!rs.capH)
      return fail("CUDA graph capture needs SMCCL_CAPTURE_ARGS=<entries> and one launch of rank %d before capture",
                  rank);
    if (rs.capNext >= rs.capN)
      return fail("CUDA graph capture: all %d SMCCL_CAPTURE_ARGS entries of rank %d are in use", rs.capN, rank);
    char* h = rs.capH + (size_t)rs.capNext * kArgsStride;
    char* d = rs.capD + (size_t)rs.capNext * kArgsStride;
    rs.capNext++;
    memcpy(h, blob.data(), used);
    CUDA_TRY(cudaMemcpyAsync(d, h, used, cudaMemcpyHostToDevice, stream));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(op.nCh, 1, 1);
    cfg.blockDim = dim3(op.nThreads, 1, 1);
    cfg.dynamicSmemBytes = op.dynSmem;
    cfg.stream = stream;
    char const* argsPtr = d;
    size_t stride = kArgsStride;
    void* kargs[] = {(void*)&argsPtr, (void*)&stride};
    cudaError_t e = cudaLaunchKernelExC(&cfg, op.kernel, kargs);
    if (e != cudaSuccess) return fail("cudaLaunchKernelExC (capture): %s", cudaGetErrorString(e));
    return 0;
  }
  // As in launch: reuse a slot that already holds these arguments on this
  // stream, otherwise the next one once its last launch has completed.
  smcclShared::Slot* match = nullptr;
  for (auto& sl : rs.slots)
    if (sl.used && sl.stream == stream && sl.used_bytes == used && sl.contents == blob) match = &sl;
  smcclShared::Slot& slot = match ? *match : rs.slots[rs.next];
  if (!match) {
    rs.next = (rs.next + 1) % (int)(sizeof(rs.slots) / sizeof(rs.slots[0]));
    if (slot.used) CUDA_TRY(cudaEventSynchronize(slot.done));
    slot.used = false;
    slot.contents.clear();
    memcpy(slot.h, blob.data(), used);
    CUDA_TRY(cudaMemcpyAsync(slot.d, slot.h, used, cudaMemcpyHostToDevice, stream));
    slot.contents.swap(blob);
    slot.used_bytes = used;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(op.nCh, 1, 1);
  cfg.blockDim = dim3(op.nThreads, 1, 1);
  cfg.dynamicSmemBytes = op.dynSmem;
  cfg.stream = stream;
  char const* argsPtr = slot.d;
  size_t stride = kArgsStride;
  void* kargs[] = {(void*)&argsPtr, (void*)&stride};
  cudaError_t e = cudaLaunchKernelExC(&cfg, op.kernel, kargs);
  CUDA_TRY(cudaEventRecord(slot.done, stream));
  slot.used = true;
  slot.stream = stream;
  if (e != cudaSuccess) return fail("cudaLaunchKernelExC: %s", cudaGetErrorString(e));
  return 0;
}

}  // namespace

extern "C" int smcclSendRecv(smcclComm_t comm, int nOps, smcclP2pOp const* ops, int nChannels, void* streamPtr) {
  if (comm->shared->broken) return fail("communicator was aborted; create a new one");
  bool any = false;
  for (int i = 0; i < nOps; i++) any |= ops[i].bytes > 0;
  if (!any) return 0;
  std::vector<Op> v(1);
  if (prepareP2p(comm, nOps, ops, nChannels, (cudaStream_t)streamPtr, &v[0])) {
    if (groupDepth > 0 && groupError.empty()) groupError = lastError;
    return 1;
  }
  if (groupDepth > 0) {
    groupOps.push_back(std::move(v[0]));
    return 0;
  }
  return launchAll(v);
}

extern "C" int smcclP2pConnectAll(smcclComm_t comm) {
  if (comm->linksAlloc) return 0;  // made at creation
  int const n = comm->cfg.nRanks, pc = p2pChannelCap(comm->cfg.nChannels);
  for (int c = 0; c < pc; c++)
    for (int s = 0; s < n; s++)
      for (int d = 0; d < n; d++)
        if (s != d && p2pConnect(comm, c, s, d)) return 1;
  comm->p2pChannels = pc;
  return 0;
}

// For smcclSendRecvGreen (green.cu): make the connections ops need, before any rank's part is launched.
extern "C" int smcclP2pConnectOps(smcclComm_t comm, int nOps, smcclP2pOp const* ops, int nChannels) {
  if (comm->shared->broken) return fail("communicator was aborted; create a new one");
  Op op;
  return prepareP2p(comm, nOps, ops, nChannels, nullptr, &op, 0);
}

extern "C" int smcclSendRecvRank(smcclComm_t comm, int rank, int nOps, smcclP2pOp const* ops, int nChannels,
                                 void* streamPtr) {
  if (comm->shared->broken) return fail("communicator was aborted; create a new one");
  int const n = comm->cfg.nRanks;
  if (rank < 0 || rank >= n) return fail("rank %d out of range", rank);
  bool any = false;
  for (int i = 0; i < nOps; i++) {
    if (ops[i].src != rank && ops[i].dst != rank)
      return fail("transfer %d (%d -> %d) is not rank %d's", i, ops[i].src, ops[i].dst, rank);
    any |= ops[i].bytes > 0;
  }
  if (!any) return 0;
  Op op;
  if (prepareP2p(comm, nOps, ops, nChannels, (cudaStream_t)streamPtr, &op, rank)) return 1;
  std::vector<char>& blob = op.blobs[rank];
  return launchRank(comm, rank, op, blob, blob.size(), (cudaStream_t)streamPtr);
}

extern "C" int smcclEnqueue(smcclComm_t comm, int coll, int algo, int proto, int dtype, int redOp,
                            void const* const* sendbuffs, void* const* recvbuffs, size_t count, int root,
                            int nChannels, void* streamPtr) {
  if (comm->shared->broken) return fail("communicator was aborted; create a new one");
  if (count == 0) return 0;
  std::vector<Op> ops(1);
  if (prepareOp(comm, coll, algo, proto, dtype, redOp, sendbuffs, recvbuffs, count, root, nChannels,
                (cudaStream_t)streamPtr, &ops[0])) {
    if (groupDepth > 0 && groupError.empty()) groupError = lastError;
    return 1;
  }
  if (groupDepth > 0) {
    groupOps.push_back(std::move(ops[0]));
    return 0;
  }
  return launchAll(ops);
}

extern "C" int smcclGroupStart(void) {
  if (groupDepth++ == 0) {
    groupOps.clear();
    groupError.clear();
  }
  return 0;
}

extern "C" int smcclGroupEnd(void) {
  if (groupDepth == 0) return fail("smcclGroupEnd without smcclGroupStart");
  if (--groupDepth > 0) return 0;
  std::vector<Op> ops;
  ops.swap(groupOps);
  if (!groupError.empty()) {
    lastError = "group not launched: " + groupError;
    groupError.clear();
    return 1;
  }
  return launchAll(ops);
}

extern "C" int smcclWait(smcclComm_t comm, void* streamPtr, int timeoutMs) {
  cudaStream_t stream = (cudaStream_t)streamPtr;
  CUDA_TRY(cudaEventRecord(comm->event, stream));
  auto start = std::chrono::steady_clock::now();
  while (true) {
    cudaError_t e = cudaEventQuery(comm->event);
    if (e == cudaSuccess) return 0;
    if (e != cudaErrorNotReady) return fail("kernel failed: %s", cudaGetErrorString(e));
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    if (timeoutMs > 0 && ms > timeoutMs) break;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  // Timeout: ask the kernels to abort (primitives.h checkAbort polls this
  // flag). Every communicator that shares the flag becomes unusable.
  *(volatile uint32_t*)comm->shared->hAbort = 1;
  cudaError_t e = cudaEventSynchronize(comm->event);
  comm->shared->broken = true;
  return fail("timeout after %d ms; kernels aborted (%s)", timeoutMs, cudaGetErrorString(e));
}

extern "C" int smcclEnqueueRank(smcclComm_t comm, int rank, int coll, int algo, int proto, int dtype, int redOp,
                                void const* sendbuff, void* recvbuff, size_t count, int root, int nChannels,
                                void* streamPtr) {
  if (comm->shared->broken) return fail("communicator was aborted; create a new one");
  int const n = comm->cfg.nRanks;
  if (rank < 0 || rank >= n) return fail("rank %d out of range", rank);
  if (count == 0) return 0;
  cudaStream_t stream = (cudaStream_t)streamPtr;
  // prepareOp takes every rank's buffers; only this rank's are used.
  std::vector<void const*> send(n, nullptr);
  std::vector<void*> recv(n, nullptr);
  send[rank] = sendbuff;
  recv[rank] = recvbuff;
  Op op;
  if (prepareOp(comm, coll, algo, proto, dtype, redOp, send.data(), recv.data(), count, root, nChannels, stream,
                &op))
    return 1;
  if (op.copyBytes) {
    if (sendbuff != recvbuff)
      CUDA_TRY(cudaMemcpyAsync(recvbuff, sendbuff, op.copyBytes, cudaMemcpyDeviceToDevice, stream));
    return 0;
  }
  size_t offBatches = sizeof(ncclDevKernelArgs);
  size_t offWork = (offBatches + op.nCh * sizeof(ncclDevWorkBatch) + 15) / 16 * 16;
  size_t used = offWork + sizeof(ncclDevWorkColl);
  smcclComm::RankSlots& rs = comm->rankSlots[rank];
  std::vector<char>& blob = rs.scratch;
  blob.assign(used, 0);
  fillArgs(op, rank, offBatches, offWork, blob.data());
  if (used > kArgsStride) return fail("kernel arguments of %zu bytes exceed %zu", used, kArgsStride);

  return launchRank(comm, rank, op, blob, used, stream);
}

extern "C" int smcclLoadKernels(void) {
  int dev, optin;
  CUDA_TRY(cudaGetDevice(&dev));
  CUDA_TRY(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  std::lock_guard<std::mutex> kiLock(kernelInfoMutex);
  for (KernelEntry const& entry : kKernels) {
    void* k = entry.fn;
    KernelInfo* ki;
    if (kernelInfo(k, &ki)) return 1;
    int dyn = optin - (int)ki->attr.sharedSizeBytes;
    CUDA_TRY(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
    ki->dynSet = std::max(ki->dynSet, dyn);
  }
  return 0;
}

extern "C" int smcclTypeSize(int dtype) {
  switch (dtype) {
  case smcclInt8:
  case smcclUint8:
  case smcclFloat8e4m3:
  case smcclFloat8e5m2: return 1;
  case smcclFloat16:
  case smcclBfloat16: return 2;
  case smcclInt32:
  case smcclUint32:
  case smcclFloat32: return 4;
  case smcclInt64:
  case smcclUint64:
  case smcclFloat64: return 8;
  default: return 0;
  }
}

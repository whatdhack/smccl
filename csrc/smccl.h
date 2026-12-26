// smccl public C API.
//
// A communicator holds nRanks virtual ranks on one GPU. Each rank runs
// nChannels CTAs (one NCCL channel per CTA). Ranks are divided into nodes of
// localRanks consecutive ranks; nodes only affect the tree and PAT topology.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct smcclComm* smcclComm_t;

// Collectives (values follow ncclFunc_t).
enum { smcclBroadcast = 0, smcclReduce = 1, smcclAllGather = 2, smcclReduceScatter = 3, smcclAllReduce = 4 };
// Algorithms (values follow NCCL_ALGO_*).
// PAT: AllGather/ReduceScatter, Simple only, localRanks == 1.
enum { smcclAlgoTree = 0, smcclAlgoRing = 1, smcclAlgoPat = 6 };
// Protocols (values follow NCCL_PROTO_*).
enum { smcclProtoLL = 0, smcclProtoLL128 = 1, smcclProtoSimple = 2 };
// Data types (values follow ncclDataType_t). fp8 needs a build for sm_90 or later.
enum {
  smcclInt8 = 0, smcclUint8 = 1, smcclInt32 = 2, smcclUint32 = 3, smcclInt64 = 4, smcclUint64 = 5,
  smcclFloat16 = 6, smcclFloat32 = 7, smcclFloat64 = 8, smcclBfloat16 = 9, smcclFloat8e4m3 = 10,
  smcclFloat8e5m2 = 11, smcclNumTypes = 12
};
// Reduction operators (values follow ncclRedOp_t). AllGather and Broadcast
// ignore the operator, as in NCCL. Avg: PreMulSum by 1/nRanks for floating
// point, SumPostDiv for integers, as NCCL.
enum { smcclSum = 0, smcclProd = 1, smcclMax = 2, smcclMin = 3, smcclAvg = 4, smcclNumOps = 5 };

// Bytes per element of a data type, 0 if unknown.
int smcclTypeSize(int dtype);

typedef struct {
  int nRanks;
  int nChannels;       // CTAs per rank
  int localRanks;      // ranks per node (ncclComm::localRanks); must divide nRanks
  int buffSizes[3];    // per-connection buffer bytes for LL, LL128, Simple; 0 = NCCL default
  int oneCtaPerSm;     // pad dynamic shared memory so that each CTA occupies one SM
} smcclConfig;

// Returns 0 on success. On failure, smcclLastError() describes the error.
int smcclCommCreate(smcclComm_t* comm, smcclConfig const* config);
int smcclCommDestroy(smcclComm_t comm);

// Configuration of a communicator, including the localRanks a split derived.
int smcclCommGetConfig(smcclComm_t comm, smcclConfig* config);

// Enqueue one collective on `stream`. sendbuffs/recvbuffs are host arrays of
// nRanks device pointers. count follows NCCL: elements per rank for AllGather
// (send) and ReduceScatter (recv), total elements otherwise. dtype and redOp
// as above. nChannels <= 0 uses all channels of the communicator.
// ReduceScatter with PAT rejects smcclAvg: NCCL's PAT reduce-scatter
// (patReduce in prims_simple.h, 2.32) does not apply the pre/post op, so the
// result would be the sum.
int smcclEnqueue(smcclComm_t comm, int coll, int algo, int proto, int dtype, int redOp,
                 void const* const* sendbuffs, void* const* recvbuffs, size_t count, int root, int nChannels,
                 void* stream);

// Enqueue rank `rank`'s part of one collective on `stream`: one launch of
// that rank's channels only (as NCCL launches one kernel per rank), not
// cooperative. Each rank must make the matching call; ranks are matched by
// call order per communicator, through the connections' step counters, as in
// NCCL. Every rank's kernel spins on its peers, so they must all be resident
// at once: launch each rank on a stream of its own green context (its own
// set of SMs). Calls for different ranks may come from different threads at
// the same time; calls for one rank must not.
int smcclEnqueueRank(smcclComm_t comm, int rank, int coll, int algo, int proto, int dtype, int redOp,
                     void const* sendbuff, void* recvbuff, size_t count, int root, int nChannels, void* stream);

// Point-to-point (cf. ncclSend/ncclRecv inside a group call).
// One transfer moves `bytes` from sendbuff on rank src to recvbuff on rank
// dst; src == dst copies. smcclSendRecv runs every transfer of every rank in
// one cooperative launch of NCCL's own sendrecv.h kernel, scheduled as NCCL
// does: a rank's send to rank + d and its receive from rank - d share one
// work (round d), and each transfer is split over the p2p channels (the
// largest power of two <= nChannels, or <= the communicator's channels when
// nChannels <= 0), starting at the round's channel. At most one transfer per
// ordered pair (src, dst) per call. A pair's connections (one per channel,
// Simple buffers only) are made on its first use, as NCCL connects p2p peers
// lazily, with a synchronous copy to the device structs. Not available with
// smcclCommCreateExt (process per rank). Inside smcclGroupStart/End the call
// is queued like a collective.
typedef struct {
  int src, dst;
  void const* sendbuff;  // on rank src
  void* recvbuff;        // on rank dst
  size_t bytes;
} smcclP2pOp;
int smcclSendRecv(smcclComm_t comm, int nOps, smcclP2pOp const* ops, int nChannels, void* stream);

// Rank `rank`'s part of point-to-point transfers, one launch of that rank's
// p2p channels (cf. smcclEnqueueRank): ops are that rank's sends (src ==
// rank) and receives (dst == rank). Its peers make the matching calls; the
// kernels meet on the connectors' step counters, as NCCL's do. For a process
// per rank: communicators from smcclCommCreateExt/SplitExt make the p2p
// connections of every ordered pair when they are created, in the caller's
// connection memory, on min(nChannels, SMCCL_P2P_CHANNELS (default 8)) p2p
// channels (the largest power of two below); SMCCL_P2P_CHANNELS=0 makes
// none. Each pair's work goes to the same channels on both sides because
// both compute them from the round (dst - src) and the byte count.
int smcclSendRecvRank(smcclComm_t comm, int rank, int nOps, smcclP2pOp const* ops, int nChannels, void* stream);

// Make the p2p connections of every ordered pair of ranks now, on the same
// channels as above (SMCCL_P2P_CHANNELS), for a communicator whose ranks then
// call smcclSendRecvRank from threads of their own (green contexts): making a
// connection on first use blocks in CUDA, behind a peer's kernel that may be
// waiting for the calling rank. Nothing to do for smcclCommCreateExt/SplitExt.
int smcclP2pConnectAll(smcclComm_t comm);

// Load every smccl kernel into the current CUDA context and allow it the
// largest dynamic shared memory. Call once in the primary context and once
// with each green context current, before launching with smcclEnqueueRank:
// loading a module and setting a kernel attribute wait behind kernels already
// running (and hold a driver lock meanwhile), and those kernels may be
// spinning on a launch that the waiting call holds up.
int smcclLoadKernels(void);

// Create a communicator over a subset of `parent`'s ranks: child rank i is
// parent rank ranks[i] (cf. ncclCommSplit with splitShare). The child keeps
// the parent's channel count and buffer sizes, and its nodes follow the
// parent's: ranks that share a parent node must be consecutive in `ranks`, and
// every node must contribute the same number of ranks. Parent and child share
// the abort flag, and their collectives can be fused into one launch inside a
// group. Destroy each communicator separately, in any order.
int smcclCommSplit(smcclComm_t parent, int nRanks, int const* ranks, smcclComm_t* child);

// Connection memory from the caller, for ranks in separate processes: the
// communicator calls alloc(bytes, ctx) once, during creation, for the device
// memory of every connection (head, tail and buffers of each channel's links),
// instead of allocating it. alloc must return zeroed device memory that every
// process holding a rank of the communicator maps (e.g. allocated by one
// process and opened by the others with CUDA IPC), or NULL on failure. Each
// process builds its own device structs, pointing into its own mapping, and
// launches only its own rank with smcclEnqueueRank. Connections carry all data
// between ranks (no direct access to a peer's buffers), so nothing else is
// shared. smcclCommDestroy does not free this memory.
typedef void* (*smcclLinksAlloc)(size_t bytes, void* ctx);
int smcclCommCreateExt(smcclComm_t* comm, smcclConfig const* config, smcclLinksAlloc alloc, void* ctx);
int smcclCommSplitExt(smcclComm_t parent, int nRanks, int const* ranks, smcclLinksAlloc alloc, void* ctx,
                      smcclComm_t* child);

// Group calls (cf. ncclGroupStart/ncclGroupEnd). Collectives enqueued between
// them are launched at the outermost smcclGroupEnd. Collectives on different
// communicators that share a parent, stream, kernel and launch shape run in
// one cooperative launch: blockIdx.y spans the ranks of all of them. Two
// collectives on the same communicator run in separate launches, in order.
int smcclGroupStart(void);
int smcclGroupEnd(void);

// Wait for work on `stream`. After timeoutMs, set the abort flag, wait for the
// kernel to exit, mark the communicator and every communicator that shares its
// abort flag unusable, and return an error.
int smcclWait(smcclComm_t comm, void* stream, int timeoutMs);

// Grid/block shape of the last launch that included this communicator:
// {gridX, gridY, blockX, dynSmemBytes}. gridY counts the ranks of every
// communicator in that launch.
void smcclLastLaunch(smcclComm_t comm, int out[4]);

// Green contexts for one process driving every rank (cf. SMCCL_GREEN_CTX in the
// NCCL API layer): the device's SMs split into nRanks equal sets, one green
// context, stream and event per set. smcclEnqueueGreen enqueues one collective
// on `comm`, rank i's part launched (smcclEnqueueRank) in the green context of
// root rank rootRanks[i], ordered after `stream` and with `stream` waiting for
// every rank. Not fused with other communicators; one launch per rank.
typedef struct smcclGreen* smcclGreen_t;
int smcclGreenCreate(int nRanks, int nChannels, smcclGreen_t* out);
int smcclGreenDestroy(smcclGreen_t g);
int smcclGreenSms(smcclGreen_t g, int rank);  // SMs in rank's set
int smcclEnqueueGreen(smcclGreen_t g, smcclComm_t comm, int const* rootRanks, int coll, int algo, int proto,
                      int dtype, int redOp, void const* const* sendbuffs, void* const* recvbuffs, size_t count,
                      int root, int nChannels, void* stream);

// smcclSendRecv in green contexts: each rank that sends or receives launches
// its own part (smcclSendRecvRank) in the green context of root rank
// rootRanks[i], ordered after `stream`, and `stream` waits for all of them.
int smcclSendRecvGreen(smcclGreen_t g, smcclComm_t comm, int const* rootRanks, int nOps, smcclP2pOp const* ops,
                       int nChannels, void* stream);

char const* smcclLastError(void);

#ifdef __cplusplus
}
#endif

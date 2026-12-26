# NCCL architecture notes

Notes on NCCL 2.32.3 (commit `12df1a11`), the version vendored under
`third_party/nccl`. Paths are relative to NCCL's `src/`. Files marked *(not
vendored)* exist in upstream NCCL but are not copied into `third_party/nccl`.
Terms are NCCL's own (identifiers, macros, or words used in NCCL source
comments); section 0 lists them with their source. CTA, SM and warp are CUDA
terms.

Contents:

0. Terminology
1. Layers
2. Communicator
3. Channel
4. Connector and transport
5. Protocols
6. Algorithms
7. Kernel execution path
8. Host enqueue path
9. Symmetric kernels
10. SM usage
11. Mapping to smccl

---

## 0. Terminology

| NCCL term | Source | Meaning |
|---|---|---|
| rank | `ncclComm::rank` | one participant in a communicator; one GPU in NCCL |
| communicator | `ncclComm`, `ncclKernelComm` | the set of ranks of one collective group and their state |
| node | `ncclComm::node`, `nNodes` | the ranks on one host; `localRanks` per node |
| localRank | `ncclComm::localRank` (`include/comm.h` *(not vendored)*) | index of a rank within its node, 0 to `localRanks` − 1 |
| color, key | `ncclCommSplit` (`nccl.h.in`) | per-rank arguments of a split: ranks with the same color form one new communicator, ordered by key |
| `NCCL_SPLIT_NOCOLOR` | `nccl.h.in` | color (−1) for a rank that joins no new communicator |
| group call | `ncclGroupStart`, `ncclGroupEnd` | calls issued between the two are launched together at `ncclGroupEnd`; batching, not a set of ranks |
| channel | `ncclChannel`, `ncclDevChannel` | one parallel instance of an algorithm; executed by one CTA per rank |
| peer | `ncclChannelPeer`, `ncclDevChannelPeer` | another rank as seen from this rank on one channel |
| connector | `ncclConnector`, `ncclConnInfo` | one direction of a link to a peer on one channel (`send[]` or `recv[]`) |
| transport | `transport/`, `ncclTransportComm` | how a connector moves data: p2p, shm, net, NVLS, CollNet |
| proxy | `proxy.cc` | CPU thread that progresses network transfers |
| step | `NCCL_STEPS`, `conn->step` | the connector buffer is a FIFO of `NCCL_STEPS = 8` steps ("one step of the fifo queue", `device/primitives.h`); `step` also counts steps sent or received on the connector |
| stepSize | `ncclConnInfo::stepSize` | bytes of one Simple step: `buffSizes[SIMPLE] / NCCL_STEPS` |
| head, tail | `ncclConnInfo::head`, `tail` | step counters: `tail` = steps posted by the sender, `head` = steps released by the receiver |
| credits | `prims_simple.h` ("Return credits") | free steps the receiver returns to the sender by advancing `head` |
| slice | `StepPerSlice`, `*_SLICESTEPS` | unit of one wait/post: `StepPerSlice` steps |
| chunk | `SlicePerChunk`, `*_CHUNKSTEPS`, `chunkSize` | unit an algorithm sends per ring/tree step: `SlicePerChunk` slices |
| grain | `ncclProtoGrainSize` | alignment unit of chunk sizes for a protocol |
| part | `partOffset`, `partCount` | the range of a buffer assigned to one channel |
| cbd | `ncclDevWorkColl::cbd` | "continuous-byte-distribution" partition of a buffer over channels |
| protocol | `NCCL_PROTO_*` | how readiness of data in a connector buffer is indicated: Simple, LL, LL128 |
| algorithm | `NCCL_ALGO_*` | which ranks exchange which chunks: Tree, Ring, CollNet, NVLS, PAT |
| line | `ncclLLFifoLine`, `NCCL_LL128_LINESIZE` | LL: 16-byte unit; LL128: 128-byte unit |
| flag | `flag1`, `flag2`, `NCCL_LL_FLAG` | step-derived value stored with data in LL/LL128 lines |
| task | `ncclTaskColl` | one collective call queued on the host |
| plan | `ncclKernelPlan` | tasks scheduled into one kernel launch |
| work | `ncclDevWorkColl`, `ncclDevWorkP2p` | device description of one collective or p2p operation |
| work batch | `ncclDevWorkBatch` | set of works one channel executes in one batch |
| primitives | `Primitives<...>` | device class that implements send/recv/reduce over connectors |
| roles | `RoleWaitRecv`, `RolePostRecv`, `RoleWaitSend`, `RolePostSend` | threads in a Primitives group that wait on or post `tail`/`head` |
| workers | `nworkers` | threads in a Primitives group that copy and reduce data |
| direct | `Direct`, `DirectWrite`, `DirectRead` | mode where peers read or write user buffers instead of connector buffers |

## 1. Layers

```
application (PyTorch ProcessGroupNCCL, Megatron, vLLM, ...)
   │  ncclAllReduce(sendbuff, recvbuff, count, dtype, op, comm, stream)
   ▼
host: enqueue/          task → (algorithm, protocol, nChannels, nThreads) via tuning/
                        partition work over channels, chunk sizes
                        build kernel args, launch on the user's stream
host: init.cc, graph/   topology detection, ring/tree search, channel count
host: transport/        connector setup: p2p (NVLink/PCIe), shm, net (IB/socket), NVLS, CollNet
host: proxy.cc          CPU thread that drives network transfers (net transport only)
   ▼
device: src/device/     one kernel launch per rank (GPU); one CTA per channel
                        algorithm (runRing, runTree...) → Primitives → protocol → connector
```

- **Process model:** one rank per GPU, usually one process per GPU.
- **Kernel launches:** every collective call launches a kernel on every rank. The kernels on different GPUs coordinate only through connector memory (peer GPU memory, host memory, or the network). They do not synchronize through the CUDA runtime.

### Typical application code

One process per GPU, e.g. 16 processes on 2 nodes of 8. The launcher supplies every input as an environment variable; no MPI is needed. NCCL needs three things from outside: `rank`, `nRanks`, and the same `ncclUniqueId` in every process. With `NCCL_COMM_ID` set, every process creates that same id locally, so nothing has to be exchanged.

| Variable | Read by | Meaning | NCCL term |
|---|---|---|---|
| `RANK` | application | this process's rank, 0 … nRanks − 1 | `rank` |
| `WORLD_SIZE` | application | number of processes | `nRanks` |
| `LOCAL_RANK` | application | index of this process on its host; selects the GPU | usually equals `localRank` |
| `LOCAL_WORLD_SIZE` | application | processes per host | `localRanks` |
| `NCCL_COMM_ID` | NCCL | `<host>:<port>` of the bootstrap root: rank 0's host and a free port, the same in every process | bootstrap root |

`RANK`, `WORLD_SIZE`, `LOCAL_RANK` and `LOCAL_WORLD_SIZE` are torchrun's names; `NCCL_COMM_ID` is NCCL's own variable (like torchrun's `MASTER_ADDR` and `MASTER_PORT`).

- **How the id is formed:** with `NCCL_COMM_ID` set, `ncclGetUniqueId` encodes that address into the id instead of starting a bootstrap root, so every process gets identical bytes. Rank 0 starts the root inside `ncclCommInitRank`, and the other ranks connect to it.
- **Checked** with NCCL 2.29.7 (the `nvidia-nccl-cu13` package of the `inference` env) on GB10: two processes with the same `NCCL_COMM_ID` produced byte-identical ids, and both completed the bootstrap exchange; init then stopped with "Duplicate GPU detected", because both ranks were on the one GPU of this machine.
- **Without `NCCL_COMM_ID`,** `ncclGetUniqueId` starts the bootstrap root in the calling process and picks the address itself; that process must then send the id to every other rank (e.g. `MPI_Bcast`, a key-value store) and stay alive until all ranks have finished init.

Launching on 2 nodes of 8, with rank 0 on host `node0`:

```sh
# on each node n (0 or 1), for each local GPU l (0..7):
RANK=$((8*n + l)) WORLD_SIZE=16 LOCAL_RANK=$l LOCAL_WORLD_SIZE=8 NCCL_COMM_ID=node0:29500 ./app
```

The application:

```c
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <nccl.h>

#define NCCLCHECK(cmd) do { ncclResult_t r = (cmd); if (r != ncclSuccess) { \
    fprintf(stderr, "%s: %s\n", #cmd, ncclGetErrorString(r)); exit(1); } } while (0)

static int envInt(const char* name) {
  const char* v = getenv(name);
  if (!v) { fprintf(stderr, "%s is not set\n", name); exit(1); }
  return atoi(v);
}

int main(void) {
  // Inputs from the launcher. NCCL_COMM_ID is read by NCCL itself.
  int rank = envInt("RANK"), nRanks = envInt("WORLD_SIZE");
  int localRank = envInt("LOCAL_RANK"), localRanks = envInt("LOCAL_WORLD_SIZE");
  int node = rank / localRanks;  // assumes each node's ranks are consecutive, as launchers place them
  cudaSetDevice(localRank);

  // 1. Bootstrap: with NCCL_COMM_ID set, every rank builds the same id locally.
  ncclUniqueId id;
  NCCLCHECK(ncclGetUniqueId(&id));

  // 2. Communicator over all ranks: rank 0 starts the bootstrap root, the others
  //    connect to it; then NCCL detects nodes, topology, channels, connectors.
  ncclComm_t comm;
  NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, rank));

  // 3. Split (collective over comm): by node and by localRank.
  ncclComm_t nodeComm, localRankComm;
  NCCLCHECK(ncclCommSplit(comm, /*color=*/node, /*key=*/rank, &nodeComm, NULL));
  NCCLCHECK(ncclCommSplit(comm, /*color=*/localRank, /*key=*/rank, &localRankComm, NULL));
  int nNodes;
  NCCLCHECK(ncclCommCount(localRankComm, &nNodes));  // one rank per node in localRankComm

  // 4. Collectives: enqueued on a stream, asynchronous to the host.
  size_t count = 1 << 20;
  float *x, *y, *g;
  cudaMalloc(&x, count * sizeof(float));
  cudaMalloc(&y, count * sizeof(float));
  cudaMalloc(&g, nNodes * count * sizeof(float));   // all-gather output: count per rank of localRankComm
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  NCCLCHECK(ncclAllReduce(x, y, count, ncclFloat, ncclSum, nodeComm, stream));

  // Group call: both operations are launched at ncclGroupEnd.
  NCCLCHECK(ncclGroupStart());
  NCCLCHECK(ncclAllReduce(y, y, count, ncclFloat, ncclSum, localRankComm, stream));
  NCCLCHECK(ncclAllGather(x, g, count, ncclFloat, localRankComm, stream));
  NCCLCHECK(ncclGroupEnd());

  cudaStreamSynchronize(stream);  // results in y and g are ready

  // 5. Teardown: finalize flushes outstanding work, destroy frees resources.
  ncclComm_t comms[3] = {localRankComm, nodeComm, comm};
  for (int i = 0; i < 3; i++) {
    NCCLCHECK(ncclCommFinalize(comms[i]));
    NCCLCHECK(ncclCommDestroy(comms[i]));
  }
  cudaFree(x); cudaFree(y); cudaFree(g);
  cudaStreamDestroy(stream);
  printf("rank %d of %d: done\n", rank, nRanks);
  return 0;
}
```

Run here end to end with one rank (`RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1 NCCL_COMM_ID=127.0.0.1:29500`) against NCCL 2.29.7; this machine has one GPU, so more ranks stop at the duplicate-GPU check. On smccl the same source runs with 16 ranks as 2 nodes of 8 ("smccl equivalent" below).

| Step | NCCL calls | Layers involved (diagram above) |
|---|---|---|
| bootstrap | `ncclGetUniqueId` | host: bootstrap; the id holds the address of the bootstrap root (`NCCL_COMM_ID`), which every rank connects to during init |
| init | `ncclCommInitRank` | host: init.cc (peer info, nodes, localRank), graph/ (rings, trees, nChannels), transport/ (connectors), proxy thread |
| split | `ncclCommSplit` | the same init steps for each new communicator, over its own ranks (section 2, "Split: color and key") |
| collective | `ncclAllReduce`, `ncclAllGather` | host: enqueue/ and tuning/ pick algorithm, protocol, nChannels; one kernel launch on `stream` per call |
| group call | `ncclGroupStart`, `ncclGroupEnd` | host: tasks of the group are planned together and launched at `ncclGroupEnd` |
| completion | `cudaStreamSynchronize` | CUDA only; NCCL calls return before the kernels finish |
| teardown | `ncclCommFinalize`, `ncclCommDestroy` | host: flush work, stop the proxy, free connectors and buffers |

- **Who knows what:** the launcher supplies `rank`, `nRanks`, the GPU choice and the bootstrap root address; the application passes the first three on (`ncclCommInitRank`, `cudaSetDevice`) and NCCL reads `NCCL_COMM_ID` itself. NCCL derives its own `node`, `localRank` and everything below them (section 2, "Where rank, node and localRank come from"); the `node` and `localRank` the application computes here are only colors for the splits.
- **Other ways to carry the id:** MPI (`MPI_Bcast` from rank 0), a key-value store (PyTorch), a shared file. One process driving all its GPUs needs no id: `ncclCommInitAll`.
- **PyTorch equivalent:** `torchrun` sets `RANK`, `WORLD_SIZE` and `LOCAL_RANK`; `torch.distributed.init_process_group("nccl")` sets up steps 1–2 (the unique id travels through the TCP store instead of MPI; the NCCL communicator is created at the first collective unless `device_id` is passed), `new_group` (or `split_group` in recent versions) does step 3, and `dist.all_reduce(t)` does step 4 on the current stream.
- **smccl equivalent:** this code runs on smccl unchanged, built as `examples/nccl_app.cu`: `csrc/nccl_api.cu` implements the NCCL calls on smccl and `csrc/launcher.cu` runs one thread per rank with the launcher's environment (`./build/nccl_app --ranks 16 --local-ranks 8`; `README.md`, "NCCL application code"). With the Python API, steps 1–2 become `smccl.Comm(nRanks, n_channels, local_ranks)`, step 3 `comm.split(color, key)`, and step 4 one call over a `[nRanks, ...]` tensor.

## 2. Communicator

| Object | File | Contents |
|---|---|---|
| `ncclComm` | `include/comm.h` | host state: rank, nRanks, nNodes, localRanks, topology graphs, channels, tuning tables, buffer sizes, proxy state |
| `ncclKernelComm` | `include/device.h` | device copy: rank, nRanks, node, nNodes, `buffSizes[3]`, `abortFlag`, `channels*`, rank maps, profiler counters |
| `ncclKernelCommAndChannels` | `include/device.h` | `ncclKernelComm` + `ncclDevChannel channels[MAXCHANNELS]`, one allocation per rank |

- **Creation:** `ncclCommInitRank` creates a communicator from a `ncclUniqueId`; `ncclCommSplit` creates communicators from an existing one (below). One GPU usually belongs to several communicators; frameworks use them for tensor, data, pipeline and expert parallelism (TP, DP, PP, EP), which NCCL does not know about. Each communicator has its own channels, connectors and buffers.
- **Ordering rule:** all ranks must issue a communicator's operations in the same order. Inconsistent ordering across two communicators can deadlock.
- **Abort:** `ncclCommAbort` sets `abortFlag`. Device spin loops poll it every `NCCL_SPINS_BEFORE_CHECK_ABORT` iterations (`checkAbort`, `device/primitives.h`) and exit.

### Split: color and key

```c
ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config);
```

- **Collective call:** every rank of `comm` calls it, each with its own `color` and `key`. Ranks that pass the same color end up in the same new communicator; within it, `key` orders the ranks ("key will be used to order ranks", `nccl.h.in`). A rank's rank in the new communicator is its position in that order. How ties in key are broken is not stated in the vendored header.
- **Leaving a rank out:** `color = NCCL_SPLIT_NOCOLOR` (−1); that rank gets a NULL communicator.
- **Config:** `config = NULL` inherits the parent's configuration. `ncclConfig_t.splitShare` lets the child share the parent's resources (e.g. proxy, buffers); the child's channels are still its own (section 10).
- **Age:** added in NCCL 2.18 (2023), together with `splitShare` (from memory; the vendored sources do not record it). NCCL 2.32.3 also has `ncclCommShrink` (drop ranks) and `ncclCommGrow` (add ranks).
- **Types:** `rank`, `nRanks`, `node`, `nNodes`, `localRank` and `localRanks` are `int` fields of `ncclComm` (`node`, `nNodes` also in `ncclKernelComm`, `include/device.h`); `color` and `key` are `int` arguments.
- **Where colors come from:** the public API exposes only `ncclCommCount` (nRanks), `ncclCommUserRank` (rank) and `ncclCommCuDevice`; `node` and `localRank` are internal. Applications derive them themselves, typically from the launcher (e.g. `LOCAL_RANK` from torchrun, or `rank / gpusPerNode`), and pass them as colors.

Example, 16 ranks on 2 nodes of 8 GPUs (rank r: node = r / 8, localRank = r % 8):

| Split | color | key | New communicators | localRanks | Typical framework use |
|---|---|---|---|---|---|
| by node | `node` | `rank` | {0–7}, {8–15} | 8: all inside one node, NVLink | TP |
| by localRank | `localRank` | `rank` | {0,8}, {1,9}, …, {7,15} | 1: one rank per node, network | DP |

Each rank is in exactly one communicator of each split. In the second split each new communicator has one rank per node, which is the case NCCL's PAT algorithm handles (section 6).

- **"Group" is ambiguous:** in NCCL it means a group call (`ncclGroupStart/End`). PyTorch's "process group" and `torch.distributed.new_group` mean a communicator. These notes use communicator for a set of ranks and group call for the batching.

### Where rank, node and localRank come from

NCCL has no "global rank": `rank` is always a rank in one communicator. "Global rank" is a framework term (e.g. PyTorch's rank in the default process group); in NCCL terms it is the `rank` in the communicator that spans every process, which is usually the parent of all splits.

The initialization code is in `init.cc`, `bootstrap.cc` and `misc/utils.cc` *(not vendored)*. This subsection describes that code from knowledge of NCCL, not from the sources in `third_party/nccl`; only the device-side fields cited below are checked against the vendored headers.

| Value | Set by | How |
|---|---|---|
| `rank`, `nRanks` | the application | arguments of `ncclCommInitRank(comm, nranks, commId, rank)`; the launcher supplies them (MPI rank and size, or torchrun's `RANK` and `WORLD_SIZE`). `ncclCommInitAll` gives ranks 0 … n−1 to the devices of one process |
| `rank` after a split | NCCL | the rank's position when the ranks of one color are sorted by `key` (section 2, "Split: color and key") |
| `node`, `nNodes` | NCCL, during init | each rank publishes a `ncclPeerInfo` with a host hash; `bootstrapAllGather` gives every rank everyone's info; ranks with the same host hash are one node. Nodes are numbered in the order of their lowest rank |
| `localRank`, `localRanks` | NCCL, during init | the ranks of a node, listed in rank order: `localRank` is a rank's position in that list, `localRanks` the list's length |

- **Host hash:** a hash of the host name and the boot ID (`/proc/sys/kernel/random/boot_id`). The boot ID separates machines that share a host name. Containers on one machine with different host names therefore count as different nodes; setting `NCCL_HOSTID` to the same value in each makes them one node. The peer info also carries the PCI bus ID, which NCCL uses to reject two ranks on one GPU in one communicator ("Duplicate GPU detected", section 10).
- **Multi-node NVLink (MNNVL):** on systems such as GB200 NVL72, NCCL groups ranks by NVLink domain (clique) as well as by host; the vendored `ncclKernelComm::p2pCrossClique` (`include/device.h`) is the device-side trace of this. The exact rule for `node` in this mode is not checked here.
- **After a split:** the child's node and localRank values are recomputed from the peer info of its own ranks, so they count only the child's members. In the split by localRank of 2 nodes of 8, each child has `nNodes = 2`, `localRanks = 1`, `localRank = 0`.
- **Device copies:** `ncclKernelComm` holds `rank`, `nRanks`, `node`, `nNodes` and the table `rankToLocalRank` (`include/device.h`); the device code reads `rankToLocalRank` in `prims_simple.h`.
- **Not from the launcher:** NCCL does not read `LOCAL_RANK` or similar variables. The launcher's local rank is what the application uses to pick its GPU (`cudaSetDevice`), and is usually, but not necessarily, equal to NCCL's `localRank`: NCCL derives `localRank` from rank order on the node, not from the device index.

smccl sets these values without a host hash: node `r / localRanks` and localRank `r % localRanks` for rank r (section 11). Its device table `rankToLocalRank` is the identity, not `r % localRanks`; the device code reads that table only for registered user buffers (`recvbuffRmtAddrs` in `prims_simple.h`), which smccl does not support.

## 3. Channel

A channel (`ncclChannel` on the host, `ncclDevChannel` on the device) is one parallel instance of the algorithm over all ranks of the communicator. It is executed by **one CTA per rank**.

| Item | Value / location |
|---|---|
| Maximum | `MAXCHANNELS = 64` (`include/device.h`) |
| Device struct | `ncclDevChannel`: `peers[]` (connectors per peer rank), `ring`, `tree`, `collnetChain`, `collnetDirect`, `nvls`, `workCounter` |
| Ring state | `ncclRing`: `prev`, `next`, `userRanks[]` (ring order starting at this rank), `rankToIndex[]`, `index` (ring distance from rank 0) |
| Tree state | `ncclTree`: `up`, `down[3]` (`NCCL_MAX_TREE_ARITY = 3`), `depth` |

- **Data split:** a collective's buffer is divided into parts, one per channel. Each channel runs the full algorithm on its part, and no data moves between channels.
- **Different paths per channel:** channels may use different ring orders, so they travel over different links and NICs.

### How many channels

1. **Topology search** (`graph/search.cc`): find as many rings/trees as the links sustain at a target bandwidth per channel. The sm90 targets are `sm90SpeedArrayIntra = {60, 50, 40, 30, 24, 20, 15, 12, 11, 6, 3}` GB/s.
2. **Duplication:** `nChannels = min(MAXCHANNELS, 2 * nChannels)` (`graph/connect.cc`). The second half of the tree channels uses the second tree of the double binary tree.
3. **User caps:** `NCCL_MIN/MAX_NCHANNELS`, `NCCL_MIN/MAX_CTAS`.
4. **Per call** (`tuning/tuning_general.cc`): channels are dropped while `nBytes < nc * nThreads * threshold`. The thresholds are LL 8, LL128 8, Simple 64 bytes per thread; for ring LL the threshold is multiplied by nRanks.
5. **Per call, partition** (`enqueue.cc`, `scheduleCollTasksToPlan`): at least 32 KB of traffic per channel (`MinTrafficPerChannel`). The split is "continuous byte distribution": `countLo` on the first channel, `countMid` on each middle channel, `countHi` on the last. The kernel recovers its part with `ncclCollCbdPart` (`include/device.h`).

Typical counts reported for real systems (from NCCL logs, not measured here): PCIe-only 2–4, DGX A100 about 24–32, DGX H100/B200 about 16–32 (NVLS fewer).

### Threads per CTA

From `tuning/tuning_general.cc` and the adjustments in `tuning/tuning.cc`:

| Algorithm / protocol | Threads |
|---|---|
| Ring / Simple | 512 + 32 (one warp for synchronization) = 544 |
| Ring / LL | 512 |
| any / LL128 | 640 |
| Tree, PAT (any protocol) | 640 (`NCCL_MAX_NTHREADS`) |

## 4. Connector and transport

A connector is a **one-way link from one rank to one peer within one channel**. Each `ncclDevChannelPeer` holds `send[NCCL_MAX_CONNS]` and `recv[NCCL_MAX_CONNS]` (`NCCL_MAX_CONNS = 2`, `include/device.h`).

```
struct ncclConnInfo {               // include/device.h
  char*     buffs[NCCL_NUM_PROTOCOLS];  // receive FIFOs (LL, LL128, Simple), in the receiver's memory
  uint64_t* tail;                       // written by sender, polled by receiver ("data ready up to step")
  uint64_t* head;                       // written by receiver, polled by sender (steps released)
  int       stepSize;                   // bytes of one Simple step = buffSizes[SIMPLE] / NCCL_STEPS
  void**    ptrExchange;                // direct mode: exchange user-buffer pointers
  struct ncclConnFifo* connFifo;        // proxy (network) handshake
  uint64_t  step;                       // persisted step counter between operations
  ...
};
```

### head/tail flow control (Simple)

- `NCCL_STEPS = 8`: each connector buffer is a FIFO of 8 steps. Step `s` occupies offset `(s % NCCL_STEPS) * stepSize`.
- **Sender** (`waitPeer`, `device/prims_simple.h`): wait until `head + NCCL_STEPS >= step + StepPerSlice`, i.e. the receiver has returned credits for at least one step.
- **Sender** (`postPeer`): write the data, `fence.acq_rel.sys`, then `st.relaxed.sys tail = step`.
- **Receiver:** wait until `tail >= step + StepPerSlice`, consume the step, then post `head = step`.
- **Persistence:** `conn->step` is saved at the end of each operation (`~Primitives`), so steps continue across kernel launches.

### Memory layout, p2p transport

`transport/p2p.cc` *(not vendored)*:

```
receiver-owned ncclRecvMem: [tail | connFifo ...][LL buffer][LL128 buffer][Simple buffer]
sender-owned   ncclSendMem: [head | ptrExchange | redOpArgExchange ...]
send connector of rank S → R: buffs = R's buffers, tail = &R.recvMem.tail, head = &S.sendMem.head
recv connector of rank R ← S: same buffers, same tail, same head
```

Both sides of a link point to the same three objects. Between GPUs these are reached through CUDA IPC or same-process peer pointers over NVLink/PCIe.

### Transports

| Transport | Data path | Proxy thread |
|---|---|---|
| p2p | GPU writes the peer GPU's memory directly (NVLink/PCIe) | no |
| shm | through host shared memory | for some modes |
| net (IB, RoCE, sockets, plugins) | GPU writes a local FIFO, the CPU proxy posts RDMA / socket sends | yes |
| NVLS | NVSwitch multicast objects (`multimem` instructions) | no |
| CollNet | in-network reduction (SHARP) through the net plugin | yes |

Default buffer sizes (`init.cc`, overridable with `NCCL_BUFFSIZE`, `NCCL_LL_BUFFSIZE`, `NCCL_LL128_BUFFSIZE`):

| Protocol | Formula | Bytes |
|---|---|---|
| LL | `LL_LINES_PER_THREAD(8) * LL_MAX_NTHREADS(512) * NCCL_STEPS * 16` | 524,288 |
| LL128 | `LL128_ELEMS_PER_THREAD(120) * LL128_MAX_NTHREADS(640) * NCCL_STEPS * 8` | 4,915,200 |
| Simple | `1 << 22` | 4,194,304 |

## 5. Protocols

A protocol defines how the receiver learns that data in the connector buffer is ready. Three exist (`NCCL_PROTO_LL = 0`, `LL128 = 1`, `SIMPLE = 2`).

| | Simple | LL | LL128 |
|---|---|---|---|
| Device code | `device/prims_simple.h` | `device/prims_ll.h` | `device/prims_ll128.h` |
| Readiness indication | `tail` counter, stored after a system fence | flag inside each 8-byte word | flag in the last 8 bytes of each 128-byte line |
| Line format in the connector buffer | data only, no line structure | `ncclLLFifoLine` = 16 B: `{data1, flag1, data2, flag2}` (4 B each) | 128 B line: 120 B data + 8 B flag (`NCCL_LL128_FLAGTHREAD = 15`) |
| Data bytes per buffer byte ("Data bytes (no flags etc)", `device/primitives.h`) | 100% | 50% | 120/128 = 93.75% |
| Fence per step | yes (`fence_acq_rel_sys`) | no | no |
| Grain (`ncclProtoGrainSize`) | 512 B | 16 B | 1920 B (32 threads × 8 elems / 16 × 15 × 8 B) |
| Chunk size (`calcCollChunking`) | `stepSize * chunkSteps` | `stepSize / 2` | `stepSize * 15/16` |
| Requirement | none | 8-byte stores observed atomically | 128-byte warp stores observed as a unit; enabled only on NVLink-class paths (`isLL128Enabled`, `tuning/cost_model.cc` *(not vendored)*) |
| Typical use | large messages (bandwidth) | small messages (latency) | medium messages on NVLink |

- **LL flag value:** `NCCL_LL_FLAG(step + 1)`. The receiver spins on a 16-byte volatile load until both flags match (`readLL`). LL buffers are periodically refilled with the current flag (`llLastCleaning`, `NCCL_LL_CLEAN_MASK`) so an old flag is never mistaken for a new one.
- **Simple pipelining:** `ProtoSimple<SlicePerChunk, StepPerSlice>`. For the ring collectives, `ALLREDUCE_CHUNKSTEPS = NCCL_STEPS/2 = 4` and `ALLREDUCE_SLICESTEPS = NCCL_STEPS/4 = 2` (`include/collectives.h`). One chunk is 4 steps, sent as 2 slices of 2 steps each. Broadcast and reduce use 1/1.

### How LL and LL128 differ

Both protocols put the readiness flag next to the data, so the receiver needs no fence and no separate `tail` counter. They differ in how much data one flag covers, and so in what the hardware must guarantee.

| | LL | LL128 |
|---|---|---|
| Unit covered by one flag | 4 B of data (one 8-byte half of a 16-byte line) | 120 B of data (one 128-byte line) |
| Store | each thread: one 16-byte volatile store, `{data1, flag1, data2, flag2}` (`storeLL`, `prims_ll.h`) | each thread: 16-byte stores (`store128`); a group of 8 threads writes one 128-byte line, and thread 7 of the group (`flagThread`, `tid % 8 == 7`) puts the flag in its last 8 bytes (`prims_ll128.h`) |
| Wait | each thread spins on its own line until both flags match (`readLL`) | each thread loads its part; the flag threads compare the flag; the warp reloads until no thread needs to (`__any_sync(WARP_MASK, needReload)`) |
| Granularity of the wait | per thread | per warp |
| Hardware guarantee relied on | an 8-byte store is seen whole: if the flag is new, the 4 B of data next to it is new | a 128-byte line written by 8 threads of one warp is seen whole: if the flag is new, the other 120 B are new. True for NVLink and local memory, not guaranteed for PCIe or the network, so NCCL enables LL128 only where it holds (`isLL128Enabled`) |
| Flag | 32-bit `NCCL_LL_FLAG(step + 1)` | 64-bit `step + 1` |
| Buffer cleaning | yes: buffers are refilled with the current flag every `NCCL_LL_CLEAN_MASK` steps so a stale flag is never accepted (`llLastCleaning`) | no: a 64-bit step counter does not repeat |
| Shared memory | not used | each warp stages `NCCL_LL128_SHMEM_ELEMS_PER_THREAD × 32 × 8 B = 2 KB` of user data in shared memory, to turn unaligned user data into whole 16-byte loads and stores |
| Data bytes per buffer byte | 50% | 93.75% |
| Threads per CTA | 512 | 640 |

- **What follows:** LL halves the link bandwidth to get the shortest wait: one store and one load per thread, no fence and no warp-level agreement. LL128 keeps almost all the bandwidth and still avoids a fence, at the cost of a warp-wide wait, and only on links that keep a 128-byte line together. Simple uses the full bandwidth but adds a fence and a `tail`/`head` round trip per step, which only pays off for large messages.
- **Polling traffic:** with LL and LL128 the receiver polls the connector buffer itself. With NCCL that buffer is in the receiver's own memory, and the sender writes into it over NVLink. In smccl every rank's buffers and polling share one GPU's L2 and HBM, so the polling competes with the data traffic.

### Flag contents

In all three protocols the flag holds no data. It is a step number: the count of steps sent so far on the connector, kept in `conn->step` and continued across collectives.

| | LL | LL128 | Simple |
|---|---|---|---|
| Where | inside every 16-byte line (`flag1`, `flag2`) | last 8 bytes of every 128-byte line | a separate `tail` word, not in the data buffer |
| Value | `NCCL_LL_FLAG(step + 1)` = `(uint32_t)(step + 1)` (`prims_ll.h`, `recvFlag`/`sendFlag`) | `step + 1` (`prims_ll128.h`) | `step`, raised by `StepPerSlice` per slice (`prims_simple.h`, `postPeer`) |
| Width | 32 bits | 64 bits | 64 bits |
| Covers | the 4 B of data in the same 8-byte half | the other 120 B of the line | every byte of the steps up to `tail` |
| Receiver's test | `flag1` and `flag2` both equal `step + 1` | every flag thread of the warp sees `step + 1` | `tail >= step + StepPerSlice` |

- **Why `step + 1`:** a slot is reused every `NCCL_STEPS` steps and still holds its previous flag. `step + 1` is new for every use, and a zeroed buffer never looks ready. The 32-bit LL flag eventually wraps, hence the LL buffer cleaning; the 64-bit LL128 flag does not.
- **Credits back:** in all three the receiver writes the steps it has consumed into `head`; the sender stays at most `NCCL_STEPS` steps ahead of it.

### Buffer layouts

**LL:** one line is `ncclLLFifoLine` (`include/device.h`), 16 B carrying 8 B of user data:

```
byte:   0        4        8        12       16
        +--------+--------+--------+--------+
        | data1  | flag1  | data2  | flag2  |
        +--------+--------+--------+--------+
          low 32   step+1   high 32  step+1
          bits              bits
```

- One thread writes the line with one 16-byte volatile store (`st.volatile.global.v4.u32`, `storeLL`). Each 8-byte half `{data, flag}` is guaranteed to arrive whole, the 16 bytes together are not, so each half carries its own flag.
- The receiver loads 16 B and repeats until both flags match, then joins `data1` and `data2` (`readLL`).
- Consecutive 8-byte words of user data go to consecutive lines; thread `t` handles lines `t`, `t + nthreads`, …

**LL128:** one line is 16 words of 8 B, written by 8 consecutive threads of a warp with one 16-byte store each:

```
word:     0   1 | 2   3 | 4   5 | ... |12  13 |14   15
        +-------+-------+-------+-----+-------+--------+
thread: |  t0   |  t1   |  t2   | ... |  t6   |  t7    |
        | d   d | d   d | d   d |     | d   d | d  FLAG|
        +-------+-------+-------+-----+-------+--------+
          15 data words = 120 B          word 15 = step+1 (64-bit)
```

- Thread 7 of each group of 8 (`flagThread`, `tid % 8 == 7`) stores `{data, flag}` in place of `{data, data}` (`store128(ptr, v[u], flagThread ? flag : v[u+1])`).
- A warp handles `WireWordPerSlice = 32 × 8 = 256` words (2 KB, 16 lines) at a time. Thread `wid` starts at word `2 × wid` and makes 4 stores, 32 words apart; each store instruction covers 512 B = 4 lines:

```
warp slice (2 KB)
  store 0: lines  0-3    threads 0-7 -> line 0, 8-15 -> line 1, 16-23 -> line 2, 24-31 -> line 3
  store 1: lines  4-7
  store 2: lines  8-11
  store 3: lines 12-15
  user data per slice: 16 lines × 120 B = 1920 B (the LL128 grain)
```

- The user data is packed into the 15 data slots of each line; the flag threads' spare data word is moved through the warp's 2 KB of shared memory (`loadRegsBegin`, `storeRegs`).
- The receiving warp loads the same 2 KB; only the flag threads compare word 15, and the warp reloads until none needs to (`__any_sync`).

**Simple:** the buffer is plain data, 8 slots of one step each:

```
connector buffer, Simple part (buffSizes[SIMPLE], default 4 MiB = 1 << 22)
+-----------+-----------+-----------+-----     -----+-----------+
|  step 0   |  step 1   |  step 2   |      ...      |  step 7   |
|  512 KB   |  512 KB   |  512 KB   |               |  512 KB   |
+-----------+-----------+-----------+-----     -----+-----------+
  stepSize = buffSizes[SIMPLE] / NCCL_STEPS;  step s is in slot s % 8
```

```
          sender                                  receiver
  1. wait: head + 8 >= step + StepPerSlice   (a free slot)
  2. write the slice's data
  3. barrier, then fence.acq_rel.sys
  4. tail = step + StepPerSlice  ------------> 5. wait: tail >= step + StepPerSlice
                                               6. barrier, then read or reduce the slot(s)
  head  <------------------------------------  7. head = step + StepPerSlice
```

- One `tail` update covers a whole slice: for the ring all-reduce `StepPerSlice = 2`, 1 MB at the default size. The fence is paid once per slice and the data moves with plain 16-byte loads and stores.
- In the p2p transport (and in smccl, `csrc/comm.cu`) `tail` sits beside the receiver's buffer (`recvCtrl->tail`) and `head` on the sender's side (`sendCtrl->head`).
- **Direct mode** (Simple only): when the peer's user buffer is known (`ptrExchange`, `DirectWrite`/`DirectRead` in `prims_simple.h`), the sender writes straight into the peer's output buffer and only the `head`/`tail` handshake remains.

| | LL | LL128 | Simple |
|---|---|---|---|
| Line size | 16 B | 128 B | no lines |
| Data per flag | 4 B | 120 B | one slice (1 MB, ring all-reduce, default size) |
| Who writes one flag's data | 1 thread, 1 store | 8 threads, 1 store each | every thread of the group, then 1 posting thread |
| What must arrive whole | 8 B | 128 B | nothing (fence instead) |
| Buffer used for data | 50% | 93.75% | 100% |

### Fences: write side and read side

A fence is an ordering rule, not a cache flush: anyone who sees the stores after the fence also sees the stores before it. The hardware implements `fence.acq_rel.sys` by stalling the thread until its earlier stores are acknowledged at system scope (for NVLink, accepted by the peer GPU's memory system). Nothing is written back from a cache: the L2 is the point of coherence, and a store over NVLink lands in the peer's L2.

Both sides take part:

| | Write side | Read side |
|---|---|---|
| Simple | all threads store; barrier; posting thread: `fence.acq_rel.sys`, `st.relaxed.sys tail` (`postPeer`) | one thread spins with `ld.volatile tail` (`loadStepValue`); barrier; all threads load the data with volatile loads (`reduceCopy`) |
| LL | one 16 B volatile store, data and flags together | 16 B volatile load until the flags match |
| LL128 | 16 B stores, flag in the same 128 B line | 16 B loads until the warp's flags match |

- **The read side's shortcut:** the formally required read-side counterpart is an acquire load of `tail`. NCCL uses a volatile load instead (`prims_simple.h`: "volatile is faster than acquire but not as correct. Make sure reduceCopy loads data using volatile so it doesn't see stale data in L1"). A volatile load bypasses L1 and reads L2; the barrier orders the data loads after the wait.
- **What LL and LL128 save** is the write-side fence: the flag arrives in the same store as its data. The read side does the same volatile polling as Simple.
- **Network proxy:** LL128's `postSend` calls `__threadfence_system()` (sm_90+, `__threadfence()` before) before the `tail` store when a proxy is attached.

### Fence-related CUDA APIs

Device intrinsics:

| API | Scope | PTX (sm_70+) |
|---|---|---|
| `__threadfence_block()` | the CTA | `fence.sc.cta` (`membar.cta`) |
| `__threadfence()` | the GPU | `fence.sc.gpu` (`membar.gl`) |
| `__threadfence_system()` | the system: host, peer GPUs, NICs | `fence.sc.sys` (`membar.sys`) |
| `__syncthreads()`, `__syncwarp()`, `grid.sync()`, `cluster.sync()` | barriers that also order memory at their scope | `bar.sync`, … |

libcu++ (`<cuda/atomic>`), memory order and scope chosen separately (`thread_scope_block`, `_cluster`, `_device`, `_system`):

```cpp
cuda::atomic_thread_fence(cuda::std::memory_order_release, cuda::thread_scope_system);
cuda::atomic_ref<uint64_t, cuda::thread_scope_system> t(*tail);
t.store(step, cuda::std::memory_order_release);   // st.release.sys
v = t.load(cuda::std::memory_order_acquire);      // ld.acquire.sys
```

PTX (inline asm or `cuda::ptx::`):

| Instruction | Use |
|---|---|
| `fence.sc.{cta,cluster,gpu,sys}` | sequentially consistent fence (what the intrinsics emit) |
| `fence.acq_rel.{cta,cluster,gpu,sys}` | lighter fence; NCCL's `fence_acq_rel_sys()` (`device/op128.h`) |
| `ld.acquire`, `st.release`, `atom.acq_rel`, `red.release` | ordering attached to one access, no separate fence |
| `ld.relaxed.sys`, `st.relaxed.sys` | atomic at the scope, no ordering; NCCL's `tail` store |
| `ld.volatile`, `st.volatile` | older form: bypasses L1, no formal ordering; NCCL's LL accesses and `tail` polling |
| `fence.proxy.async`, `fence.proxy.tensormap` | order normal accesses against TMA / `cp.async.bulk` |
| `fence.mbarrier_init` | publish an `mbarrier` initialization to the cluster |
| `multimem.ld_reduce.acquire.sys` | NVLS multicast load with acquire (`NvlsMinPolling`) |

Host and driver:

| API | Orders |
|---|---|
| `std::atomic_thread_fence` | host-thread ordering, e.g. writes to pinned memory the GPU polls |
| `cudaStreamSynchronize`, `cudaEventSynchronize`, `cudaStreamWaitEvent` | whole operations: everything before is complete and visible |
| `cuStreamWriteValue64` / `cuStreamWaitValue64` | stream memory operations; a write has a barrier unless `CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER`, a wait can take `CU_STREAM_WAIT_VALUE_FLUSH` |
| `cuFlushGPUDirectRDMAWrites` / `cudaDeviceFlushGPUDirectRDMAWrites` | makes a NIC's GPUDirect RDMA writes into GPU memory visible to later CUDA work (relevant to IBGDA) |

## 6. Algorithms

An algorithm defines which ranks exchange which chunks (`include/plugin/nccl_tuner.h`).

| ID | Algorithm | Collectives (device code) | Protocols | Hardware |
|---|---|---|---|---|
| 0 | Tree | AllReduce | Simple, LL, LL128 | any |
| 1 | Ring | AllReduce, AllGather, ReduceScatter, Broadcast, Reduce | Simple, LL, LL128 | any |
| 2 | CollNet Direct | AllReduce, AllGather, ReduceScatter | Simple | SHARP switches |
| 3 | CollNet Chain | AllReduce | Simple | SHARP switches |
| 4 | NVLS | AllReduce, AllGather, ReduceScatter | Simple | NVSwitch v3+ |
| 5 | NVLS Tree | AllReduce | Simple | NVSwitch v3+, multi-node |
| 6 | PAT | AllGather, ReduceScatter | Simple | one rank per node, or multi-node with NVLS |

### Ring

`device/all_reduce.h`, `runRing`. All-reduce takes 2(n−1) steps per chunk:

```
step 0          : send own chunk                               directSend
steps 1..n-2    : recv, reduce with own data, send             directRecvReduceDirectSend
step n-1        : recv, reduce, store final result, send       directRecvReduceCopyDirectSend
steps n..2n-3   : recv final result, store, forward            directRecvCopyDirectSend
step 2n-2       : recv final result, store                     directRecv
```

- All-gather (`all_gather.h`) and reduce-scatter (`reduce_scatter.h`) are each one half of this.
- Bus bandwidth factor (nccl-tests): all-reduce 2(n−1)/n; all-gather and reduce-scatter (n−1)/n.

### Tree

`device/all_reduce.h`: `runTreeUpDown`, `runTreeSplit`.

- **Topology** (`graph/connect.cc`, `graph/trees.cc`):
  - inside a node: a chain of local ranks
  - across nodes: a double binary tree from `ncclGetDtree`, so every node is a leaf in one tree and an interior node in the other
  - channels in the lower half use tree 0, the upper half tree 1
- **Data flow:** reduce up to the root, broadcast down. Latency grows as O(log nNodes) instead of O(n) for ring.
- `runTreeSplit` divides the CTA's warps between the up (reduce) and down (broadcast) directions.

### PAT (Parallel Aggregated Trees)

`device/all_gather.h`, `device/reduce_scatter.h` (`RunWorkColl<..., NCCL_ALGO_PAT, ...>`).

- **Connections** (`transport/generic.cc`, `ncclTransportPatConnect` *(not vendored)*): each rank connects to the nodes at distance ±2^k for 2^k < nNodes.
- **Scheduling:** one thread runs `PatAGAlgorithm` / `PatRSAlgorithm` and writes steps into a shared-memory queue (`ncclPatStep`). Worker warp groups execute them with `patCopy`. This gives log-depth exchanges.
- **Enable rules** (`tuning/pat.cc` *(not vendored)*): `isOneRPN`, or multi-node with NVLS for the intra-node phase; Simple only.

### NVLS and CollNet

- **NVLS:** reduction inside the NVSwitch. A GPU issues `multimem.ld_reduce` / `multimem.st` on multicast addresses (sm_90+, NVSwitch v3+).
- **CollNet:** reduction inside the network switch (SHARP).

Both take reduction work and link traffic off the GPUs.

## 7. Kernel execution path

```
__global__ ncclDevKernel_<coll>_<op>_<type>_<algo>_<proto>(ncclDevKernelArgs4K args)   // generated by device/generate.py
  └─ ncclKernelMain<SpecializedFnId, RunWorkBatch<...>>(&args.args)                    // device/common.h
       - copy args to shared memory; blockIdx.x → channelId (n-th set bit of channelMask)
       - warp 0: load ncclKernelComm into ncclShmem.comm
       - warp 1: load ncclDevChannel into ncclShmem.channel
       - other warps: loadWorkBatchToShmem (works from kernel args or the work FIFO, `workStorageType`)
       - loop over work batches; abort check between batches
  └─ RunWorkBatch::run()                       // iterate works; nWarps per work
  └─ RunWorkColl<Fn, T, RedOp, Algo, Proto>::run(tid, nthreads, work)   // device/<coll>.h
  └─ runRing / runTree... (algorithm)          // calls prims.directSend / recvReduceSend / ...
  └─ Primitives<T, RedOp, Fan, Direct, Proto, P2p>   // device/primitives.h + prims_*.h
       - roles (Simple): RoleWaitRecv, RoleWaitSend, RolePostRecv, RolePostSend, one thread per peer each;
         workers (nworkers) run reduceCopy
       - waitPeer → reduceCopy (device/common_kernel.h) → postPeer
  └─ reduceCopy<Unroll, RedOp, T, ...>          // vectorized loads/stores, FuncSum etc. (reduce_kernel.h)
```

| Item | Detail |
|---|---|
| Shared memory | `ncclShmemData` (static, includes a 16 KB work storage on sm_90+) plus dynamic scratch `ncclShmemDynamicSize()` = per-warp scratch × 20 warps |
| Registers | built with `-maxrregcount=96` (`makefiles/common.mk` *(not vendored)*) |
| Work | `ncclDevWorkColl`: `channelLo/Hi`, `nWarps`, `root`, `sendbuff`, `recvbuff`, `cbd{countLo, countMid, countHi, chunkGrains*}`, `redOpArg`, flags (`regUsed`, `oneNode`, `isOneRPN`, `direct`) |
| Work batch | `ncclDevWorkBatch`: `funcId`, `workType`, `offsetBase`, `offsetBitset`, `nextJump`. Several collectives can share one launch (aggregation). |
| Function table | `ncclDevFuncTable[funcId]` dispatches non-specialized combinations through a function pointer |

## 8. Host enqueue path

```
ncclAllReduce → ncclEnqueueCheck → task appended to comm->planner     (enqueue.cc)
ncclGroupEnd (implicit for single calls) →
  ncclPrepareTasks: sort/aggregate tasks; ncclGetAlgoInfo → tuner picks (algo, proto, nChannels, nWarps)
  scheduleCollTasksToPlan: CBD channel partition, calcCollChunking → chunk sizes
  build ncclDevKernelArgs (+ work batches; work in args or in the work FIFO)
  proxy ops for network channels
  cudaLaunchKernelEx on the user's stream (optionally captured in a CUDA graph)
```

- **Tuner** (`tuning/`): cost model `time = latency + bytes / bandwidth` for each (algorithm, protocol), from per-hardware tables plus the topology, and the lowest predicted time wins. It can be overridden with `NCCL_ALGO`, `NCCL_PROTO`, or a tuner plugin (`include/plugin/nccl_tuner.h`).
- **Chunk size:** derived from `buffSizes[proto] / NCCL_STEPS`, reduced for tree/LL128 and PAT at small sizes, then aligned to the grain.

## 9. Symmetric kernels

`device/symmetric/` *(not vendored)*, public device API in `include/nccl_device/`.

- **Buffers:** registered symmetrically. Each rank holds pointers to the same buffer on all peers (`ncclSymPtr`), and kernels read and write peer memory directly with no connector FIFOs.
- **Kernels:**
  - `AllReduce_AGxLL_R`: all-gather with LL lines, then each rank reduces locally
  - `AllReduce_RSxLD_AGxST`: reduce-scatter by loads from peers, then all-gather by stores to peers
  - TMA variants (`RSxTmaLD_AGxTmaST`)
  - multicast variants (`*MC`, NVLS)
  - multi-node rail variants over GIN (GPU-initiated networking)
- **Target:** small and medium messages, the range where inference engines otherwise use custom all-reduce kernels.

## 10. SM usage

- **SMs per collective:** a collective holds nChannels CTAs per GPU for its whole duration, usually 16–32 SMs on H100/B200 (of 132/148). Concurrent compute kernels get the remaining SMs and share memory bandwidth.
- **Controls:** `NCCL_MIN/MAX_CTAS`, `NCCL_NCHANNELS`, and per-communicator config (`ncclConfig_t.minCTAs/maxCTAs`).
- **No co-residency requirement:** NCCL kernels on different GPUs don't need to be co-scheduled. Inside one GPU, the CTAs of one launch are independent channels. Several ranks on one GPU are rejected ("Duplicate GPU detected", since NCCL 2.5), because their spin-waiting CTAs could starve each other of SMs.

### One rank in several communicators

- **Channels belong to a communicator.** Each communicator has its own channels, with their own ring and tree neighbours, connectors and buffers. A rank in two communicators (e.g. a tensor-parallel and a data-parallel group from `ncclCommSplit`) has two separate channel sets. `splitShare` lets a child share the parent's resources (proxy, buffers); the child's channels are still its own.
- **CTAs per collective:** a collective on one communicator is one kernel launch with one CTA per channel it uses (section 7). The lower bound is one channel: `ncclConfig_t.minCTAs` ("lower bound on channels/CTAs", `nccl.h.in`) or `NCCL_MIN_CTAS` can be 1, and small messages use few channels anyway (section 3, "How many channels").
- **Minimum SMs:**

| Collectives of the two communicators | Minimum SMs per GPU |
|---|---|
| serialized (same stream, or the same order on every rank) | 1: the kernels run one after the other on the same SM |
| concurrent (different streams, e.g. data-parallel gradient all-reduce overlapping tensor-parallel work) | 2: both kernels resident, one CTA each, and NCCL CTAs do not share an SM (below) |

- **Deadlock risk:** CUDA does not guarantee that kernels on different streams run concurrently. If ranks issue collectives of two communicators in different orders and the GPU cannot hold both kernels, each rank's kernel waits for a peer that is running the other communicator's kernel. NCCL's documentation on using multiple communicators concurrently describes this; the safe pattern is a consistent order on every rank, or a group call (`ncclGroupStart/End`).

### CTAs per SM

An SM holds as many CTAs as the tightest of its limits allows. For NCCL kernels on GB10, registers and shared memory each allow only one.

| Limit (GB10, sm_121, measured with `cudaDeviceGetAttribute` and `cuobjdump`) | Value |
|---|---|
| resident CTAs per SM (hardware) | 24 |
| threads per SM | 1536 |
| registers per SM | 65,536 |
| registers per thread, NCCL kernels | 96 (`-maxrregcount=96`, `makefiles/common.mk` *(not vendored)*; every kernel built here reaches the cap) |
| threads per CTA, NCCL kernels | 512–640 (section 3, "Threads per CTA") |
| registers per NCCL CTA | 49,152–61,440 |
| static shared memory per NCCL CTA | 37,824 bytes |
| dynamic shared memory per NCCL CTA | 61,760 bytes: `ncclShmemDynamicSize()` = `ncclShmemScratchWarpSize()` × 20 warps (`include/device.h`); 3,088 bytes per warp on sm_12x, set by the Simple unroll of 6 |
| shared memory per SM | 102,400 bytes, of which each CTA also takes 1,024 reserved |
| **NCCL CTAs per SM** | **1** |

- **Why one:** a 512-thread NCCL CTA uses 75% of the register file, and on GB10 98% of the shared memory, so a second NCCL CTA never fits. NCCL 2.32.3 does not declare this: `DEFINE_ncclDevKernel` (`device/common.h`) has no `__launch_bounds__`. It follows from the register cap, the thread counts and the scratch shared memory.
- **Sharing with compute:** other kernels' CTAs can run on an SM next to an NCCL CTA if their registers, threads and shared memory fit in what is left. With a 512-thread NCCL CTA on GB10 that is:

| Resource | SM total | NCCL CTA | Left |
|---|---|---|---|
| registers | 65,536 | 49,152 | 16,384 |
| threads | 1,536 | 512 | 1,024 |
| shared memory (with the 1,024 reserved bytes) | 102,400 | 100,608 | 1,792 |

  On GB10 shared memory is the binding limit: a GEMM CTA needs tens of KB for its tiles, so an SM running an NCCL CTA runs no GEMM CTA. On H100 (228 KB of shared memory per SM, Simple unroll of 8: 82,240 bytes dynamic) about 100 KB of shared memory is left and registers bind instead; 16,384 registers hold a small CTA (e.g. 128 threads × 128 registers), not a typical GEMM CTA. Overlapping communication and compute therefore means splitting SMs between them (e.g. green contexts), not sharing SMs.

## 11. Mapping to smccl

| NCCL | smccl |
|---|---|
| rank = GPU | rank = `nChannels` CTAs, one per SM |
| one launch per rank | one cooperative launch for all ranks: `blockIdx.y` = rank, `blockIdx.x` = channel |
| `ncclDevKernelArgs` in kernel parameters | per-rank args blob in global memory, `args + blockIdx.y * 4096` passed to `ncclKernelMain` unchanged |
| topology search, rings | one ring per channel, order 0..n−1 |
| trees | `graph/connect.cc` logic: chain inside node, `ncclGetDtree` across nodes |
| p2p transport | same connector layout in one global-memory pool |
| tuner | caller chooses algorithm and protocol; partition and chunk sizes ported from `enqueue.cc` |
| co-residency | guaranteed by cooperative launch (grid ≤ resident capacity) |
| `ncclCommAbort` | `smcclWait(timeout)` sets the same `abortFlag` |
| `ncclCommSplit` with `splitShare` | `smcclCommSplit`: own channels and connectors; shares the parent's `abortFlag` |
| each rank calls `ncclCommSplit(color, key)` | Python `Comm.split(color, key)` takes the colors and keys of all ranks at once (`smccl.SPLIT_NOCOLOR` = −1); `comm.node[r]` and `comm.local_rank[r]` give rank r's node and localRank, `comm.local_ranks` the localRanks. smccl requires each node's ranks to be consecutive in key order and every node to contribute equally, because its topology needs one localRanks for all nodes; `ncclCommSplit` accepts any colors and keys |
| `ncclGroupStart/End` over several communicators: one kernel per communicator | `smcclGroupStart/End`: collectives of different communicators fused into one cooperative launch, all their CTAs resident at once |
| one NCCL CTA per SM (register file) | one CTA per SM, enforced by `__launch_bounds__(NCCL_MAX_NTHREADS, 1)` in `csrc/kernels.h` and shared-memory padding; a fused launch must fit in 48 CTAs on GB10 |

See `README.md` for supported features, results, and differences from NCCL.

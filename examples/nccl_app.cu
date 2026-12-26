// The "Typical application code" example of nccl_notes.md, section 1, unchanged.
// Build and run on smccl: make, then ./build/nccl_app --ranks 16 --local-ranks 8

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

// NCCL application code with result checks, run on smccl through the NCCL API
// library (csrc/nccl_api.cu) and launcher (csrc/launcher.cu).
//
//   make && ./build/test_nccl_api --ranks 16 --local-ranks 8
//
// Same structure as examples/nccl_app.cu (launcher environment, ncclCommInitRank,
// ncclCommSplit by node and by localRank), plus every collective, an in-place
// all-reduce, a group call whose operations are issued in a different order on
// different ranks, and collectives with every rank on the same stream (on smccl,
// launched on that stream with no events). Inputs are small integers, so sums
// are exact.

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <vector>

#define NCCLCHECK(cmd) do { ncclResult_t r = (cmd); if (r != ncclSuccess) { \
    fprintf(stderr, "rank %d: %s: %s (%s)\n", rank, #cmd, ncclGetErrorString(r), ncclGetLastError(NULL)); \
    return 1; } } while (0)

static int envInt(const char* name) {
  const char* v = getenv(name);
  if (!v) { fprintf(stderr, "%s is not set\n", name); exit(1); }
  return atoi(v);
}

// Value of element i of rank r's input for test t.
static float val(int t, int r, size_t i) { return (float)((r * 7 + (int)(i % 13) + t) % 9 - 4); }

static std::vector<float> fill(int t, int r, size_t n) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++) v[i] = val(t, r, i);
  return v;
}

static int check(int rank, char const* what, std::vector<float> const& got, std::vector<float> const& want) {
  for (size_t i = 0; i < want.size(); i++)
    if (got[i] != want[i]) {
      fprintf(stderr, "rank %d: %s: element %zu is %g, expected %g\n", rank, what, i, got[i], want[i]);
      return 1;
    }
  return 0;
}

int main(void) {
  int rank = envInt("RANK"), nRanks = envInt("WORLD_SIZE");
  int localRank = envInt("LOCAL_RANK"), localRanks = envInt("LOCAL_WORLD_SIZE");
  int node = rank / localRanks, nNodes = nRanks / localRanks;
  cudaSetDevice(localRank);

  ncclUniqueId id;
  NCCLCHECK(ncclGetUniqueId(&id));
  ncclComm_t comm, nodeComm, localRankComm;
  NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, rank));
  NCCLCHECK(ncclCommSplit(comm, node, rank, &nodeComm, NULL));
  NCCLCHECK(ncclCommSplit(comm, localRank, rank, &localRankComm, NULL));

  int n1, r1, n2, r2;
  NCCLCHECK(ncclCommCount(nodeComm, &n1));
  NCCLCHECK(ncclCommUserRank(nodeComm, &r1));
  NCCLCHECK(ncclCommCount(localRankComm, &n2));
  NCCLCHECK(ncclCommUserRank(localRankComm, &r2));
  if (n1 != localRanks || r1 != localRank || n2 != nNodes || r2 != node) {
    fprintf(stderr, "rank %d: split gave (%d of %d) and (%d of %d)\n", rank, r1, n1, r2, n2);
    return 1;
  }

  const size_t count = 100003;
  float *x, *y, *g, *z;
  cudaMalloc(&x, count * sizeof(float));
  cudaMalloc(&y, count * sizeof(float));
  cudaMalloc(&g, (size_t)nRanks * count * sizeof(float));
  cudaMalloc(&z, count * sizeof(float));
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  int bad = 0;
  std::vector<float> out(nRanks * count), want;

  // 1. All-reduce on nodeComm: sum over the ranks of this node.
  std::vector<float> in = fill(1, rank, count);
  cudaMemcpyAsync(x, in.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream);
  NCCLCHECK(ncclAllReduce(x, y, count, ncclFloat, ncclSum, nodeComm, stream));
  cudaMemcpyAsync(out.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  want.assign(count, 0);
  for (int l = 0; l < localRanks; l++)
    for (size_t i = 0; i < count; i++) want[i] += val(1, node * localRanks + l, i);
  bad |= check(rank, "all-reduce on nodeComm", out, want);

  // 2. Group call on localRankComm and nodeComm, issued in a different order by
  //    odd and even ranks: in-place all-reduce of y over localRankComm, and
  //    all-gather of x over localRankComm, and broadcast of x from nodeComm rank 1.
  int root = localRanks > 1 ? 1 : 0;
  NCCLCHECK(ncclGroupStart());
  if (rank % 2 == 0) {
    NCCLCHECK(ncclAllReduce(y, y, count, ncclFloat, ncclSum, localRankComm, stream));
    NCCLCHECK(ncclAllGather(x, g, count, ncclFloat, localRankComm, stream));
    NCCLCHECK(ncclBroadcast(x, z, count, ncclFloat, root, nodeComm, stream));
  } else {
    NCCLCHECK(ncclBroadcast(x, z, count, ncclFloat, root, nodeComm, stream));
    NCCLCHECK(ncclAllReduce(y, y, count, ncclFloat, ncclSum, localRankComm, stream));
    NCCLCHECK(ncclAllGather(x, g, count, ncclFloat, localRankComm, stream));
  }
  NCCLCHECK(ncclGroupEnd());
  cudaMemcpyAsync(out.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  want.assign(count, 0);  // sum over every rank
  for (int q = 0; q < nRanks; q++)
    for (size_t i = 0; i < count; i++) want[i] += val(1, q, i);
  bad |= check(rank, "in-place all-reduce on localRankComm", out, want);
  out.resize(nNodes * count);
  cudaMemcpy(out.data(), g, nNodes * count * sizeof(float), cudaMemcpyDeviceToHost);
  want.clear();
  for (int nd = 0; nd < nNodes; nd++) {
    std::vector<float> part = fill(1, nd * localRanks + localRank, count);
    want.insert(want.end(), part.begin(), part.end());
  }
  bad |= check(rank, "all-gather on localRankComm", out, want);
  out.resize(count);
  cudaMemcpy(out.data(), z, count * sizeof(float), cudaMemcpyDeviceToHost);
  bad |= check(rank, "broadcast on nodeComm", out, fill(1, node * localRanks + root, count));

  // 3. Reduce-scatter on comm, then reduce on comm to rank 0.
  std::vector<float> big = fill(2, rank, nRanks * count);
  cudaMemcpy(g, big.data(), nRanks * count * sizeof(float), cudaMemcpyHostToDevice);
  NCCLCHECK(ncclReduceScatter(g, y, count, ncclFloat, ncclSum, comm, stream));
  NCCLCHECK(ncclReduce(x, z, count, ncclFloat, ncclSum, 0, comm, stream));
  cudaStreamSynchronize(stream);
  cudaMemcpy(out.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost);
  want.assign(count, 0);
  for (int q = 0; q < nRanks; q++)
    for (size_t i = 0; i < count; i++) want[i] += val(2, q, rank * count + i);
  bad |= check(rank, "reduce-scatter on comm", out, want);
  if (rank == 0) {
    cudaMemcpy(out.data(), z, count * sizeof(float), cudaMemcpyDeviceToHost);
    want.assign(count, 0);
    for (int q = 0; q < nRanks; q++)
      for (size_t i = 0; i < count; i++) want[i] += val(1, q, i);
    bad |= check(rank, "reduce on comm", out, want);
  }

  // 4. All ranks on the same stream (the default stream, stream 0): on smccl the
  //    kernel goes straight onto that stream with no events. An all-reduce and,
  //    in one group call, an all-gather and a second all-reduce that reads the
  //    first one's result.
  cudaMemcpy(x, in.data(), count * sizeof(float), cudaMemcpyHostToDevice);
  NCCLCHECK(ncclAllReduce(x, y, count, ncclFloat, ncclSum, comm, 0));
  NCCLCHECK(ncclGroupStart());
  NCCLCHECK(ncclAllGather(x, g, count, ncclFloat, comm, 0));
  NCCLCHECK(ncclAllReduce(y, z, count, ncclFloat, ncclSum, comm, 0));
  NCCLCHECK(ncclGroupEnd());
  cudaStreamSynchronize(0);
  want.assign(count, 0);
  for (int q = 0; q < nRanks; q++)
    for (size_t i = 0; i < count; i++) want[i] += val(1, q, i);
  cudaMemcpy(out.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost);
  bad |= check(rank, "all-reduce on stream 0", out, want);
  for (size_t i = 0; i < count; i++) want[i] *= nRanks;
  cudaMemcpy(out.data(), z, count * sizeof(float), cudaMemcpyDeviceToHost);
  bad |= check(rank, "all-reduce of an all-reduce, group call on stream 0", out, want);
  out.resize((size_t)nRanks * count);
  cudaMemcpy(out.data(), g, (size_t)nRanks * count * sizeof(float), cudaMemcpyDeviceToHost);
  want.clear();
  for (int q = 0; q < nRanks; q++) {
    std::vector<float> part = fill(1, q, count);
    want.insert(want.end(), part.begin(), part.end());
  }
  bad |= check(rank, "all-gather on stream 0", out, want);

  // 5. Point-to-point, on the rank's own stream: a ring send/recv
  //    in one group call; ncclAlltoAll, ncclGather and ncclScatter (built on
  //    ncclSend/ncclRecv); and a send/recv ring on nodeComm.
  {
    size_t const cnt = 1001;
    float *a, *b;
    cudaMalloc(&a, (size_t)nRanks * cnt * sizeof(float));
    cudaMalloc(&b, (size_t)nRanks * cnt * sizeof(float));
    int const next = (rank + 1) % nRanks, prev = (rank - 1 + nRanks) % nRanks;
    cudaMemcpy(x, in.data(), count * sizeof(float), cudaMemcpyHostToDevice);
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclSend(x, count, ncclFloat, next, comm, stream));
    NCCLCHECK(ncclRecv(y, count, ncclFloat, prev, comm, stream));
    NCCLCHECK(ncclGroupEnd());
    cudaStreamSynchronize(stream);
    out.resize(count);
    cudaMemcpy(out.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost);
    bad |= check(rank, "send/recv ring on comm", out, fill(1, prev, count));

    // All-to-all: chunk q of rank r's input is fill(10 + q, r); chunk q of its output must be fill(10 + r, q).
    std::vector<float> chunks;
    for (int q = 0; q < nRanks; q++) {
      std::vector<float> c = fill(10 + q, rank, cnt);
      chunks.insert(chunks.end(), c.begin(), c.end());
    }
    cudaMemcpy(a, chunks.data(), chunks.size() * sizeof(float), cudaMemcpyHostToDevice);
    NCCLCHECK(ncclAlltoAll(a, b, cnt, ncclFloat, comm, stream));
    cudaStreamSynchronize(stream);
    out.resize((size_t)nRanks * cnt);
    cudaMemcpy(out.data(), b, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    want.clear();
    for (int q = 0; q < nRanks; q++) {
      std::vector<float> c = fill(10 + rank, q, cnt);
      want.insert(want.end(), c.begin(), c.end());
    }
    bad |= check(rank, "all-to-all on comm", out, want);

    // Gather to root nRanks - 1: chunk q is rank q's fill(20, q).
    int const groot = nRanks - 1;
    std::vector<float> mine = fill(20, rank, cnt);
    cudaMemcpy(a, mine.data(), cnt * sizeof(float), cudaMemcpyHostToDevice);
    NCCLCHECK(ncclGather(a, b, cnt, ncclFloat, groot, comm, stream));
    cudaStreamSynchronize(stream);
    if (rank == groot) {
      cudaMemcpy(out.data(), b, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
      want.clear();
      for (int q = 0; q < nRanks; q++) {
        std::vector<float> c = fill(20, q, cnt);
        want.insert(want.end(), c.begin(), c.end());
      }
      bad |= check(rank, "gather on comm", out, want);
    }

    // Scatter from root 1 % nRanks: rank q gets the root's chunk q, fill(30 + q, root).
    int const sroot = 1 % nRanks;
    if (rank == sroot) {
      chunks.clear();
      for (int q = 0; q < nRanks; q++) {
        std::vector<float> c = fill(30 + q, sroot, cnt);
        chunks.insert(chunks.end(), c.begin(), c.end());
      }
      cudaMemcpy(a, chunks.data(), chunks.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    NCCLCHECK(ncclScatter(a, b, cnt, ncclFloat, sroot, comm, stream));
    cudaStreamSynchronize(stream);
    out.resize(cnt);
    cudaMemcpy(out.data(), b, cnt * sizeof(float), cudaMemcpyDeviceToHost);
    bad |= check(rank, "scatter on comm", out, fill(30 + rank, sroot, cnt));

    // Ring on nodeComm (ranks of this node).
    int const lnext = node * localRanks + (localRank + 1) % localRanks;
    int const lprev = node * localRanks + (localRank - 1 + localRanks) % localRanks;
    NCCLCHECK(ncclGroupStart());
    NCCLCHECK(ncclSend(x, count, ncclFloat, (localRank + 1) % localRanks, nodeComm, stream));
    NCCLCHECK(ncclRecv(z, count, ncclFloat, (localRank - 1 + localRanks) % localRanks, nodeComm, stream));
    NCCLCHECK(ncclGroupEnd());
    cudaStreamSynchronize(stream);
    out.resize(count);
    cudaMemcpy(out.data(), z, count * sizeof(float), cudaMemcpyDeviceToHost);
    bad |= check(rank, "send/recv ring on nodeComm", out, fill(1, lprev, count));
    (void)lnext;

    // A pipeline: each call involves two ranks only (no group, the others do not call). Needs a
    // kernel per rank: green contexts or a process per rank; with one kernel for all ranks every
    // rank must join each call.
    if (getenv("SMCCL_GREEN_CTX") || getenv("SMCCL_PROCS")) {
      for (int m = 0; m < 5; m++) {
        std::vector<float> in0 = fill(40 + m, 0, count);
        if (rank == 0)
          cudaMemcpyAsync(x, in0.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream);
        else
          NCCLCHECK(ncclRecv(x, count, ncclFloat, rank - 1, comm, stream));
        if (rank < nRanks - 1) NCCLCHECK(ncclSend(x, count, ncclFloat, rank + 1, comm, stream));
        cudaStreamSynchronize(stream);
        cudaMemcpy(out.data(), x, count * sizeof(float), cudaMemcpyDeviceToHost);
        bad |= check(rank, "pipeline of sends and receives", out, in0);
      }
    }
    cudaFree(a);
    cudaFree(b);
  }

  ncclComm_t comms[3] = {localRankComm, nodeComm, comm};
  for (int i = 0; i < 3; i++) {
    NCCLCHECK(ncclCommFinalize(comms[i]));
    NCCLCHECK(ncclCommDestroy(comms[i]));
  }
  cudaFree(x); cudaFree(y); cudaFree(g); cudaFree(z);
  cudaStreamDestroy(stream);
  if (rank == 0) printf("%s: %d ranks, %d per node\n", bad ? "FAIL" : "ok", nRanks, localRanks);
  return bad;
}

// Pipeline-parallel inference of GPT transformer blocks, forward only, as plain NCCL application code:
// no framework, cuBLAS and a few kernels. The same source runs on real NCCL (one process per
// GPU) and on smccl (build/pp_infer, a process per rank under MPS: python scripts/run_mps.py ./build/pp_infer
// --ranks N; or every rank in one process, each in its own green context: SMCCL_GREEN_CTX=1 ./build/pp_infer
// --ranks N).
//
// The blocks: x += proj(attn(LN1(x))); x += W2 gelu(W1 LN2(x)) (pre-LayerNorm, causal multi-head
// attention, bias everywhere), fp32. Rank s holds blocks [s * L / pp, (s + 1) * L / pp); the input is
// [batch, sequence, width] activations, cut into microbatches. For each microbatch, rank s receives its
// input from rank s - 1 (ncclRecv), runs its blocks and sends the result to rank s + 1 (ncclSend); the last
// rank keeps the output. Weights and input come from a hash of (block, tensor, index), so every rank makes
// its own blocks' weights, identically on any library and any rank count; no kernel uses atomics, so the
// output is bit-identical to one rank running every block (PPI_RANKS=1 is the reference).
//
// Settings (environment): PPI_LAYERS (16), PPI_D (1024), PPI_HEADS (16), PPI_T (sequence, 512), PPI_B
// (sequences, 16), PPI_MICRO (microbatches, 8), PPI_WARMUP (3), PPI_ITERS (10). From the launcher: RANK,
// WORLD_SIZE, LOCAL_RANK.
//
// Output (last rank): "RESULT {json}": ranks, micro, step_ms (median over PPI_ITERS of the slowest rank's
// forward pass of the whole batch), hash (FNV-1a 64 of the output's bytes), and with one rank block_ms (each
// block's mean time per microbatch).

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

static thread_local int rank_ = 0;  // smccl's green contexts: one thread per rank
#define CK(x) do { cudaError_t ck_e_ = (x); if (ck_e_ != cudaSuccess) { \
  fprintf(stderr, "rank %d: %s: %s\n", rank_, #x, cudaGetErrorString(ck_e_)); exit(1); } } while (0)
#define NK(x) do { ncclResult_t nk_r_ = (x); if (nk_r_ != ncclSuccess) { \
  fprintf(stderr, "rank %d: %s: %s\n", rank_, #x, ncclGetErrorString(nk_r_)); exit(1); } } while (0)
#define BK(x) do { cublasStatus_t bk_s_ = (x); if (bk_s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "rank %d: %s: cuBLAS status %d\n", rank_, #x, (int)bk_s_); exit(1); } } while (0)

static int envI(char const* n, int d) {
  char const* v = getenv(n);
  return v && *v ? atoi(v) : d;
}

// ----------------------------------------------------------------------------- kernels (no atomics)

__device__ inline float hashUnit(uint32_t a, uint32_t b, uint32_t c) {  // in [-1, 1)
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  return (float)(h >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

__global__ void fillHash(float* p, size_t n, uint32_t a, uint32_t b, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = scale * hashUnit(a, b, (uint32_t)i);
}

// y = LayerNorm(x) * g + b per row of D (one block per row; fixed reduction order).
__global__ void layerNorm(float const* x, float* y, float const* g, float const* b, int D) {
  __shared__ float red[32];
  float const* xr = x + (size_t)blockIdx.x * D;
  float s = 0;
  for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (threadIdx.x == 0) red[0] = s;
  }
  __syncthreads();
  float const mean = red[0] / D;
  __syncthreads();
  float v = 0;
  for (int i = threadIdx.x; i < D; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  float const inv = rsqrtf(red[0] / D + 1e-5f);
  for (int i = threadIdx.x; i < D; i += blockDim.x) y[(size_t)blockIdx.x * D + i] = (xr[i] - mean) * inv * g[i] + b[i];
}

// y[r, c] += bias[c]; with gelu: y = gelu(y + bias); with res: res += y + bias.
__global__ void biasAct(float* y, float const* bias, size_t rows, int cols, int gelu, float* res) {
  size_t n = rows * cols;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = y[i] + bias[i % cols];
    if (gelu) v = 0.5f * v * (1.f + erff(v * 0.70710678f));
    if (res) res[i] += v; else y[i] = v;
  }
}

// Causal softmax of each row of S [bh][T][T] (row q keeps keys 0..q; the rest become 0). One block per row.
__global__ void causalSoftmax(float* S, int T) {
  __shared__ float red[32];
  float* row = S + (size_t)blockIdx.x * T;
  int const q = blockIdx.x % T;
  float m = -INFINITY;
  for (int k = threadIdx.x; k <= q; k += blockDim.x) m = fmaxf(m, row[k]);
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x < 32) {
    m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (threadIdx.x == 0) red[0] = m;
  }
  __syncthreads();
  m = red[0];
  __syncthreads();
  float s = 0;
  for (int k = threadIdx.x; k <= q; k += blockDim.x) s += expf(row[k] - m);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (threadIdx.x == 0) red[0] = s;
  }
  __syncthreads();
  float const inv = 1.f / red[0];
  for (int k = threadIdx.x; k < T; k += blockDim.x) row[k] = k <= q ? expf(row[k] - m) * inv : 0.f;
}

// ----------------------------------------------------------------------------- one block

struct Block {
  float *ln1g, *ln1b, *wqkv, *bqkv, *wo, *bo, *ln2g, *ln2b, *w1, *b1, *w2, *b2;
};

struct Scratch {
  float *h, *qkv, *att, *S, *mlp;
};

// out = x W^T (+ nothing): x [N][in] row-major, W [out][in] row-major -> y [N][out].
static void linear(cublasHandle_t cb, float const* x, float const* W, float* y, int N, int in, int out) {
  float const one = 1.f, zero = 0.f;
  BK(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, out, N, in, &one, W, in, x, in, &zero, y, out));
}

static void runBlock(cublasHandle_t cb, cudaStream_t st, Block const& w, float* x, Scratch const& s, int B, int T,
                     int D, int H) {
  int const N = B * T, hd = D / H;
  int const g = 1024;
  float const one = 1.f, zero = 0.f, scale = 1.f / sqrtf((float)hd);
  layerNorm<<<N, 256, 0, st>>>(x, s.h, w.ln1g, w.ln1b, D);
  linear(cb, s.h, w.wqkv, s.qkv, N, D, 3 * D);
  biasAct<<<g, 256, 0, st>>>(s.qkv, w.bqkv, N, 3 * D, 0, nullptr);
  for (int b = 0; b < B; b++) {
    float const* q = s.qkv + (size_t)b * T * 3 * D;
    float const* k = q + D;
    float const* v = q + 2 * D;
    float* S = s.S;  // [H][T][T]
    // S^T (col-major T_k x T_q) = K Q^T per head.
    BK(cublasSgemmStridedBatched(cb, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hd, &scale, k, 3 * D, hd, q, 3 * D, hd, &zero,
                                 S, T, (long long)T * T, H));
    causalSoftmax<<<H * T, 128, 0, st>>>(S, T);
    // O (col-major hd x T_q, ld D) = V P^T per head.
    BK(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, hd, T, T, &one, v, 3 * D, hd, S, T, (long long)T * T,
                                 &zero, s.att + (size_t)b * T * D, D, hd, H));
  }
  linear(cb, s.att, w.wo, s.h, N, D, D);
  biasAct<<<g, 256, 0, st>>>(s.h, w.bo, N, D, 0, x);
  layerNorm<<<N, 256, 0, st>>>(x, s.h, w.ln2g, w.ln2b, D);
  linear(cb, s.h, w.w1, s.mlp, N, D, 4 * D);
  biasAct<<<g, 256, 0, st>>>(s.mlp, w.b1, N, 4 * D, 1, nullptr);
  linear(cb, s.mlp, w.w2, s.h, N, 4 * D, D);
  biasAct<<<g, 256, 0, st>>>(s.h, w.b2, N, D, 0, x);
}

static float* alloc(size_t n) {
  float* p;
  CK(cudaMalloc(&p, n * sizeof(float)));
  return p;
}

static Block makeBlock(int layer, int D, cudaStream_t st) {
  Block w;
  struct T {
    float** p;
    size_t n;
    float scale;
    int ones;
  } ts[] = {{&w.ln1g, (size_t)D, 0.1f, 1},  {&w.ln1b, (size_t)D, 0.02f, 0},         {&w.wqkv, 3ull * D * D, 0.02f, 0},
            {&w.bqkv, 3ull * D, 0.02f, 0},  {&w.wo, (size_t)D * D, 0.02f, 0},       {&w.bo, (size_t)D, 0.02f, 0},
            {&w.ln2g, (size_t)D, 0.1f, 1},  {&w.ln2b, (size_t)D, 0.02f, 0},         {&w.w1, 4ull * D * D, 0.02f, 0},
            {&w.b1, 4ull * D, 0.02f, 0},    {&w.w2, 4ull * D * D, 0.02f, 0},        {&w.b2, (size_t)D, 0.02f, 0}};
  for (int i = 0; i < 12; i++) {
    *ts[i].p = alloc(ts[i].n);
    fillHash<<<256, 256, 0, st>>>(*ts[i].p, ts[i].n, 1000 + layer, i, ts[i].scale);
  }
  // LayerNorm gains near 1: g = 1 + 0.1 * u.
  std::vector<float> ones(D, 1.f);
  float* tmp = alloc(D);
  for (float* g : {w.ln1g, w.ln2g}) {
    CK(cudaMemcpyAsync(tmp, ones.data(), D * sizeof(float), cudaMemcpyHostToDevice, st));
    float const one = 1.f;
    (void)one;
    biasAct<<<64, 256, 0, st>>>(g, tmp, 1, D, 0, nullptr);  // g += 1
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaFree(tmp));
  return w;
}

int main(void) {
  rank_ = envI("RANK", 0);
  int const nRanks = envI("WORLD_SIZE", 1), local = envI("LOCAL_RANK", 0);
  int const L = envI("PPI_LAYERS", 16), D = envI("PPI_D", 1024), H = envI("PPI_HEADS", 16);
  int const T = envI("PPI_T", 512), Bt = envI("PPI_B", 16), M = envI("PPI_MICRO", 8);
  int const warm = envI("PPI_WARMUP", 3), iters = envI("PPI_ITERS", 10);
  if (Bt % M || L < nRanks || D % H) {
    fprintf(stderr, "PPI_B must be a multiple of PPI_MICRO, PPI_LAYERS >= ranks, PPI_D a multiple of PPI_HEADS\n");
    return 1;
  }
  int dev = 0;
  CK(cudaGetDeviceCount(&dev));
  CK(cudaSetDevice(local % dev));
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  cublasHandle_t cb;
  BK(cublasCreate(&cb));
  BK(cublasSetStream(cb, st));
  BK(cublasSetMathMode(cb, CUBLAS_PEDANTIC_MATH));  // fp32, no TF32

  ncclComm_t comm = nullptr;
  if (nRanks > 1) {
    ncclUniqueId id;
    NK(ncclGetUniqueId(&id));
    NK(ncclCommInitRank(&comm, nRanks, id, rank_));
  }
  int const first = (int)((long long)L * rank_ / nRanks), last = (int)((long long)L * (rank_ + 1) / nRanks);
  std::vector<Block> blocks;
  for (int l = first; l < last; l++) blocks.push_back(makeBlock(l, D, st));

  int const Bm = Bt / M;
  size_t const microN = (size_t)Bm * T * D;
  float* in = alloc(microN * M);   // rank 0: the input; others: received microbatches
  float* out = alloc(microN * M);  // this rank's result per microbatch
  if (rank_ == 0) fillHash<<<1024, 256, 0, st>>>(in, microN * M, 7, 7, 1.f);
  Scratch s{alloc((size_t)Bm * T * D), alloc((size_t)Bm * T * 3 * D), alloc((size_t)Bm * T * D),
            alloc((size_t)H * T * T), alloc((size_t)Bm * T * 4 * D)};
  CK(cudaStreamSynchronize(st));

  bool const timeBlocks = nRanks == 1;
  std::vector<cudaEvent_t> ev(timeBlocks ? (L + 1) * M : 0);
  for (auto& e : ev) CK(cudaEventCreate(&e));
  std::vector<double> blockMs(L, 0.0);

  auto forward = [&](bool record) {
    for (int m = 0; m < M; m++) {
      float* x = out + m * microN;
      if (rank_ > 0) NK(ncclRecv(in + m * microN, microN, ncclFloat, rank_ - 1, comm, st));
      CK(cudaMemcpyAsync(x, in + m * microN, microN * sizeof(float), cudaMemcpyDeviceToDevice, st));
      for (size_t b = 0; b < blocks.size(); b++) {
        if (record) CK(cudaEventRecord(ev[m * (L + 1) + b], st));
        runBlock(cb, st, blocks[b], x, s, Bm, T, D, H);
      }
      if (record) CK(cudaEventRecord(ev[m * (L + 1) + blocks.size()], st));
      if (rank_ < nRanks - 1) NK(ncclSend(x, microN, ncclFloat, rank_ + 1, comm, st));
    }
  };

  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  float *tdev = alloc(nRanks), *tme = alloc(1);
  std::vector<float> times, all(nRanks);
  for (int it = 0; it < warm + iters; it++) {
    if (comm) {  // start together
      NK(ncclAllGather(tme, tdev, 1, ncclFloat, comm, st));
      CK(cudaStreamSynchronize(st));
    }
    CK(cudaEventRecord(a, st));
    forward(timeBlocks && it >= warm);
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (timeBlocks && it >= warm)
      for (int m = 0; m < M; m++)
        for (int l = 0; l < L; l++) {
          float t;
          CK(cudaEventElapsedTime(&t, ev[m * (L + 1) + l], ev[m * (L + 1) + l + 1]));
          blockMs[l] += t / (iters * M);
        }
    if (comm) {  // the slowest rank's time
      CK(cudaMemcpy(tme, &ms, sizeof(float), cudaMemcpyHostToDevice));
      NK(ncclAllGather(tme, tdev, 1, ncclFloat, comm, st));
      CK(cudaStreamSynchronize(st));
      CK(cudaMemcpy(all.data(), tdev, nRanks * sizeof(float), cudaMemcpyDeviceToHost));
      ms = *std::max_element(all.begin(), all.end());
    }
    if (it >= warm) times.push_back(ms);
  }
  if (rank_ == nRanks - 1) {
    std::vector<unsigned char> h(microN * M * sizeof(float));
    CK(cudaMemcpy(h.data(), out, h.size(), cudaMemcpyDeviceToHost));
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : h) hash = (hash ^ c) * 1099511628211ull;
    std::sort(times.begin(), times.end());
    std::string bl;
    for (int l = 0; timeBlocks && l < L; l++) bl += (l ? "," : "") + std::to_string(blockMs[l]);
    printf("RESULT {\"ranks\": %d, \"micro\": %d, \"layers\": %d, \"d\": %d, \"t\": %d, \"batch\": %d, "
           "\"step_ms\": %.4f, \"hash\": \"%016llx\"%s%s%s}\n",
           nRanks, M, L, D, T, Bt, times[times.size() / 2], (unsigned long long)hash,
           timeBlocks ? ", \"block_ms\": [" : "", bl.c_str(), timeBlocks ? "]" : "");
    fflush(stdout);
  }
  if (comm) {
    NK(ncclCommFinalize(comm));
    NK(ncclCommDestroy(comm));
  }
  return 0;
}

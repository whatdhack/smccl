// Memory bandwidth ceilings for the paths smccl and NCCL use, by number of CTAs.
//
// Each CTA occupies one SM (padded dynamic shared memory) and streams 16-byte
// loads and stores with 512 threads. Buffers are 1 GiB, far larger than L2, so
// the traffic reaches HBM.
//
// Paths:
//   local       read and write on this GPU (smccl: every rank on one GPU)
//   peer_write  read this GPU, write the next GPU over NVLink (NCCL's sends)
//   peer_read   read the next GPU over NVLink, write this GPU
//   ring        every GPU at once: read itself, write the next GPU, so each
//               GPU also receives writes from the previous one (NCCL's ring)
// Ops (loop shapes):
//   copy        dst = a, NCCL-style loop: each thread loads U x 16 B, then
//               stores them, then loads the next U (as NCCL's reduceCopyPacks,
//               where U = COLL_UNROLL: 8 on sm_80+ except 6 on sm_12x, else 4)
//   reduce      dst = a + b, the same loop (a and b on this GPU)
//   copy-pipe   dst = a, double-buffered: two register sets of U x 16 B used in
//               turn, so the next group's loads are in flight while the thread
//               waits on the current group and stores it (2U loads in flight)
//   load        loads only: each thread loads U x 16 B per group and folds them into a register
//               (from a on this GPU, or from the next GPU on the peer_read path)
//   store       stores only: each thread stores U x 16 B per group, one constant (seed + 1) set before the loop
//               (to dst on this GPU, or to the next GPU on the peer_write and ring paths)
//   copy-ws     dst = a, warp-specialized: P producer warps only load, into a
//               ring of S buffers in shared memory (U x 16 B per thread per
//               buffer); the other 16 - P warps only store, from the buffers to
//               dst. Named barriers mark each buffer full or empty, so loads
//               and stores overlap within the CTA.
//
// Output, one line per (path, op, CTAs), per launching GPU: bytes moved per second (copied, loaded,
// stored, or produced by reduce), the same per CTA, memory traffic (reads + writes), the part that
// crosses NVLink, the time per launch, the SM clock during the last launch (MHz, from clock64 and
// %globaltimer), and bytes moved per CTA per SM clock. Result files before 2026-11-22 15:30 printed reads + writes
// in the first two columns and had no GB/s_mem column.
//
//   nvcc -std=c++17 -O3 -arch=sm_100 tests/membw_probe.cu -o membw_probe
//   ./membw_probe [GiB per buffer = 1] [iters = 10] [key=value ...]
//     paths=local,peer_write,peer_read,ring   (default: all that the GPU count allows)
//     ops=copy,reduce,copy-pipe,load,store,copy-ws   (default: all)
//     ctas=1,2,4,...                            (default: 1 2 4 8 16 24 32 48 64 96 128 SMs)
//     unroll=4,8,16                             (U for copy, reduce, copy-pipe, load, store;
//                                                default: NCCL's COLL_UNROLL for this GPU;
//                                                U in {1,2,4,6,8,16}, copy-pipe U <= 8)
//     ws=P:U:S                                  (default 8:8:3: 8 producer warps, 8 x 16 B
//                                                per producer thread per buffer, 3 buffers;
//                                                32 KiB of loads in flight, as the copy loop)
//     verify=0|1                                (default 1: check every copy op's result once)
//     wsmode=0|1|2                              (debug, copy-ws only: 1 skips the stores, 2 skips
//                                                the loads; use with verify=0)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                  \
  do {                                                                                         \
    cudaError_t e_ = (x);                                                                      \
    if (e_ != cudaSuccess) {                                                                   \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));       \
      exit(1);                                                                                 \
    }                                                                                          \
  } while (0)

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;

// SM clock during a launch: thread 0 of CTA 0 (which runs for the whole launch, as every CTA does in
// these grid-stride loops) records clock64() and %globaltimer (ns) at its start and end.
__device__ unsigned long long gClk[4];
__device__ __forceinline__ unsigned long long globalNs() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void clkBegin() {
  if (blockIdx.x == 0 && threadIdx.x == 0) { gClk[0] = clock64(); gClk[1] = globalNs(); }
}
__device__ __forceinline__ void clkEnd() {
  if (blockIdx.x == 0 && threadIdx.x == 0) { gClk[2] = clock64(); gClk[3] = globalNs(); }
}

// Global loads and stores exactly as NCCL issues them (op128.h: ld_volatile_global<16>, st_global<16>):
// volatile asm with a memory clobber, so a group's loads all go out before its stores.
__device__ __forceinline__ float4 ldv(float4 const* p) {
  union { float4 f; unsigned long long u[2]; } r;
  asm volatile("ld.volatile.global.v2.b64 {%0,%1}, [%2];" : "=l"(r.u[0]), "=l"(r.u[1]) : "l"(p) : "memory");
  return r.f;
}
__device__ __forceinline__ void stg(float4* p, float4 v) {
  union { float4 f; unsigned long long u[2]; } r;
  r.f = v;
  asm volatile("st.global.v2.b64 [%0], {%1,%2};" ::"l"(p), "l"(r.u[0]), "l"(r.u[1]) : "memory");
}
__device__ __forceinline__ void stg(uint4* p, uint4 v) {
  union { uint4 i; unsigned long long u[2]; } r;
  r.i = v;
  asm volatile("st.global.v2.b64 [%0], {%1,%2};" ::"l"(p), "l"(r.u[0]), "l"(r.u[1]) : "memory");
}

__device__ __forceinline__ float4 add4(float4 x, float4 y) {
  return make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}

// NCCL-style loop: n float4 elements, a grid-stride loop in groups of U per thread.
template <bool Reduce, int U>
__global__ void __launch_bounds__(kThreads, 1) stream(float4* __restrict__ dst, float4 const* __restrict__ a,
                                                   float4 const* __restrict__ b, size_t n) {
  extern __shared__ char pad[];  // only to keep one CTA per SM
  clkBegin();
  size_t const stride = (size_t)gridDim.x * kThreads * U;
  for (size_t base = (size_t)blockIdx.x * kThreads * U + threadIdx.x; base < n; base += stride) {
    float4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      size_t i = base + (size_t)u * kThreads;
      if (i < n) v[u] = ldv(a + i);
    }
    if (Reduce) {
#pragma unroll
      for (int u = 0; u < U; u++) {
        size_t i = base + (size_t)u * kThreads;
        if (i < n) v[u] = add4(v[u], ldv(b + i));
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      size_t i = base + (size_t)u * kThreads;
      if (i < n) stg(dst + i, v[u]);
    }
  }
  clkEnd();
  if (threadIdx.x == 0 && n == 0) pad[0] = 0;
}

template <int U>
__device__ __forceinline__ void loadGroup(float4 (&v)[U], float4 const* a, size_t base, size_t n) {
#pragma unroll
  for (int u = 0; u < U; u++) {
    size_t i = base + (size_t)u * kThreads;
    if (i < n) v[u] = ldv(a + i);
  }
}
template <int U>
__device__ __forceinline__ void storeGroup(float4* dst, float4 const (&v)[U], size_t base, size_t n) {
#pragma unroll
  for (int u = 0; u < U; u++) {
    size_t i = base + (size_t)u * kThreads;
    if (i < n) stg(dst + i, v[u]);
  }
}

// Double-buffered copy: register sets A and B take turns, with no moves between them. While the
// thread waits for one group (to store it), the next group's loads are already in flight.
template <int U>
__global__ void __launch_bounds__(kThreads, 1) streamPipe(float4* dst, float4 const* a, size_t n) {
  extern __shared__ char pad[];
  clkBegin();
  size_t const stride = (size_t)gridDim.x * kThreads * U;
  size_t base = (size_t)blockIdx.x * kThreads * U + threadIdx.x;
  float4 A[U], B[U];
  // No __restrict__ here: a and dst may alias, so no store can move above an earlier load, and the empty
  // asm with a memory clobber keeps the compiler from sinking the loads below the stores. With
  // __restrict__ the loads become read-only (LDG.CONSTANT) and the compiler stores a group before issuing
  // the next group's loads.
  loadGroup<U>(A, a, base, n);
  while (base < n) {
    loadGroup<U>(B, a, base + stride, n);  // g(k+1) in flight
    asm volatile("" ::: "memory");
    storeGroup<U>(dst, A, base, n);        // waits for g(k)
    base += stride;
    if (base >= n) break;
    loadGroup<U>(A, a, base + stride, n);  // g(k+2) in flight
    asm volatile("" ::: "memory");
    storeGroup<U>(dst, B, base, n);        // waits for g(k+1)
    base += stride;
  }
  clkEnd();
  if (threadIdx.x == 0 && n == 0) pad[0] = 0;
}

// Loads only. The XOR fold keeps the loads; the store after the loop practically never happens.
template <int U>
__global__ void __launch_bounds__(kThreads, 1) streamLoad(float4* __restrict__ dst, float4 const* __restrict__ a,
                                                       size_t n) {
  clkBegin();
  size_t const stride = (size_t)gridDim.x * kThreads * U;
  unsigned acc = 0;
  for (size_t base = (size_t)blockIdx.x * kThreads * U + threadIdx.x; base < n; base += stride) {
    float4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      size_t i = base + (size_t)u * kThreads;
      v[u] = i < n ? ldv(a + i) : make_float4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < U; u++)
      acc ^= __float_as_uint(v[u].x) ^ __float_as_uint(v[u].y) ^ __float_as_uint(v[u].z) ^ __float_as_uint(v[u].w);
  }
  if (acc == 0x9e3779b9u) dst[(size_t)blockIdx.x * kThreads + threadIdx.x] = make_float4(0, 0, 0, 0);
  clkEnd();
}

// Stores only: one constant value, computed before the loop, so the loop does no arithmetic for the data.
// seed + 1 is never 0, so an element left at 0 by the reset before verification shows as not written,
// and each GPU writes its own value.
template <int U>
__global__ void __launch_bounds__(kThreads, 1) streamStore(float4* __restrict__ dst, size_t n, unsigned seed) {
  clkBegin();
  uint4* d = reinterpret_cast<uint4*>(dst);
  uint4 const c = make_uint4(seed + 1, seed + 1, seed + 1, seed + 1);
  size_t const stride = (size_t)gridDim.x * kThreads * U;
  for (size_t base = (size_t)blockIdx.x * kThreads * U + threadIdx.x; base < n; base += stride) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      size_t i = base + (size_t)u * kThreads;
      if (i < n) stg(d + i, c);
    }
  }
  clkEnd();
}

using StreamFn = void (*)(float4*, float4 const*, float4 const*, size_t);
using PipeFn = void (*)(float4*, float4 const*, size_t);
template <bool R>
static StreamFn streamFor(int u) {
  switch (u) {
    case 1: return stream<R, 1>;
    case 2: return stream<R, 2>;
    case 4: return stream<R, 4>;
    case 6: return stream<R, 6>;
    case 8: return stream<R, 8>;
    case 16: return stream<R, 16>;
    default: return nullptr;
  }
}
using LoadFn = void (*)(float4*, float4 const*, size_t);
using StoreFn = void (*)(float4*, size_t, unsigned);
static LoadFn loadFor(int u) {
  switch (u) {
    case 1: return streamLoad<1>;
    case 2: return streamLoad<2>;
    case 4: return streamLoad<4>;
    case 6: return streamLoad<6>;
    case 8: return streamLoad<8>;
    case 16: return streamLoad<16>;
    default: return nullptr;
  }
}
static StoreFn storeFor(int u) {
  switch (u) {
    case 1: return streamStore<1>;
    case 2: return streamStore<2>;
    case 4: return streamStore<4>;
    case 6: return streamStore<6>;
    case 8: return streamStore<8>;
    case 16: return streamStore<16>;
    default: return nullptr;
  }
}
static PipeFn pipeFor(int u) {
  switch (u) {
    case 1: return streamPipe<1>;
    case 2: return streamPipe<2>;
    case 4: return streamPipe<4>;
    case 6: return streamPipe<6>;
    case 8: return streamPipe<8>;
    default: return nullptr;  // 16 would need 128 registers of data per thread
  }
}

// Named barriers (0 is __syncthreads): bar.arrive signals without waiting, bar.sync waits.
__device__ __forceinline__ void barSync(int id, int count) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void barArrive(int id, int count) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(count) : "memory");
}

// Warp-specialized copy. The CTA takes chunks blockIdx.x, blockIdx.x + gridDim.x, ...; chunk k goes
// through buffer k % S. Producer warps (warp < P) wait until the buffer is empty, load the chunk into
// registers and write it to the buffer, then mark it full. Consumer warps wait until it is full, store it
// to dst, then mark it empty, but only if a later chunk will reuse the buffer (no unmatched arrivals at
// exit). Barrier FULL(s) = 1 + s, EMPTY(s) = 1 + S + s; S <= 7.
template <int U>
__global__ void __launch_bounds__(kThreads, 1) streamWs(float4* __restrict__ dst, float4 const* __restrict__ a,
                                                     size_t n, int P, int S, int mode) {
  extern __shared__ float4 ring[];
  clkBegin();
  int const warp = threadIdx.x / 32;
  int const nP = P * 32, nC = kThreads - nP;
  size_t const chunk = (size_t)nP * U;  // float4 per buffer
  auto chunkBase = [&](int k) { return ((size_t)blockIdx.x + (size_t)k * gridDim.x) * chunk; };
  if (warp < P) {
    int const t = threadIdx.x;
    for (int k = 0; chunkBase(k) < n; k++) {
      size_t const base = chunkBase(k);
      int const s = k % S;
      if (k >= S) barSync(1 + S + s, kThreads);
      float4 v[U];
#pragma unroll
      for (int u = 0; u < U; u++) {
        size_t i = base + (size_t)u * nP + t;
        if (mode == 2) v[u] = make_float4(0, 0, 0, 0);
        else if (i < n) v[u] = ldv(a + i);
      }
#pragma unroll
      for (int u = 0; u < U; u++) ring[(size_t)s * chunk + (size_t)u * nP + t] = v[u];
      // No fence: bar.arrive makes this thread's earlier memory accesses visible to the threads that
      // bar.sync on the same barrier (PTX barrier semantics; CUTLASS's named barriers rely on it).
      barArrive(1 + s, kThreads);
    }
  } else {
    int const t = threadIdx.x - nP;
    for (int k = 0; chunkBase(k) < n; k++) {
      size_t const base = chunkBase(k);
      int const s = k % S;
      barSync(1 + s, kThreads);
      // Batches of 8: all shared-memory reads first, then the 8 stores, so no store waits on its read.
      for (size_t e0 = t; e0 < chunk; e0 += (size_t)nC * 8) {
        float4 v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          size_t e = e0 + (size_t)j * nC;
          if (e < chunk) v[j] = ring[(size_t)s * chunk + e];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          size_t e = e0 + (size_t)j * nC, i = base + e;
          if (e >= chunk) continue;
          if (mode == 1) {
            if (v[j].x == 12345.f) dst[i] = v[j];  // practically never: keeps the read, drops the store
          } else if (i < n) {
            stg(dst + i, v[j]);
          }
        }
      }
      // No fence here: it could wait for the global stores to complete. The buffer's shared-memory
      // reads are done (their values were stored), and bar.arrive orders them before the producers'
      // bar.sync.
      if (chunkBase(k + S) < n) barArrive(1 + S + s, kThreads);
    }
  }
  clkEnd();
}

// Verification: a = pattern(i, seed) as uint4; check counts elements of dst that differ.
__global__ void fill(uint4* a, size_t n, unsigned seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    a[i] = make_uint4((unsigned)i, (unsigned)(i >> 32), seed, ~(unsigned)i);
}
__global__ void check(uint4 const* d, size_t n, unsigned seed, unsigned long long* bad) {
  unsigned long long b = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = d[i];
    b += v.x != (unsigned)i || v.y != (unsigned)(i >> 32) || v.z != seed || v.w != ~(unsigned)i;
  }
  if (b) atomicAdd(bad, b);
}
// For the store-only op: every element must hold the constant seed + 1.
__global__ void checkConst(uint4 const* d, size_t n, unsigned seed, unsigned long long* bad) {
  unsigned long long b = 0;
  unsigned const c = seed + 1;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = d[i];
    b += v.x != c || v.y != c || v.z != c || v.w != c;
  }
  if (b) atomicAdd(bad, b);
}

struct Gpu {
  int dev;
  float4 *a, *b, *dst;  // a, b: sources; dst: destination for writes into this GPU
  cudaStream_t s;
  cudaEvent_t e0, e1;
};

static std::vector<std::string> split(std::string const& s, char sep) {
  std::vector<std::string> out;
  size_t p = 0;
  while (true) {
    size_t q = s.find(sep, p);
    out.push_back(s.substr(p, q - p));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

int main(int argc, char** argv) {
  double gib = 1.0;
  int iters = 10, positional = 0, verify = 1;
  int wsP = 8, wsU = 8, wsS = 3, wsMode = 0;
  std::vector<std::string> paths, ops = {"copy", "reduce", "copy-pipe", "load", "store", "copy-ws"};
  std::vector<int> ctas, unrolls;
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    size_t eq = arg.find('=');
    if (eq == std::string::npos) {
      if (positional == 0) gib = atof(arg.c_str());
      else if (positional == 1) iters = atoi(arg.c_str());
      positional++;
      continue;
    }
    std::string key = arg.substr(0, eq), val = arg.substr(eq + 1);
    if (key == "paths") paths = split(val, ',');
    else if (key == "ops") ops = split(val, ',');
    else if (key == "ctas") for (auto& c : split(val, ',')) ctas.push_back(atoi(c.c_str()));
    else if (key == "unroll") for (auto& c : split(val, ',')) unrolls.push_back(atoi(c.c_str()));
    else if (key == "ws") {
      auto f = split(val, ':');
      if (f.size() != 3) { fprintf(stderr, "ws=P:U:S\n"); return 2; }
      wsP = atoi(f[0].c_str()); wsU = atoi(f[1].c_str()); wsS = atoi(f[2].c_str());
    } else if (key == "wsmode") wsMode = atoi(val.c_str());
    else if (key == "verify") verify = atoi(val.c_str());
    else { fprintf(stderr, "unknown option %s\n", arg.c_str()); return 2; }
  }
  if (wsP < 1 || wsP >= kWarps || wsS < 1 || wsS > 7 || (wsU != 1 && wsU != 2 && wsU != 4 && wsU != 8 && wsU != 16)) {
    fprintf(stderr, "ws=P:U:S needs 1 <= P < %d, U in {1,2,4,8,16}, 1 <= S <= 7\n", kWarps);
    return 2;
  }
  size_t bytes = (size_t)(gib * (1ull << 30));
  size_t n = bytes / sizeof(float4);

  int nGpus;
  CK(cudaGetDeviceCount(&nGpus));
  nGpus = std::min(nGpus, 16);
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  int sms = prop.multiProcessorCount;
  int arch = prop.major * 10 + prop.minor;
  int ncclUnroll = arch >= 80 ? (prop.major == 12 ? 6 : 8) : 4;  // ncclCollUnroll() in NCCL's device.h
  if (unrolls.empty()) unrolls = {ncclUnroll};
  for (int u : unrolls)
    if (!streamFor<false>(u)) { fprintf(stderr, "unroll %d: use 1, 2, 4, 6, 8 or 16\n", u); return 2; }
  int smem = (int)prop.sharedMemPerMultiprocessor / 2 + 1024;  // two CTAs cannot share an SM
  smem = std::min(smem, (int)prop.sharedMemPerBlockOptin);
  int ringBytes = wsS * wsP * 32 * wsU * (int)sizeof(float4);
  int smemWs = std::max(smem, ringBytes);
  if (smemWs > (int)prop.sharedMemPerBlockOptin) {
    fprintf(stderr, "ws ring of %d B exceeds %d B of shared memory per CTA\n", ringBytes,
            (int)prop.sharedMemPerBlockOptin);
    return 2;
  }
  if (paths.empty()) {
    paths = {"local"};
    if (nGpus > 1) paths.insert(paths.end(), {"peer_write", "peer_read", "ring"});
  }
  for (auto& p : paths)
    if (p != "local" && nGpus < 2) { fprintf(stderr, "path %s needs 2 GPUs\n", p.c_str()); return 2; }
  if (ctas.empty()) {
    for (int c : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128}) if (c <= sms) ctas.push_back(c);
    if (ctas.back() != sms) ctas.push_back(sms);
  }
  std::string ul;
  for (int u : unrolls) ul += (ul.empty() ? "" : ",") + std::to_string(u);
  printf("# membw_probe: %d x %s (sm_%d), %d SMs, L2 %d MB, %.2f GiB per buffer, %d iters, %d threads,"
         " copy/reduce/pipe: unroll %s x 16 B per thread (NCCL's COLL_UNROLL here: %d), %d B dynamic smem per CTA;"
         " copy-ws: %d producer warps, %d consumer warps, %d x 16 B per producer thread per buffer, %d buffers"
         " (%d B), %d B dynamic smem\n",
         nGpus, prop.name, arch, sms, prop.l2CacheSize >> 20, gib, iters, kThreads, ul.c_str(), ncclUnroll, smem, wsP,
         kWarps - wsP, wsU, wsS, ringBytes, smemWs);

  auto wsKernel = [&]() -> void (*)(float4*, float4 const*, size_t, int, int, int) {
    switch (wsU) {
      case 1: return streamWs<1>;
      case 2: return streamWs<2>;
      case 4: return streamWs<4>;
      case 8: return streamWs<8>;
      default: return streamWs<16>;
    }
  }();

  std::vector<Gpu> g(nGpus);
  unsigned long long* bad[16] = {};
  for (int d = 0; d < nGpus; d++) {
    g[d].dev = d;
    CK(cudaSetDevice(d));
    for (int p = 0; p < nGpus; p++) {
      int ok = 0;
      if (p != d && cudaDeviceCanAccessPeer(&ok, d, p) == cudaSuccess && ok) {
        cudaError_t e = cudaDeviceEnablePeerAccess(p, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) CK(e);
        cudaGetLastError();
      }
    }
    CK(cudaMalloc(&g[d].a, bytes));
    CK(cudaMalloc(&g[d].b, bytes));
    CK(cudaMalloc(&g[d].dst, bytes));
    fill<<<1024, 256>>>((uint4*)g[d].a, n, (unsigned)d);
    CK(cudaMemset(g[d].b, 0, bytes));
    CK(cudaMemset(g[d].dst, 0, bytes));
    CK(cudaMalloc(&bad[d], sizeof(unsigned long long)));
    for (int u : unrolls) {
      CK(cudaFuncSetAttribute(streamFor<false>(u), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CK(cudaFuncSetAttribute(streamFor<true>(u), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (pipeFor(u)) CK(cudaFuncSetAttribute(pipeFor(u), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CK(cudaFuncSetAttribute(loadFor(u), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CK(cudaFuncSetAttribute(storeFor(u), cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    CK(cudaFuncSetAttribute(wsKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smemWs));
    CK(cudaStreamCreateWithFlags(&g[d].s, cudaStreamNonBlocking));
    CK(cudaEventCreate(&g[d].e0));
    CK(cudaEventCreate(&g[d].e1));
    CK(cudaDeviceSynchronize());
  }

  printf("%-11s %-13s %5s %12s %12s %12s %12s %10s %8s %10s\n", "path", "op", "ctas", "GB/s_gpu", "GB/s_cta",
         "GB/s_mem", "GB/s_nvlink", "ms", "SM_MHz", "B/clk_cta");
  for (auto const& path : paths) {
    for (auto const& opName : ops) {
     for (int unroll : (opName == "copy-ws" ? std::vector<int>{0} : unrolls)) {
      std::string const& op = opName;
      if (op == "copy-pipe" && !pipeFor(unroll)) continue;
      std::string label = op == "copy-ws" ? op : op + "-u" + std::to_string(unroll);
      bool reduce = op == "reduce", loadOnly = op == "load", storeOnly = op == "store";
      if (op != "copy" && op != "reduce" && op != "copy-pipe" && op != "copy-ws" && !loadOnly && !storeOnly) {
        fprintf(stderr, "unknown op %s\n", op.c_str());
        return 2;
      }
      // Which GPUs launch, and the pointers of each.
      std::vector<int> launchers = {0};
      if (path == "ring") {
        launchers.clear();
        for (int d = 0; d < nGpus; d++) launchers.push_back(d);
      }
      auto ptrs = [&](int d, float4*& dst, float4 const*& a, float4 const*& b) {
        int next = (d + 1) % nGpus;
        a = g[d].a;
        b = g[d].b;
        dst = g[d].dst;
        if (path == "peer_write" || path == "ring") dst = g[next].dst;
        if (path == "peer_read") a = g[next].a;  // b stays local
      };
      auto launch = [&](int d, int c) {
        float4* dst;
        float4 const *a, *b;
        ptrs(d, dst, a, b);
        CK(cudaSetDevice(d));
        if (op == "reduce")
          streamFor<true>(unroll)<<<c, kThreads, smem, g[d].s>>>(dst, a, b, n);
        else if (op == "copy")
          streamFor<false>(unroll)<<<c, kThreads, smem, g[d].s>>>(dst, a, b, n);
        else if (op == "copy-pipe")
          pipeFor(unroll)<<<c, kThreads, smem, g[d].s>>>(dst, a, n);
        else if (loadOnly)
          loadFor(unroll)<<<c, kThreads, smem, g[d].s>>>(dst, a, n);
        else if (storeOnly)
          storeFor(unroll)<<<c, kThreads, smem, g[d].s>>>(dst, n, (unsigned)d);
        else
          wsKernel<<<c, kThreads, smemWs, g[d].s>>>(dst, a, n, wsP, wsS, wsMode);
      };
      if (verify && !reduce && !loadOnly) {
        // One launch with the largest CTA count; then every written dst must hold its source's pattern.
        for (int d : launchers) {
          float4* dst;
          float4 const *a, *b;
          ptrs(d, dst, a, b);
          int owner = (path == "peer_write" || path == "ring") ? (d + 1) % nGpus : d;
          CK(cudaSetDevice(owner));
          CK(cudaMemset(dst, 0, bytes));
          CK(cudaDeviceSynchronize());
        }
        for (int d : launchers) launch(d, ctas.back());
        for (int d : launchers) {
          CK(cudaSetDevice(d));
          CK(cudaStreamSynchronize(g[d].s));
        }
        CK(cudaGetLastError());
        unsigned long long total = 0;
        for (int d : launchers) {
          float4* dst;
          float4 const *a, *b;
          ptrs(d, dst, a, b);
          int owner = (path == "peer_write" || path == "ring") ? (d + 1) % nGpus : d;
          unsigned seed = (path == "peer_read" && !storeOnly) ? (unsigned)((d + 1) % nGpus) : (unsigned)d;
          CK(cudaSetDevice(owner));
          CK(cudaMemset(bad[owner], 0, sizeof(unsigned long long)));
          if (storeOnly)
            checkConst<<<1024, 256>>>((uint4 const*)dst, n, seed, bad[owner]);
          else
            check<<<1024, 256>>>((uint4 const*)dst, n, seed, bad[owner]);
          unsigned long long nbad = 0;
          CK(cudaMemcpy(&nbad, bad[owner], sizeof nbad, cudaMemcpyDeviceToHost));
          total += nbad;
        }
        if (total) {
          printf("# VERIFY FAILED: %s %s: %llu wrong elements\n", path.c_str(), label.c_str(), total);
          fflush(stdout);
          return 1;
        }
      }
      for (int c : ctas) {
        for (int d : launchers) launch(d, c);  // warmup
        for (int d : launchers) {
          CK(cudaSetDevice(d));
          CK(cudaStreamSynchronize(g[d].s));
        }
        for (int d : launchers) {
          CK(cudaSetDevice(d));
          CK(cudaEventRecord(g[d].e0, g[d].s));
        }
        for (int it = 0; it < iters; it++)
          for (int d : launchers) launch(d, c);
        for (int d : launchers) {
          CK(cudaSetDevice(d));
          CK(cudaEventRecord(g[d].e1, g[d].s));
        }
        float msMax = 0;
        for (int d : launchers) {
          CK(cudaSetDevice(d));
          CK(cudaEventSynchronize(g[d].e1));
          float ms;
          CK(cudaEventElapsedTime(&ms, g[d].e0, g[d].e1));
          msMax = std::max(msMax, ms);
        }
        CK(cudaGetLastError());
        double t = msMax / 1e3 / iters;
        double moved = (double)bytes;  // copied, loaded, stored or produced per launch, per launching GPU
        double mem = moved * (reduce ? 3 : (loadOnly || storeOnly) ? 1 : 2);  // reads + writes
        bool crosses = loadOnly ? path == "peer_read"
                       : storeOnly ? (path == "peer_write" || path == "ring")
                                   : path != "local";
        double nvl = crosses ? (double)bytes : 0;
        // SM clock of the last launch on the first launching GPU.
        unsigned long long clk[4];
        CK(cudaSetDevice(launchers[0]));
        CK(cudaMemcpyFromSymbol(clk, gClk, sizeof clk));
        double mhz = clk[3] > clk[1] ? (double)(clk[2] - clk[0]) / (double)(clk[3] - clk[1]) * 1e3 : 0;
        double bpc = mhz > 0 ? moved / t / c / (mhz * 1e6) : 0;  // bytes moved per CTA per SM clock
        printf("%-11s %-13s %5d %12.1f %12.2f %12.1f %12.1f %10.3f %8.0f %10.2f\n", path.c_str(), label.c_str(), c,
               moved / t / 1e9, moved / t / 1e9 / c, mem / t / 1e9, nvl / t / 1e9, t * 1e3, mhz, bpc);
        fflush(stdout);
      }
     }
    }
  }
  return 0;
}

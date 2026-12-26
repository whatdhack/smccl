// Sanity check of CUDA green contexts for smccl: one green context (one set of
// SMs) per rank, each rank launching its own kernel from its own thread, ranks
// meeting only on the GPU through flags.
//
//   nvcc -std=c++17 -O2 -arch=native tests/green_ctx_probe.cu -lcuda -o build/green_ctx_probe
//   build/green_ctx_probe [iters]
//
// Checks, for 2 ranks:
//   1. split the device's SMs into 2 disjoint sets; create a green context and a
//      stream on each
//   2. kernels on each green stream run only on that set of SMs (%smid)
//   3. memory from the primary context (cudaMalloc) is usable in both
//   4. an event recorded on one green stream can be waited on by the other
//   5. both ranks run at once: rank 0 launches a grid large enough to fill every
//      SM it can reach and spins until rank 1, launched afterwards, writes a flag.
//      On green streams with rank 0's grid fitting its own SMs, rank 1 has its own
//      SMs and must get through. Also tried: rank 0's grid larger than its SMs hold,
//      and the control, two ordinary streams with rank 0 filling the GPU, where rank 1
//      never gets an SM (rank 0 gives up after a timeout, about 2 s per wave).
//      Kernels are launched once beforehand: with lazy module loading, a kernel's
//      first launch can wait behind a kernel that spins on it.
//   6. ping-pong: each rank thread launches one small kernel per iteration, the
//      kernels hand a flag back and forth (like an 8-byte all_reduce on 1 channel);
//      reports µs per iteration.
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
  std::printf("FAIL %s: %s (line %d)\n", #x, s_ ? s_ : "?", __LINE__); std::exit(1); } } while (0)
#define RT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::printf("FAIL %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__device__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// Every block records its SM.
__global__ void recordSm(unsigned* sms) {
  if (threadIdx.x == 0) sms[blockIdx.x] = smid();
}

// Rank 0 in check 5: every block spins until *go != 0 or the timeout passes.
__global__ void fillAndWait(volatile int* go, int* timedOut, long long timeoutCycles) {
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    while (*go == 0) {
      if (clock64() - t0 > timeoutCycles) { atomicExch(timedOut, 1); break; }
    }
  }
  __syncthreads();
}
__global__ void setFlag(int* go) { atomicExch(go, 1); __threadfence_system(); }

// Check 6: rank r waits for its turn, then passes the turn on.
__global__ void pingPong(volatile unsigned long long* turn, int rank, unsigned long long seq, int* timedOut) {
  unsigned long long want = 2 * seq + rank;
  long long t0 = clock64();
  while (*turn != want) {
    if (clock64() - t0 > (1ll << 34)) { atomicExch(timedOut, 1); return; }
  }
  __threadfence();
  *turn = want + 1;
  __threadfence_system();
}

struct Rank { CUgreenCtx g = nullptr; CUcontext ctx = nullptr; CUstream s = nullptr; int nSms = 0; };

static bool check5(cudaStream_t s0, cudaStream_t s1, int grid0, int threads, int* go, int* timedOut, long long cycles,
                   double* ms) {
  RT(cudaMemset(go, 0, sizeof(int)));
  RT(cudaMemset(timedOut, 0, sizeof(int)));
  RT(cudaDeviceSynchronize());
  auto t0 = std::chrono::steady_clock::now();
  fillAndWait<<<grid0, threads, 0, s0>>>(go, timedOut, cycles);
  RT(cudaGetLastError());
  std::this_thread::sleep_for(std::chrono::milliseconds(20));   // let rank 0 take its SMs
  setFlag<<<1, 1, 0, s1>>>(go);
  RT(cudaGetLastError());
  RT(cudaStreamSynchronize(s1));
  RT(cudaStreamSynchronize(s0));
  *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  int to = 0;
  RT(cudaMemcpy(&to, timedOut, sizeof(int), cudaMemcpyDeviceToHost));
  return to == 0;
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? std::atoi(argv[1]) : 2000;
  int drv = 0, rtv = 0;
  RT(cudaSetDevice(0));
  RT(cudaFree(nullptr));                               // primary context
  RT(cudaDriverGetVersion(&drv));
  RT(cudaRuntimeGetVersion(&rtv));
  cudaDeviceProp prop;
  RT(cudaGetDeviceProperties(&prop, 0));
  std::printf("device %s, sm_%d%d, %d SMs, driver %d, runtime %d\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, drv, rtv);
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));

  // 1. Split the SMs into 2 equal sets.
  CUdevResource all;
  CU(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  unsigned step = 1;
  {
    unsigned n = 0;   // granularity: ask for sets of 1 SM and see what comes back
    CU(cuDevSmResourceSplitByCount(nullptr, &n, &all, nullptr, 0, 1));
    CUdevResource one[256], rest;
    unsigned m = n < 256 ? n : 256;
    CU(cuDevSmResourceSplitByCount(one, &m, &all, &rest, 0, 1));
    step = one[0].sm.smCount;
    std::printf("1. SM resource: %u SMs; smallest set the driver allows: %u SMs (%u sets)\n", all.sm.smCount,
                one[0].sm.smCount, m);
  }
  // Largest equal sets, in steps of the granularity, that still give 2 sets.
  unsigned perRank = all.sm.smCount / 2 / step * step, nSets = 0;
  CUdevResource sets[2], leftover;
  for (; perRank >= step; perRank -= step) {
    nSets = 2;
    CU(cuDevSmResourceSplitByCount(sets, &nSets, &all, &leftover, 0, perRank));
    if (nSets == 2) break;
  }
  if (nSets < 2) { std::printf("FAIL: got %u sets of %u SMs\n", nSets, perRank); return 1; }
  Rank rk[2];
  for (int r = 0; r < 2; ++r) {
    CUdevResourceDesc desc;
    CU(cuDevResourceGenerateDesc(&desc, &sets[r], 1));
    CU(cuGreenCtxCreate(&rk[r].g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CU(cuCtxFromGreenCtx(&rk[r].ctx, rk[r].g));
    CU(cuGreenCtxStreamCreate(&rk[r].s, rk[r].g, CU_STREAM_NON_BLOCKING, 0));
    rk[r].nSms = sets[r].sm.smCount;
  }
  std::printf("   rank 0: %d SMs, rank 1: %d SMs, left over: %u SMs  ok\n", rk[0].nSms, rk[1].nSms,
              leftover.sm.smCount);
  cudaStream_t s0 = (cudaStream_t)rk[0].s, s1 = (cudaStream_t)rk[1].s;

  // 2 and 3. SM confinement, with memory from the primary context.
  int grid = 4 * prop.multiProcessorCount;
  unsigned* sms;
  RT(cudaMalloc(&sms, 2 * grid * sizeof(unsigned)));
  recordSm<<<grid, 64, 0, s0>>>(sms);
  RT(cudaGetLastError());
  recordSm<<<grid, 64, 0, s1>>>(sms + grid);
  RT(cudaGetLastError());
  RT(cudaDeviceSynchronize());
  std::vector<unsigned> h(2 * grid);
  RT(cudaMemcpy(h.data(), sms, h.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::vector<int> owner(1024, -1);
  bool disjoint = true;
  int used[2] = {0, 0};
  for (int r = 0; r < 2; ++r)
    for (int b = 0; b < grid; ++b) {
      unsigned sm = h[r * grid + b];
      if (owner[sm] == -1) { owner[sm] = r; ++used[r]; }
      else if (owner[sm] != r) disjoint = false;
    }
  std::printf("2. SMs used: rank 0 %d (of %d), rank 1 %d (of %d), sets disjoint: %s  %s\n", used[0], rk[0].nSms,
              used[1], rk[1].nSms, disjoint ? "yes" : "NO",
              disjoint && used[0] <= rk[0].nSms && used[1] <= rk[1].nSms ? "ok" : "FAIL");
  std::printf("3. cudaMalloc memory from the primary context used by both green contexts  ok\n");

  // 4. Event across green contexts.
  {
    cudaEvent_t ev;
    RT(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    RT(cudaMemsetAsync(sms, 0x5a, sizeof(unsigned), s0));
    RT(cudaEventRecord(ev, s0));
    RT(cudaStreamWaitEvent(s1, ev, 0));
    unsigned v = 0;
    RT(cudaMemcpyAsync(&v, sms, sizeof(unsigned), cudaMemcpyDeviceToHost, s1));
    RT(cudaStreamSynchronize(s1));
    std::printf("4. event recorded on rank 0's stream, waited on by rank 1's: %s\n",
                v == 0x5a5a5a5au ? "ok" : "FAIL");
    RT(cudaEventDestroy(ev));
  }

  // 5. Both ranks run at once even when rank 0 fills every SM it can reach.
  {
    int threads = 1024, perSm = 0;
    RT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, fillAndWait, threads, 0));
    int fill = perSm * prop.multiProcessorCount;           // enough for the whole GPU
    int *go, *to;
    RT(cudaMalloc(&go, sizeof(int)));
    RT(cudaMalloc(&to, sizeof(int)));
    int khz = 0;
    RT(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    long long cycles = (long long)khz * 1000ll * 2;   // ~2 s
    double ms;
    int fitGrid = perSm * rk[0].nSms;                       // exactly rank 0's SMs
    cudaStream_t a, b;
    RT(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    // Load both kernels before any spinning: with lazy loading (the default), the
    // first launch of a kernel loads its module, which waits for the GPU and so
    // deadlocks behind a kernel that is spinning on it.
    RT(cudaMemset(go, 1, sizeof(int)));
    for (cudaStream_t s : {s0, s1, a, b}) { fillAndWait<<<1, 32, 0, s>>>(go, to, 0); setFlag<<<1, 1, 0, s>>>(go); }
    RT(cudaGetLastError());
    RT(cudaDeviceSynchronize());
    std::printf("5. rank 0 spins until rank 1, launched after it, sets a flag (each case run twice)\n");
    for (int rep = 0; rep < 2; ++rep) {
      bool g = check5(s0, s1, fitGrid, threads, go, to, cycles, &ms);
      std::printf("   green contexts, rank 0 grid %d x %d (fills its own SMs): rank 1 ran: %s (%.1f ms)  %s\n",
                  fitGrid, threads, g ? "yes" : "no", ms, g ? "ok" : "FAIL");
      bool g2 = check5(s0, s1, fill, threads, go, to, cycles, &ms);
      std::printf("   green contexts, rank 0 grid %d x %d (more CTAs than its SMs hold): rank 1 ran: %s (%.1f ms)\n",
                  fill, threads, g2 ? "yes" : "no", ms);
      bool c = check5(a, b, fill, threads, go, to, cycles, &ms);
      std::printf("   ordinary streams (control), rank 0 grid %d x %d (fills the GPU): %s (%.1f ms)\n", fill, threads,
                  c ? "rank 1 got SMs anyway" : "rank 1 never got an SM, rank 0 timed out", ms);
    }
    RT(cudaStreamDestroy(a));
    RT(cudaStreamDestroy(b));
    RT(cudaFree(go));
    RT(cudaFree(to));
  }

  // 6. Ping-pong, one launch per rank per iteration from each rank's thread.
  {
    unsigned long long* turn;
    int* to;
    RT(cudaMalloc(&turn, sizeof(*turn)));
    RT(cudaMalloc(&to, sizeof(int)));
    RT(cudaMemset(turn, 0, sizeof(*turn)));
    RT(cudaMemset(to, 0, sizeof(int)));
    RT(cudaDeviceSynchronize());
    auto body = [&](int r, int n, unsigned long long base) {
      cudaStream_t s = r == 0 ? s0 : s1;
      for (int i = 0; i < n; ++i) pingPong<<<1, 32, 0, s>>>(turn, r, base + i, to);
      RT(cudaStreamSynchronize(s));
    };
    int warm = 100;
    { std::thread t0(body, 0, warm, 0ull), t1(body, 1, warm, 0ull); t0.join(); t1.join(); }
    auto t = std::chrono::steady_clock::now();
    { std::thread t0(body, 0, iters, (unsigned long long)warm), t1(body, 1, iters, (unsigned long long)warm);
      t0.join(); t1.join(); }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / iters;
    int tov = 0;
    unsigned long long last = 0;
    RT(cudaMemcpy(&tov, to, sizeof(int), cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(&last, turn, sizeof(last), cudaMemcpyDeviceToHost));
    bool okp = tov == 0 && last == 2ull * (warm + iters);
    std::printf("6. ping-pong, %d iterations, each rank launching from its own thread: %.2f us per iteration  %s\n",
                iters, us, okp ? "ok" : "FAIL");
    RT(cudaFree(turn));
    RT(cudaFree(to));
  }

  for (int r = 0; r < 2; ++r) { CU(cuStreamDestroy(rk[r].s)); CU(cuGreenCtxDestroy(rk[r].g)); }
  RT(cudaFree(sms));
  std::printf("done\n");
  return 0;
}

// Two ranks on one GPU, in each of the ways smccl could run them:
//
//   coop   1 process, one cooperative kernel for both ranks (blockIdx.y =
//          rank), launched on rank 0's stream from rank 0's thread after rank 1's
//          ready event, as smccl's default launch
//   rank   each rank launches its own kernel from its own thread, as smccl's
//          green mode (and NCCL): record an event on the rank's stream, the
//          kernel stream waits for it, launch, record an event on the kernel
//          stream, the rank's stream waits for it
//
// with the ranks as 2 threads of 1 process or 2 processes (MPS: start
// nvidia-cuda-mps-control first; tests/rank_modes_test.sh does), on the whole
// GPU or each on a green context of its own set of SMs (set r of the same split,
// made in each rank's process). Under MPS, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
// limits a client's SMs.
//
//   nvcc -std=c++17 -O2 -arch=native tests/rank_modes_probe.cu -lcuda -o build/rank_modes_probe
//   build/rank_modes_probe iters procs(1|2) sms(none|green) launch(coop|rank)
//
// The collective is a proxy for smccl's 8-byte all_reduce on 2 ranks, Ring, LL,
// 8 channels: one CTA per channel (dynamic shared memory over half an SM, so
// one CTA per SM), and per channel two LL exchanges with the peer (16-byte lines
// of data and flags), as the 2-rank ring's reduce-scatter and all-gather step.
// It is not smccl's kernel or its NCCL API layer.
//
// Reports, over the timed calls of both ranks, the time of one call from issue
// to the end of the rank's stream synchronize (the ranks start each call
// together, after a host barrier): min, max, median, avg, sd. Also the SMs each
// rank can use (a wide kernel of 4 CTAs per SM on the rank's kernel stream) and
// the SMs the all_reduce CTAs of the two ranks ran on.
//
// Device memory (LL lines, data, SM records) belongs to rank 0 and is shared
// with a rank 1 process through CUDA IPC; host data in a shared host page.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
  std::printf("rank %d FAIL %s: %s (line %d)\n", rank, #x, s_ ? s_ : "?", __LINE__); std::fflush(stdout); std::_Exit(1); } } while (0)
#define RT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::printf("rank %d FAIL %s: %s (line %d)\n", rank, #x, cudaGetErrorString(e_), __LINE__); std::fflush(stdout); std::_Exit(1); } } while (0)

constexpr int kCh = 8;          // channels
constexpr int kWarm = 50;
constexpr int kMaxIters = 5000;
constexpr int kMaxCalls = kWarm + kMaxIters;
constexpr int kMaxSm = 1024;

__device__ unsigned long long globalNs() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ uint4 ldVolatile(uint4 const* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ void stVolatile(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

struct Dev {
  int timedOut;
  int go, fillTimedOut;        // fill test
  float in[2][2], out[2][2];   // 8 bytes (2 floats) per rank
  uint4 ll[2][kCh][2];         // LL lines received by [rank][channel][step]
  unsigned short sm[kMaxCalls][2][kCh];
  unsigned long long gStart[kMaxCalls][2], gEnd[kMaxCalls][2];  // %globaltimer: first CTA in, last CTA out
};

// rankArg < 0: cooperative launch for both ranks, rank = blockIdx.y.
__global__ void allReduce8(Dev* d, int rankArg, unsigned call) {
  extern __shared__ char smem[];  // unused: only to keep one CTA per SM
  (void)smem;
  int const rank = rankArg < 0 ? blockIdx.y : rankArg, peer = 1 - rank, c = blockIdx.x;
  if (threadIdx.x != 0) return;
  atomicMin(&d->gStart[call][rank], globalNs());
  d->sm[call][rank][c] = (unsigned short)smid();
  if (d->timedOut) return;
  float a0 = d->in[rank][0], a1 = d->in[rank][1];
  for (int s = 0; s < 2; s++) {
    unsigned const flag = 2 * (call + 1) + s;  // never 0, never repeated
    stVolatile(&d->ll[peer][c][s], make_uint4(__float_as_uint(a0), flag, __float_as_uint(a1), flag));
    uint4 r;
    unsigned long long t0 = globalNs();
    do {
      r = ldVolatile(&d->ll[rank][c][s]);
      if (globalNs() - t0 > 2000000000ull) { atomicExch(&d->timedOut, 1); return; }
    } while (r.y != flag || r.w != flag);
    float b0 = __uint_as_float(r.x), b1 = __uint_as_float(r.z);
    if (s == 0) { a0 += b0; a1 += b1; }   // reduce
    else { a0 = b0; a1 = b1; }            // the peer's reduced copy
  }
  d->out[rank][0] = a0;
  d->out[rank][1] = a1;
  __threadfence();
  atomicMax(&d->gEnd[call][rank], globalNs());
}

// Fill test: rank 0 holds every SM it can use with one CTA each (dynamic shared
// memory over half an SM), spinning until rank 1's setGo runs, which needs an
// SM of its own; or gives up after 1 s.
__global__ void fillSpin(Dev* d) {
  extern __shared__ char smem[];
  (void)smem;
  if (threadIdx.x != 0) return;
  unsigned long long t0 = globalNs();
  while (!*(volatile int*)&d->go)
    if (globalNs() - t0 > 1000000000ull) { atomicExch(&d->fillTimedOut, 1); return; }
}
__global__ void setGo(Dev* d) {
  extern __shared__ char smem[];
  (void)smem;
  atomicExch(&d->go, 1);
  __threadfence_system();
}

// Every CTA stays 20 us, so that the CTAs spread over every SM the rank may use.
__global__ void recordSm(unsigned char* used) {
  if (threadIdx.x == 0) {
    used[smid()] = 1;
    unsigned long long t0 = globalNs();
    while (globalNs() - t0 < 20000) {}
  }
}

// Host data shared by the ranks (a MAP_SHARED page, so also across fork).
struct Host {
  std::atomic<int> arrived, gen;
  std::atomic<int> readySeq, launchedSeq;  // coop: rank 1 recorded ready / rank 0 launched
  std::atomic<int> filled;                 // fill test: rank 0's CTAs are resident
  double goMs;                             // fill test: rank 1's setGo, launch to completion
  cudaEvent_t ready1, done0;               // coop (1 process only)
  cudaIpcMemHandle_t handle;
  Dev* dev;
  unsigned char sm[2][kMaxSm];
  int nSms[2];
  double lat[2][kMaxIters];
  double issue[2][kMaxIters];  // host: start of the call to the end of its launch calls (before the synchronize)
};

static void barrier(Host* h) {
  int g = h->gen.load();
  if (h->arrived.fetch_add(1) == 1) {
    h->arrived.store(0);
    h->gen.fetch_add(1);
  } else {
    while (h->gen.load() == g) {}
  }
}

static void runRank(int rank, int procs, bool green, bool coop, int iters, Host* h) {
  RT(cudaSetDevice(0));
  RT(cudaFree(nullptr));
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));
  int devSms = 0, smemPerSm = 0, optin = 0;
  RT(cudaDeviceGetAttribute(&devSms, cudaDevAttrMultiProcessorCount, 0));
  RT(cudaDeviceGetAttribute(&smemPerSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
  RT(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  int const smem = getenv("PROBE_SMEM0") ? 0 : std::min(optin, smemPerSm / 2 + 1024);
  RT(cudaFuncSetAttribute(allReduce8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  RT(cudaFuncSetAttribute(fillSpin, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  RT(cudaFuncSetAttribute(setGo, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));

  cudaStream_t user, kern;  // the rank's own stream; the stream its kernels go on
  RT(cudaStreamCreateWithFlags(&user, cudaStreamNonBlocking));
  cudaEvent_t ready, done;
  RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  RT(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  if (green) {
    CUdevResource all;
    CU(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
    unsigned step = all.sm.minSmPartitionSize ? all.sm.minSmPartitionSize : 8;
    unsigned per = all.sm.smCount / 2 / step * step, got = 0;
    CUdevResource sets[2];
    for (; per >= step; per -= step) {
      got = 2;
      CU(cuDevSmResourceSplitByCount(sets, &got, &all, nullptr, 0, per));
      if (got == 2) break;
    }
    if (got < 2) { std::printf("rank %d FAIL: cannot split %u SMs in 2\n", rank, all.sm.smCount); std::_Exit(1); }
    CUdevResourceDesc desc;
    CU(cuDevResourceGenerateDesc(&desc, &sets[rank], 1));
    CUgreenCtx g;
    CU(cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream s;
    CU(cuGreenCtxStreamCreate(&s, g, CU_STREAM_NON_BLOCKING, 0));
    kern = (cudaStream_t)s;
    // Set the kernel's attribute in the green context too (as smccl does), before any kernel spins.
    CUcontext gctx, prev;
    CU(cuCtxFromGreenCtx(&gctx, g));
    CU(cuCtxGetCurrent(&prev));
    CU(cuCtxSetCurrent(gctx));
    RT(cudaFuncSetAttribute(allReduce8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  RT(cudaFuncSetAttribute(fillSpin, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  RT(cudaFuncSetAttribute(setGo, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CU(cuCtxSetCurrent(prev));
  } else if (coop) {
    kern = user;
  } else {
    RT(cudaStreamCreateWithFlags(&kern, cudaStreamNonBlocking));
  }
  if (coop) {
    if (rank == 0) h->done0 = done; else h->ready1 = ready;
  }

  // SMs this rank's kernels can use.
  unsigned char* used;
  RT(cudaMalloc(&used, kMaxSm));
  RT(cudaMemset(used, 0, kMaxSm));
  recordSm<<<4 * devSms, 32, 0, kern>>>(used);
  RT(cudaGetLastError());
  RT(cudaMemcpyAsync(h->sm[rank], used, kMaxSm, cudaMemcpyDeviceToHost, kern));
  RT(cudaStreamSynchronize(kern));
  RT(cudaFree(used));
  int n = 0;
  for (int i = 0; i < kMaxSm; i++) n += h->sm[rank][i];
  h->nSms[rank] = n;

  Dev* d = nullptr;
  if (rank == 0) {
    RT(cudaMalloc(&d, sizeof(Dev)));
    RT(cudaMemset(d, 0, sizeof(Dev)));
    RT(cudaMemset(d->gStart, 0xff, sizeof(d->gStart)));
    float in[2][2] = {{1, 10}, {2, 20}};
    RT(cudaMemcpy(d->in, in, sizeof in, cudaMemcpyHostToDevice));
    h->dev = d;
    if (procs == 2) RT(cudaIpcGetMemHandle(&h->handle, d));
  }
  barrier(h);
  if (rank == 1) {
    if (procs == 2) RT(cudaIpcOpenMemHandle((void**)&d, h->handle, cudaIpcMemLazyEnablePeerAccess));
    else d = h->dev;
  }

  // Fill test, on each rank's kernel stream.
  if (rank == 0) {
    fillSpin<<<h->nSms[0], 32, smem, kern>>>(d);
    RT(cudaGetLastError());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let its CTAs take their SMs
    h->filled.store(1);
    RT(cudaStreamSynchronize(kern));
  } else {
    while (!h->filled.load()) {}
    auto t = std::chrono::steady_clock::now();
    setGo<<<1, 32, smem, kern>>>(d);
    RT(cudaGetLastError());
    RT(cudaStreamSynchronize(kern));
    h->goMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  }
  barrier(h);

  std::chrono::steady_clock::time_point tIssued;
  auto one = [&](unsigned call) {
    if (coop) {
      if (rank == 1) {
        RT(cudaEventRecord(ready, user));
        h->readySeq.store(call + 1);
        while (h->launchedSeq.load() != (int)call + 1) {}
        RT(cudaStreamWaitEvent(user, h->done0, 0));
      } else {
        while (h->readySeq.load() != (int)call + 1) {}
        RT(cudaStreamWaitEvent(user, h->ready1, 0));
        int rArg = -1;
        void* args[] = {&d, &rArg, &call};
        RT(cudaLaunchCooperativeKernel((void*)allReduce8, dim3(kCh, 2), dim3(32), args, smem, user));
        RT(cudaEventRecord(done, user));
        h->launchedSeq.store(call + 1);
      }
    } else {
      RT(cudaEventRecord(ready, user));
      RT(cudaStreamWaitEvent(kern, ready, 0));
      allReduce8<<<kCh, 32, smem, kern>>>(d, rank, call);
      RT(cudaGetLastError());
      RT(cudaEventRecord(done, kern));
      RT(cudaStreamWaitEvent(user, done, 0));
    }
    tIssued = std::chrono::steady_clock::now();
    RT(cudaStreamSynchronize(user));
  };
  for (int i = 0; i < kWarm; i++) { barrier(h); one(i); }
  for (int i = 0; i < iters; i++) {
    barrier(h);
    auto t = std::chrono::steady_clock::now();
    one(kWarm + i);
    h->lat[rank][i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    h->issue[rank][i] = std::chrono::duration<double, std::micro>(tIssued - t).count();
  }
  barrier(h);

  if (rank == 0) {
    Dev* hd = new Dev;
    RT(cudaMemcpy(hd, d, sizeof(Dev), cudaMemcpyDeviceToHost));
    bool ok = !hd->timedOut;
    for (int r = 0; r < 2; r++) ok = ok && hd->out[r][0] == 3 && hd->out[r][1] == 30;
    // all_reduce CTAs: SMs per rank over all timed calls, and SMs that ran both ranks in one call.
    std::vector<char> u0(kMaxSm), u1(kMaxSm);
    int sameCall = 0;
    for (int i = kWarm; i < kWarm + iters; i++) {
      bool both = false;
      for (int a = 0; a < kCh; a++) {
        u0[hd->sm[i][0][a]] = 1;
        u1[hd->sm[i][1][a]] = 1;
        for (int b = 0; b < kCh; b++) both = both || hd->sm[i][0][a] == hd->sm[i][1][b];
      }
      sameCall += both;
    }
    int n0 = 0, n1 = 0, nb = 0, wide = 0;
    for (int i = 0; i < kMaxSm; i++) {
      n0 += u0[i]; n1 += u1[i]; nb += u0[i] && u1[i];
      wide += h->sm[0][i] && h->sm[1][i];
    }
    std::vector<double> v;
    for (int r = 0; r < 2; r++) v.insert(v.end(), h->lat[r], h->lat[r] + iters);
    std::sort(v.begin(), v.end());
    double sum = 0, sq = 0;
    for (double x : v) sum += x;
    double avg = sum / v.size();
    for (double x : v) sq += (x - avg) * (x - avg);
    double med = v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
    if (char const* lf = getenv("PROBE_LAT_FILE")) {  // append every timed call, for pooling over runs
      if (FILE* fp = std::fopen(lf, "a")) {
        for (double x : v) std::fprintf(fp, "%.3f\n", x);
        std::fclose(fp);
      }
    }
    char const* pct = getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE");
    std::string setup = std::string(procs == 2 ? "2 processes" : "1 process") + ", " +
                        (coop ? "cooperative kernel" : green ? "green contexts" : "whole GPU") +
                        (pct ? std::string(", MPS limit ") + pct + "%" : "");
    std::printf("%-44s min %7.2f  max %8.2f  median %6.2f  avg %6.2f  sd %6.2f us | SMs per rank %d / %d, same SM ids %d"
                " | rank 1 ran while rank 0 held all its SMs: %s (%.2f ms)"
                " | all_reduce CTAs: SM ids %d / %d, in both %d, calls with an SM id in both ranks %d of %d  %s\n",
                setup.c_str(), v.front(), v.back(), med, avg, std::sqrt(sq / (v.size() - 1)), h->nSms[0], h->nSms[1],
                wide, hd->fillTimedOut ? "no" : "yes", h->goMs, n0, n1, nb, sameCall, iters,
                ok ? "ok" : (hd->timedOut ? "TIMED OUT (a CTA waited 2 s for its peer)" : "FAIL (wrong result)"));
    // Breakdown, medians over both ranks' timed calls (GPU times from %globaltimer).
    auto med2 = [](std::vector<double> x) {
      std::sort(x.begin(), x.end());
      return x.size() % 2 ? x[x.size() / 2] : (x[x.size() / 2 - 1] + x[x.size() / 2]) / 2;
    };
    std::vector<double> iss, wait, own, skew, xchg, rest;
    for (int i = 0; i < iters; i++) {
      int c = kWarm + i;
      double s0 = hd->gStart[c][0], s1 = hd->gStart[c][1], e0 = hd->gEnd[c][0], e1 = hd->gEnd[c][1];
      skew.push_back(std::fabs(s0 - s1) / 1e3);
      xchg.push_back((std::max(e0, e1) - std::max(s0, s1)) / 1e3);
      for (int r = 0; r < 2; r++) {
        double sp = (r ? e1 - s1 : e0 - s0) / 1e3;
        iss.push_back(h->issue[r][i]);
        wait.push_back(h->lat[r][i] - h->issue[r][i]);
        own.push_back(sp);
        rest.push_back(h->lat[r][i] - h->issue[r][i] - sp);
      }
    }
    std::printf("  breakdown (medians, us): call %.2f = launch calls %.2f + synchronize %.2f;"
                " synchronize = rank's kernel %.2f + launch and wake-up latency %.2f;"
                " kernels: start skew between ranks %.2f, both started to both done %.2f\n",
                med, med2(iss), med2(wait), med2(own), med2(rest), med2(skew), med2(xchg));
    std::fflush(stdout);
    delete hd;
    barrier(h);
  } else {
    barrier(h);
    if (procs == 2) RT(cudaIpcCloseMemHandle(d));
  }
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::printf("usage: %s iters procs(1|2) sms(none|green) launch(coop|rank)\n", argv[0]);
    return 2;
  }
  int iters = std::min(std::atoi(argv[1]), kMaxIters), procs = std::atoi(argv[2]);
  bool green = std::string(argv[3]) == "green", coop = std::string(argv[4]) == "coop";
  if (coop && (procs != 1 || green)) { std::printf("coop needs procs=1 and sms=none\n"); return 2; }
  // Load every kernel at context creation: a lazy first launch can wait behind a kernel spinning on it.
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  auto* h = (Host*)mmap(nullptr, sizeof(Host), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  std::memset((void*)h, 0, sizeof(Host));
  if (procs == 2) {
    pid_t pid = fork();
    if (pid == 0) { runRank(1, procs, green, coop, iters, h); std::_Exit(0); }
    runRank(0, procs, green, coop, iters, h);
    int status = 0;
    waitpid(pid, &status, 0);
  } else {
    std::thread t1(runRank, 1, procs, green, coop, iters, h);
    runRank(0, procs, green, coop, iters, h);
    t1.join();
  }
  return 0;
}

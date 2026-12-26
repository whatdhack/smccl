// Launcher for NCCL application code on smccl, in the role of torchrun or
// mpirun: runs nRanks copies of the application's main() as threads of one
// process, one thread per rank, against the NCCL API in nccl_api.cu; with
// SMCCL_PROCS=1, as processes, one per rank: the launcher runs itself again
// for each rank (fork and exec, so that profilers follow the ranks), with
// SMCCL_LAUNCH_RANK=r.
//
// Build the application with its main renamed, and link this file:
//   nvcc -Dmain=ncclAppMain -c app.cu
//   nvcc app.o launcher.o -lsmccl_nccl -lsmccl -cudart shared
// Run:
//   ./app --ranks 16 --local-ranks 8 [-- app arguments]
//
// Each thread (or process) sees the environment a launcher gives one process:
//   RANK, LOCAL_RANK           per thread (getenv is overridden below)
//   WORLD_SIZE, LOCAL_WORLD_SIZE, NCCL_COMM_ID   process-wide
// All ranks share the one GPU: cudaSetDevice(d) selects device 0 for any d.
//
// Optional CPU sets, one per rank, in the role of taskset/numactl per process:
//   SMCCL_RANK_CPUS="0-3;4-7"   rank r runs on the r-th list (cyclically)
// Each rank thread is named "smccl rank <r>", which profilers show.
//
// CUDA_MODULE_LOADING defaults to EAGER in every mode: with lazy loading, a
// kernel's first launch waits behind running kernels, which may be spinning on
// a peer rank whose thread is the one waiting (a device API kernel in an LSA
// barrier deadlocked so in thread mode).
// With SMCCL_GREEN_CTX=1 (each rank in its own green context, nccl_api.cu),
// CUDA_DEVICE_MAX_CONNECTIONS defaults to 32
// (from 8), so that streams rarely share a hardware queue: a rank's kernel
// queued behind work that waits for a spinning peer kernel never starts.
//
// SMCCL_PROCS=1 (each rank a process of its own) needs an MPS daemon on the
// GPU, or the processes take turns on it. If a rank fails, the launcher stops the others. NCCL_COMM_ID
// defaults to one of this run's own, since it names the ranks' shared memory;
// once the ranks have exited, the launcher removes any of it they left behind
// (a rank killed during communicator setup).

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <dirent.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// The application's main, renamed: either form (weak, so one of them may be missing).
int ncclAppMain(void) __attribute__((weak));
int ncclAppMain(int, char**) __attribute__((weak));

namespace {
int appArgc = 0;
char** appArgv = nullptr;

int runApp() {
  if (static_cast<int (*)(int, char**)>(ncclAppMain)) return ncclAppMain(appArgc, appArgv);
  if (static_cast<int (*)(void)>(ncclAppMain)) return ncclAppMain();
  fprintf(stderr, "launcher: the application has no main (build it with -Dmain=ncclAppMain)\n");
  return 1;
}
}  // namespace

extern char** environ;

namespace {
thread_local bool isRank = false;
thread_local char rankStr[16], localRankStr[16];
}  // namespace

// Per-thread RANK and LOCAL_RANK; everything else from the process
// environment. Reads environ directly instead of calling the C library's
// getenv, which this definition replaces.
extern "C" char* getenv(const char* name) noexcept {
  if (isRank) {
    if (strcmp(name, "RANK") == 0) return rankStr;
    if (strcmp(name, "LOCAL_RANK") == 0) return localRankStr;
  }
  size_t n = strlen(name);
  for (char** e = environ; e && *e; e++)
    if (strncmp(*e, name, n) == 0 && (*e)[n] == '=') return *e + n + 1;
  return nullptr;
}

// Every rank runs on device 0.
extern "C" cudaError_t cudaSetDevice(int) {
  using Fn = cudaError_t (*)(int);
  static Fn real = (Fn)dlsym(RTLD_NEXT, "cudaSetDevice");
  return real(0);
}

// CUDA calls that can wait for work of every stream in the process, holding a driver lock that a
// launch needs. With green contexts in one process they must not start while the parts of one
// collective or point-to-point set are being launched (LaunchGate in nccl_api.cu): a part already
// launched waits for one that the lock holds back. smcclBlockingCall waits for such a set, and a set for
// the calls in progress; it does nothing in the other modes.
extern "C" void smcclBlockingCall(int enter) __attribute__((weak));

namespace {
struct BlockingCall {
  BlockingCall() { if (smcclBlockingCall) smcclBlockingCall(1); }
  ~BlockingCall() { if (smcclBlockingCall) smcclBlockingCall(0); }
};
}  // namespace

#define SMCCL_BLOCKING(name, params, args)                  \
  extern "C" cudaError_t name params {                      \
    using Fn = cudaError_t(*) params;                       \
    static Fn real = (Fn)dlsym(RTLD_NEXT, #name);           \
    BlockingCall guard;                                     \
    return real args;                                       \
  }
SMCCL_BLOCKING(cudaMalloc, (void** p, size_t n), (p, n))
SMCCL_BLOCKING(cudaFree, (void* p), (p))
SMCCL_BLOCKING(cudaMallocHost, (void** p, size_t n), (p, n))
SMCCL_BLOCKING(cudaHostAlloc, (void** p, size_t n, unsigned int f), (p, n, f))
SMCCL_BLOCKING(cudaFreeHost, (void* p), (p))
SMCCL_BLOCKING(cudaMemcpy, (void* d, void const* s, size_t n, enum cudaMemcpyKind k), (d, s, n, k))
SMCCL_BLOCKING(cudaMemcpyAsync, (void* d, void const* s, size_t n, enum cudaMemcpyKind k, cudaStream_t st),
               (d, s, n, k, st))
SMCCL_BLOCKING(cudaMemset, (void* p, int v, size_t n), (p, v, n))
SMCCL_BLOCKING(cudaStreamDestroy, (cudaStream_t s), (s))

namespace {

void usage(char const* prog) {
  fprintf(stderr,
          "usage: %s --ranks N [--local-ranks L] [-- APP_ARGS...]\n"
          "  runs N ranks of the application as threads on smccl; L ranks per node (default N);\n"
          "  arguments after -- go to the application\n"
          "  environment: SMCCL_NCHANNELS, NCCL_ALGO (Ring, Tree, PAT), NCCL_PROTO (Simple, LL, LL128),\n"
          "               SMCCL_RANK_CPUS (\"0-3;4-7\": CPU set per rank)\n"
          "               SMCCL_GREEN_CTX=1 (each rank launches its own kernel on its own set of SMs)\n"
          "               SMCCL_PROCS=1 (each rank a process of its own; run under MPS)\n",
          prog);
  exit(2);
}

// "0-3,8" -> {0,1,2,3,8}; false if malformed.
bool parseCpuList(std::string const& s, cpu_set_t* set) {
  CPU_ZERO(set);
  size_t i = 0;
  while (i < s.size()) {
    size_t end = s.find(',', i);
    if (end == std::string::npos) end = s.size();
    std::string item = s.substr(i, end - i);
    char* rest;
    long a = strtol(item.c_str(), &rest, 10), b = a;
    if (rest == item.c_str()) return false;
    if (*rest == '-') b = strtol(rest + 1, &rest, 10);
    if (*rest != '\0' || a < 0 || b < a || b >= CPU_SETSIZE) return false;
    for (long c = a; c <= b; c++) CPU_SET(c, set);
    i = end + 1;
  }
  return CPU_COUNT(set) > 0;
}

std::string cpuListString(cpu_set_t const* set) {
  std::string out;
  for (int c = 0; c < CPU_SETSIZE; c++) {
    if (!CPU_ISSET(c, set)) continue;
    int e = c;
    while (e + 1 < CPU_SETSIZE && CPU_ISSET(e + 1, set)) e++;
    if (!out.empty()) out += ",";
    out += e == c ? std::to_string(c) : std::to_string(c) + "-" + std::to_string(e);
    c = e;
  }
  return out;
}

// SMCCL_RANK_CPUS: semicolon-separated CPU lists; rank r takes list r mod count.
std::vector<cpu_set_t> rankCpuSets() {
  std::vector<cpu_set_t> sets;
  char const* env = getenv("SMCCL_RANK_CPUS");
  if (!env || !*env) return sets;
  std::string s = env;
  size_t i = 0;
  while (i <= s.size()) {
    size_t end = s.find(';', i);
    if (end == std::string::npos) end = s.size();
    cpu_set_t set;
    if (!parseCpuList(s.substr(i, end - i), &set)) {
      fprintf(stderr, "SMCCL_RANK_CPUS: bad CPU list \"%s\"\n", s.substr(i, end - i).c_str());
      exit(2);
    }
    sets.push_back(set);
    i = end + 1;
  }
  return sets;
}

// Name the thread and, if a CPU set is given, restrict it to that set.
void setupRankThread(int r, cpu_set_t const* set) {
  char name[16];
  snprintf(name, sizeof(name), "smccl rank %d", r);
  pthread_setname_np(pthread_self(), name);
  if (!set) return;
  int e = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), set);
  if (e != 0) {
    fprintf(stderr, "smccl: rank %d: pthread_setaffinity_np(%s): %s\n", r, cpuListString(set).c_str(), strerror(e));
    exit(1);
  }
  cpu_set_t got;
  pthread_getaffinity_np(pthread_self(), sizeof(got), &got);
  fprintf(stderr, "smccl: rank %d on cpus %s (now on cpu %d)\n", r, cpuListString(&got).c_str(), sched_getcpu());
}

// SMCCL_PROCS: remove /dev/shm/smccl_<hash>* of this run's NCCL_COMM_ID
// (named as in nccl_api.cu procName: FNV-1a of the unique id's bytes).
void removeShm(char const* commId) {
  char id[128] = {};
  strncpy(id, commId ? commId : "", sizeof(id) - 1);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < sizeof(id); i++) h = (h ^ (unsigned char)id[i]) * 1099511628211ull;
  char prefix[48];
  snprintf(prefix, sizeof(prefix), "smccl_%016llx", (unsigned long long)h);
  DIR* d = opendir("/dev/shm");
  if (!d) return;
  while (dirent* e = readdir(d))
    if (strncmp(e->d_name, prefix, strlen(prefix)) == 0) shm_unlink(("/" + std::string(e->d_name)).c_str());
  closedir(d);
}

}  // namespace

int main(int argc, char** argv) {
  appArgc = argc;
  appArgv = argv;
  int nRanks = 0, localRanks = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--ranks") == 0 && i + 1 < argc) nRanks = atoi(argv[++i]);
    else if (strcmp(argv[i], "--local-ranks") == 0 && i + 1 < argc) localRanks = atoi(argv[++i]);
    else if (strcmp(argv[i], "--") == 0) {  // the rest is the application's: argv[0] plus argv[i+1..]
      // A copy: argv itself is re-executed unchanged for each rank's process (SMCCL_PROCS).
      static std::vector<char*> args;
      args.assign(1, argv[0]);
      args.insert(args.end(), argv + i + 1, argv + argc);
      args.push_back(nullptr);
      appArgc = (int)args.size() - 1;
      appArgv = args.data();
      break;
    } else usage(argv[0]);
  }
  if (localRanks == 0) localRanks = nRanks;
  if (nRanks < 1 || localRanks < 1 || nRanks % localRanks != 0) usage(argv[0]);

  setenv("WORLD_SIZE", std::to_string(nRanks).c_str(), 1);
  setenv("LOCAL_WORLD_SIZE", std::to_string(localRanks).c_str(), 1);
  auto on = [](char const* name) {
    char const* v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
  };
  bool const procs = on("SMCCL_PROCS");
  // Keep the caller's, if set.
  setenv("NCCL_COMM_ID", procs ? ("smccl:" + std::to_string(getpid())).c_str() : "smccl:0", 0);
  setenv("CUDA_MODULE_LOADING", "EAGER", 0);  // every mode (see the top of the file); before any CUDA call
  // Not with SMCCL_PROCS: each process has its own hardware queues, and with
  // 32 per process a few MPS clients exhaust the MPS server (CUDA calls fail
  // with out of memory, or a client never connects).
  if (on("SMCCL_GREEN_CTX") && !procs) setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);

  std::vector<cpu_set_t> cpuSets = rankCpuSets();
  if (char const* lr = getenv("SMCCL_LAUNCH_RANK")) {  // SMCCL_PROCS: one rank's process
    int r = atoi(lr);
    setupRankThread(r, cpuSets.empty() ? nullptr : &cpuSets[r % cpuSets.size()]);
    snprintf(rankStr, sizeof(rankStr), "%d", r);
    snprintf(localRankStr, sizeof(localRankStr), "%d", r % localRanks);
    isRank = true;
    return runApp();
  }
  if (procs) {
    char const* pipe = getenv("CUDA_MPS_PIPE_DIRECTORY");
    std::string control = std::string(pipe && *pipe ? pipe : "/tmp/nvidia-mps") + "/control";
    struct stat st;
    if (stat(control.c_str(), &st) != 0)
      fprintf(stderr, "smccl: SMCCL_PROCS=1 but no MPS daemon at %s: the ranks' processes will take turns on the GPU\n",
              control.c_str());
    fflush(nullptr);
    std::vector<pid_t> pids(nRanks, -1);
    for (int r = 0; r < nRanks; r++) {
      pid_t pid = fork();
      if (pid < 0) {
        perror("fork");
        for (int i = 0; i < r; i++) kill(pids[i], SIGTERM);
        return 1;
      }
      if (pid == 0) {
        setenv("SMCCL_LAUNCH_RANK", std::to_string(r).c_str(), 1);
        execv("/proc/self/exe", argv);
        perror("execv /proc/self/exe");
        _exit(127);
      }
      pids[r] = pid;
    }
    // A failed rank leaves its peers waiting for it: stop them.
    int failed = 0, left = nRanks;
    while (left > 0) {
      int status;
      pid_t pid = wait(&status);
      if (pid < 0) break;
      left--;
      int r = int(std::find(pids.begin(), pids.end(), pid) - pids.begin());
      if (r == nRanks) continue;
      pids[r] = -1;
      if (WIFEXITED(status) && WEXITSTATUS(status) == 0) continue;
      failed++;
      if (WIFSIGNALED(status)) fprintf(stderr, "smccl: rank %d killed by signal %d\n", r, WTERMSIG(status));
      else fprintf(stderr, "smccl: rank %d exited with %d\n", r, WEXITSTATUS(status));
      for (pid_t q : pids)
        if (q > 0) kill(q, SIGTERM);
    }
    removeShm(getenv("NCCL_COMM_ID"));
    if (failed) fprintf(stderr, "%d of %d ranks failed\n", failed, nRanks);
    return failed ? 1 : 0;
  }
  std::vector<int> results(nRanks, 0);
  std::vector<std::thread> threads;
  for (int r = 0; r < nRanks; r++)
    threads.emplace_back([r, localRanks, &results, &cpuSets] {
      setupRankThread(r, cpuSets.empty() ? nullptr : &cpuSets[r % cpuSets.size()]);
      snprintf(rankStr, sizeof(rankStr), "%d", r);
      snprintf(localRankStr, sizeof(localRankStr), "%d", r % localRanks);
      isRank = true;
      results[r] = runApp();
    });
  for (auto& t : threads) t.join();
  int failed = 0;
  for (int r = 0; r < nRanks; r++)
    if (results[r] != 0) failed++;
  if (failed) fprintf(stderr, "%d of %d ranks returned nonzero\n", failed, nRanks);
  return failed ? 1 : 0;
}

// How the driver splits a GPU's SMs for green contexts (cuDevSmResourceSplitByCount):
// for each minimum group size, how many groups it returns, their sizes, and the
// SMs left over; with and without CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING.
//
//   nvcc -std=c++17 tests/green_split_probe.cu -lcuda -o green_split_probe && ./green_split_probe
#include <cuda.h>

#include <cstdio>
#include <vector>

#define CU(x)                                                             \
  do {                                                                    \
    CUresult r_ = (x);                                                    \
    if (r_ != CUDA_SUCCESS) {                                             \
      char const* s = nullptr;                                            \
      cuGetErrorString(r_, &s);                                           \
      printf("  %s -> %s\n", #x, s ? s : "error");                        \
      return 1;                                                           \
    }                                                                     \
  } while (0)

static int probe(CUdevResource const& all, unsigned minCount, unsigned flags) {
  unsigned n = 0;
  CU(cuDevSmResourceSplitByCount(nullptr, &n, &all, nullptr, flags, minCount));  // how many groups
  std::vector<CUdevResource> g(n > 0 ? n : 1);
  CUdevResource rest{};
  unsigned got = n;
  CU(cuDevSmResourceSplitByCount(g.data(), &got, &all, &rest, flags, minCount));
  printf("  min %3u SMs: %3u groups, sizes", minCount, got);
  unsigned used = 0;
  for (unsigned i = 0; i < got; i++) {
    printf(" %u", g[i].sm.smCount);
    used += g[i].sm.smCount;
  }
  printf("; %u SMs in groups, %u left over\n", used, rest.sm.smCount);
  return 0;
}

int main() {
  CU(cuInit(0));
  CUdevice dev;
  CU(cuDeviceGet(&dev, 0));
  char name[128];
  CU(cuDeviceGetName(name, sizeof name, dev));
  int drv = 0;
  cuDriverGetVersion(&drv);
  CUdevResource all;
  CU(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
  printf("%s: %u SMs, driver API %d\n", name, all.sm.smCount, drv);
  unsigned const sizes[] = {1, 2, 4, 8, 9, 16, 18};
  for (unsigned flags : {0u, (unsigned)CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING}) {
    printf("flags %s:\n", flags ? "CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING" : "0 (default)");
    for (unsigned m : sizes) probe(all, m, flags);
  }
  return 0;
}

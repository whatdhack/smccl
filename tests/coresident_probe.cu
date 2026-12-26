// Can N kernels of B blocks x T threads, launched on N streams, all be resident at once?
// Each block increments a global counter and spins (with a timeout) until all N*B blocks have
// arrived, as a fused kernel's LSA barrier does. Prints how many blocks arrived per trial.
//   nvcc -O2 -arch=sm_121 tests/coresident_probe.cu -o build/coresident_probe
//   ./build/coresident_probe 4 64 256 10       # kernels, blocks, threads, trials
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void arriveAndWait(unsigned* counter, unsigned total, unsigned long long timeoutCycles, unsigned* late) {
  __shared__ float pad[256];
  pad[threadIdx.x % 256] = threadIdx.x;
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(counter, 1);
    unsigned long long t0 = clock64();
    while (atomicAdd(counter, 0) < total) {
      if (clock64() - t0 > timeoutCycles) {
        atomicAdd(late, 1);
        break;
      }
    }
  }
  __syncthreads();
}

int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 4, b = argc > 2 ? atoi(argv[2]) : 64, t = argc > 3 ? atoi(argv[3]) : 256;
  int trials = argc > 4 ? atoi(argv[4]) : 10;
  int perSm = 0, sms = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, arriveAndWait, t, 0);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  printf("%d kernels x %d blocks x %d threads = %d blocks; occupancy %d blocks/SM x %d SMs = %d\n", n, b, t, n * b,
         perSm, sms, perSm * sms);
  unsigned *counter, *late;
  cudaMalloc(&counter, 4);
  cudaMalloc(&late, 4);
  std::vector<cudaStream_t> s(n);
  for (auto& x : s) cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking);
  int ok = 0;
  for (int k = 0; k < trials; k++) {
    cudaMemset(counter, 0, 4);
    cudaMemset(late, 0, 4);
    cudaDeviceSynchronize();
    for (int i = 0; i < n; i++) arriveAndWait<<<b, t, 0, s[i]>>>(counter, n * b, 2000000000ull, late);
    cudaDeviceSynchronize();
    unsigned c, l;
    cudaMemcpy(&c, counter, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&l, late, 4, cudaMemcpyDeviceToHost);
    ok += l == 0;
    if (l) printf("  trial %d: %u blocks timed out waiting (all %u arrived eventually)\n", k, l, c);
  }
  printf("%d of %d trials: all blocks resident together\n", ok, trials);
  return 0;
}

// Device-side definitions that NCCL places in src/device/common.cu and the
// generated device_table.cu. Every launch uses the specialized function id 0,
// so the function table only needs a no-op entry.
#include "common.h"

__shared__ ncclShmemData ncclShmem;

__device__ void ncclDevFunc_Nop() {}
__device__ ncclDevFuncPtr_t const ncclDevFuncTable[] = {ncclDevFunc_Nop};

// Reports device-side struct sizes so the host can check that its layout of
// the structs it writes matches what the kernels read.
__global__ void smccl_struct_sizes(size_t* out) {
  out[0] = sizeof(ncclConnInfo);
  out[1] = sizeof(ncclDevChannelPeer);
  out[2] = sizeof(ncclDevChannel);
  out[3] = sizeof(ncclKernelCommAndChannels);
  out[4] = sizeof(ncclDevWorkColl);
  out[5] = sizeof(ncclDevKernelArgs);
  out[6] = sizeof(ncclDevWorkBatch);
}

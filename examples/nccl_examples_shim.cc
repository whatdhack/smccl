// The launcher glue of NVIDIA's NCCL examples (nccl/docs/examples/common/src/utils.cc: run_example,
// util_broadcast) for smccl's launcher, so that an example's own source runs unchanged.
//
// The examples start their ranks with MPI or with one pthread per GPU; on one GPU smccl's
// launcher (csrc/launcher.cu) plays that role instead: it runs the example's main once per rank
// (a thread, or with SMCCL_PROCS=1 a process) with RANK, WORLD_SIZE and LOCAL_RANK set, and every
// rank's cudaSetDevice selects the one GPU. ncclGetUniqueId returns the same id on every rank
// (it is derived from NCCL_COMM_ID), so the broadcast of the id is a local call.
//
// Build: see the nccl-examples target in the Makefile.
#include "utils.h"

#include <cstdlib>

int util_broadcast(int root, int my_rank, ncclUniqueId* arg) {
  if (my_rank == root) return 0;  // the root already called ncclGetUniqueId
  return ncclGetUniqueId(arg) == ncclSuccess ? 0 : 1;
}

int run_example(int, char*[], void* (*ncclExample)(int, int, int, int)) {
  char const* r = getenv("RANK");
  char const* w = getenv("WORLD_SIZE");
  char const* l = getenv("LOCAL_RANK");
  if (!r || !w) {
    fprintf(stderr, "run_example: RANK and WORLD_SIZE must be set (run under smccl's launcher)\n");
    return 1;
  }
  int const rank = atoi(r), world = atoi(w), local = l ? atoi(l) : rank;
  if (rank == 0) {
    printf("NCCL Example on smccl: %d ranks on one GPU\n", world);
    printf("==========================================\n");
  }
  // The examples return NULL on success and on handled errors alike; failures print FAILED.
  ncclExample(rank, world, local, 1);
  return 0;
}

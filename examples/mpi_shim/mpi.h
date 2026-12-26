// Minimal MPI for running MPI-launched NCCL test programs (NVIDIA's NCCL EP ep_test/ep_bench) on
// smccl's launcher, without an MPI installation. Only MPI_COMM_WORLD and the calls those programs use:
// Init/Finalize, Comm_rank/size, Barrier, Bcast, Reduce, Allreduce, Allgather, Wtime.
//
// Rank and size come from RANK and WORLD_SIZE, which the launcher sets per thread (thread mode) or
// per process (SMCCL_PROCS=1). Data goes through a POSIX shared-memory segment named after
// the launcher's process id, so ranks may be threads of one process or separate processes.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;

#define MPI_COMM_WORLD 0
#define MPI_SUCCESS 0
#define MPI_ERR_OTHER 15
#define MPI_MAX_PROCESSOR_NAME 256
#define MPI_IN_PLACE ((void*)1)

#define MPI_DATATYPE_NULL 0
#define MPI_BYTE 1
#define MPI_CHAR 2
#define MPI_INT 3
#define MPI_UNSIGNED 4
#define MPI_LONG 5
#define MPI_UNSIGNED_LONG 6
#define MPI_LONG_LONG 7
#define MPI_UNSIGNED_LONG_LONG 8
#define MPI_FLOAT 9
#define MPI_DOUBLE 10
#define MPI_DOUBLE_INT 11  // struct { double value; int index; }, for MINLOC/MAXLOC

#define MPI_SUM 1
#define MPI_MIN 2
#define MPI_MAX 3
#define MPI_MINLOC 4
#define MPI_MAXLOC 5

int MPI_Init(int* argc, char*** argv);
int MPI_Finalize(void);
int MPI_Abort(MPI_Comm comm, int code);
int MPI_Comm_rank(MPI_Comm comm, int* rank);
int MPI_Comm_size(MPI_Comm comm, int* size);
int MPI_Barrier(MPI_Comm comm);
int MPI_Bcast(void* buf, int count, MPI_Datatype type, int root, MPI_Comm comm);
int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, int root,
               MPI_Comm comm);
int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm);
int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm comm);
double MPI_Wtime(void);

#ifdef __cplusplus
}
#endif

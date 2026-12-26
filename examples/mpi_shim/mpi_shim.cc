// Implementation of examples/mpi_shim/mpi.h: MPI_COMM_WORLD over a POSIX shared-memory segment.
//
// Segment "/smccl_mpi_<launcher pid>": a barrier (arrival count, generation) and one slot of
// kSlotBytes per rank. Every collective is: copy in to my slot, barrier, read the slots, barrier.
// State is thread_local, so ranks may be threads of one process (smccl's thread mode, where getenv
// is per thread) or processes (SMCCL_PROCS=1).
#include "mpi.h"

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr size_t kSlotBytes = size_t(1) << 20;
constexpr int kMaxRanks = 128;

struct Header {
  std::atomic<int> arrived;
  std::atomic<int> generation;
};

constexpr size_t kHeaderBytes = 4096;
constexpr size_t kSegmentBytes = kHeaderBytes + kMaxRanks * kSlotBytes;

struct State {
  int rank = -1, size = 0;
  Header* hdr = nullptr;
  char* slots = nullptr;
  std::string name;
};
thread_local State st;

int fail(char const* what) {
  fprintf(stderr, "mpi_shim (rank %d): %s\n", st.rank, what);
  return MPI_ERR_OTHER;
}

char* slot(int r) { return st.slots + (size_t)r * kSlotBytes; }

void barrier() {
  int const gen = st.hdr->generation.load(std::memory_order_acquire);
  if (st.hdr->arrived.fetch_add(1, std::memory_order_acq_rel) == st.size - 1) {
    st.hdr->arrived.store(0, std::memory_order_relaxed);
    st.hdr->generation.fetch_add(1, std::memory_order_acq_rel);
  } else {
    while (st.hdr->generation.load(std::memory_order_acquire) == gen) sched_yield();
  }
}

struct DoubleInt {  // MPI_DOUBLE_INT
  double v;
  int i;
};

size_t typeSize(MPI_Datatype t) {
  switch (t) {
    case MPI_BYTE: case MPI_CHAR: return 1;
    case MPI_INT: case MPI_UNSIGNED: case MPI_FLOAT: return 4;
    case MPI_LONG: case MPI_UNSIGNED_LONG: case MPI_LONG_LONG: case MPI_UNSIGNED_LONG_LONG: case MPI_DOUBLE: return 8;
    case MPI_DOUBLE_INT: return sizeof(DoubleInt);
    default: return 0;
  }
}

template <typename T>
void reduceAs(T* acc, T const* in, int n, MPI_Op op) {
  for (int i = 0; i < n; i++) {
    if (op == MPI_SUM) acc[i] += in[i];
    else if (op == MPI_MIN) acc[i] = in[i] < acc[i] ? in[i] : acc[i];
    else if (op == MPI_MAX) acc[i] = in[i] > acc[i] ? in[i] : acc[i];
  }
}

int reduceInto(void* acc, void const* in, int n, MPI_Datatype t, MPI_Op op) {
  switch (t) {
    case MPI_INT: reduceAs((int*)acc, (int const*)in, n, op); return 0;
    case MPI_UNSIGNED: reduceAs((unsigned*)acc, (unsigned const*)in, n, op); return 0;
    case MPI_FLOAT: reduceAs((float*)acc, (float const*)in, n, op); return 0;
    case MPI_DOUBLE: reduceAs((double*)acc, (double const*)in, n, op); return 0;
    case MPI_LONG: reduceAs((long*)acc, (long const*)in, n, op); return 0;
    case MPI_UNSIGNED_LONG: reduceAs((unsigned long*)acc, (unsigned long const*)in, n, op); return 0;
    case MPI_LONG_LONG: reduceAs((long long*)acc, (long long const*)in, n, op); return 0;
    case MPI_UNSIGNED_LONG_LONG:
      reduceAs((unsigned long long*)acc, (unsigned long long const*)in, n, op);
      return 0;
    case MPI_DOUBLE_INT: {
      if (op != MPI_MINLOC && op != MPI_MAXLOC) return -1;
      DoubleInt* a = (DoubleInt*)acc;
      DoubleInt const* b = (DoubleInt const*)in;
      for (int k = 0; k < n; k++) {
        bool const better = op == MPI_MINLOC ? b[k].v < a[k].v : b[k].v > a[k].v;
        if (better || (b[k].v == a[k].v && b[k].i < a[k].i)) a[k] = b[k];
      }
      return 0;
    }
    default: return -1;
  }
}

// Every rank's contribution of `bytes` into its slot; returns false if it does not fit.
bool contribute(void const* src, size_t bytes) {
  if (bytes > kSlotBytes) return false;
  memcpy(slot(st.rank), src, bytes);
  return true;
}

// recvbuf = reduction of every rank's slot (in rank order, as MPI does for a deterministic result).
int reduceSlots(void* recvbuf, int count, MPI_Datatype type, MPI_Op op) {
  size_t const bytes = (size_t)count * typeSize(type);
  memcpy(recvbuf, slot(0), bytes);
  for (int r = 1; r < st.size; r++)
    if (reduceInto(recvbuf, slot(r), count, type, op) != 0) return fail("unsupported reduction type or operator");
  return MPI_SUCCESS;
}

}  // namespace

extern "C" {

int MPI_Init(int*, char***) {
  char const* r = getenv("RANK");
  char const* n = getenv("WORLD_SIZE");
  if (!r || !n) return fail("RANK and WORLD_SIZE must be set (run under smccl's launcher)");
  st.rank = atoi(r);
  st.size = atoi(n);
  if (st.size < 1 || st.size > kMaxRanks || st.rank < 0 || st.rank >= st.size) return fail("bad RANK/WORLD_SIZE");
  // One segment per run: named after the launcher's process (threads: this process; SMCCL_PROCS:
  // the parent), so a run that died mid-barrier leaves nothing a later run would attach to.
  char const* procs = getenv("SMCCL_PROCS");
  bool const procMode = procs && *procs && strcmp(procs, "0") != 0;
  st.name = "/smccl_mpi_" + std::to_string(procMode ? getppid() : getpid());
  int fd = shm_open(st.name.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0) return fail("shm_open failed");
  if (ftruncate(fd, kSegmentBytes) != 0) return fail("ftruncate failed");
  void* p = mmap(nullptr, kSegmentBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return fail("mmap failed");
  st.hdr = (Header*)p;
  st.slots = (char*)p + kHeaderBytes;
  barrier();  // every rank has mapped the segment
  return MPI_SUCCESS;
}

int MPI_Finalize(void) {
  if (!st.hdr) return MPI_SUCCESS;
  barrier();
  if (st.rank == 0) shm_unlink(st.name.c_str());
  munmap(st.hdr, kSegmentBytes);
  st.hdr = nullptr;
  return MPI_SUCCESS;
}

int MPI_Abort(MPI_Comm, int code) {
  fprintf(stderr, "mpi_shim (rank %d): MPI_Abort(%d)\n", st.rank, code);
  if (st.rank == 0 && !st.name.empty()) shm_unlink(st.name.c_str());
  _exit(code ? code : 1);
}

int MPI_Comm_rank(MPI_Comm, int* rank) {
  *rank = st.rank;
  return MPI_SUCCESS;
}

int MPI_Comm_size(MPI_Comm, int* size) {
  *size = st.size;
  return MPI_SUCCESS;
}

int MPI_Barrier(MPI_Comm) {
  barrier();
  return MPI_SUCCESS;
}

int MPI_Bcast(void* buf, int count, MPI_Datatype type, int root, MPI_Comm) {
  size_t const bytes = (size_t)count * typeSize(type);
  if (bytes > kSlotBytes) return fail("MPI_Bcast larger than a slot");
  if (st.rank == root) memcpy(slot(root), buf, bytes);
  barrier();
  if (st.rank != root) memcpy(buf, slot(root), bytes);
  barrier();
  return MPI_SUCCESS;
}

int MPI_Reduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, int root, MPI_Comm) {
  size_t const bytes = (size_t)count * typeSize(type);
  if (!bytes && count) return fail("MPI_Reduce: unsupported type");
  if (!contribute(sendbuf == MPI_IN_PLACE ? recvbuf : sendbuf, bytes)) return fail("MPI_Reduce larger than a slot");
  barrier();
  int rc = st.rank == root ? reduceSlots(recvbuf, count, type, op) : MPI_SUCCESS;
  barrier();
  return rc;
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype type, MPI_Op op, MPI_Comm) {
  size_t const bytes = (size_t)count * typeSize(type);
  if (!bytes && count) return fail("MPI_Allreduce: unsupported type");
  if (!contribute(sendbuf == MPI_IN_PLACE ? recvbuf : sendbuf, bytes)) return fail("MPI_Allreduce larger than a slot");
  barrier();
  int rc = reduceSlots(recvbuf, count, type, op);
  barrier();
  return rc;
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf, int recvcount,
                  MPI_Datatype recvtype, MPI_Comm) {
  size_t const bytes = (size_t)recvcount * typeSize(recvtype);
  if (!bytes && recvcount) return fail("MPI_Allgather: unsupported type");
  void const* mine = sendbuf == MPI_IN_PLACE ? (char*)recvbuf + (size_t)st.rank * bytes : sendbuf;
  if (sendbuf != MPI_IN_PLACE && (size_t)sendcount * typeSize(sendtype) != bytes)
    return fail("MPI_Allgather: send and receive sizes differ");
  if (!contribute(mine, bytes)) return fail("MPI_Allgather larger than a slot");
  barrier();
  for (int r = 0; r < st.size; r++) memcpy((char*)recvbuf + (size_t)r * bytes, slot(r), bytes);
  barrier();
  return MPI_SUCCESS;
}

double MPI_Wtime(void) {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

}  // extern "C"

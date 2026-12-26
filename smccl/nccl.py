"""One process per rank on smccl through its NCCL API layer (libsmccl_nccl.so), with SMCCL_PROCS=1.

Each process holds one rank and calls the NCCL API as an ordinary NCCL program
would: ncclCommInitRank with the id every rank derives from NCCL_COMM_ID,
ncclCommSplit, ncclAllReduce on its own tensors and stream. Run the processes
under MPS, or they take turns on the GPU.

NcclTP and NcclDP have the interface of smccl.tp.TPGroup and smccl.gpt.DPGroup
for a process holding a single rank (world = 1): tensors keep the leading rank
dimension, of size 1, so the same model code (smccl.gpt.TPGPT) runs unchanged.
"""
import ctypes
import os

import torch

from smccl.gpt import DPGroup

_LIB_PATH = os.environ.get(
    "SMCCL_NCCL_LIB",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "libsmccl_nccl.so"))
_lib = ctypes.CDLL(_LIB_PATH)

NCCL_SUM = 0
_NCCL_TYPES = {torch.float16: 6, torch.float32: 7, torch.float64: 8, torch.bfloat16: 9}  # ncclDataType_t


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 128)]


_lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
_lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _UniqueId, ctypes.c_int]
_lib.ncclCommSplit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                               ctypes.c_void_p]
_lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p]
_lib.ncclAllGather.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p]
_lib.ncclReduceScatter.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p]
_lib.ncclSend.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                          ctypes.c_void_p]
_lib.ncclRecv.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                          ctypes.c_void_p]
_lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
_lib.ncclGetErrorString.argtypes = [ctypes.c_int]
_lib.ncclGetErrorString.restype = ctypes.c_char_p
_lib.ncclGetLastError.argtypes = [ctypes.c_void_p]
_lib.ncclGetLastError.restype = ctypes.c_char_p


class NcclError(RuntimeError):
    pass


def _check(ret, comm=None):
    if ret != 0:
        msg = (_lib.ncclGetLastError(comm) or b"").decode() or _lib.ncclGetErrorString(ret).decode()
        raise NcclError(msg)


class Comm:
    """A communicator of this process's rank (ncclComm_t)."""

    def __init__(self, handle, n_ranks, rank):
        self.h, self.n_ranks, self.rank = handle, n_ranks, rank

    @classmethod
    def init(cls, n_ranks, rank):
        """ncclCommInitRank; every rank of the communicator calls it (same NCCL_COMM_ID)."""
        uid = _UniqueId()
        _check(_lib.ncclGetUniqueId(ctypes.byref(uid)))
        h = ctypes.c_void_p()
        _check(_lib.ncclCommInitRank(ctypes.byref(h), n_ranks, uid, rank))
        return cls(h, n_ranks, rank)

    def split(self, color, key, n_ranks, rank):
        """ncclCommSplit; n_ranks and rank of this process in the new communicator, as the caller computes them."""
        h = ctypes.c_void_p()
        _check(_lib.ncclCommSplit(self.h, color, key, ctypes.byref(h), None), self.h)
        return Comm(h, n_ranks, rank)

    def all_reduce(self, send, recv, stream=None):
        assert send.is_contiguous() and recv.is_contiguous() and send.dtype == recv.dtype
        stream = stream or torch.cuda.current_stream()
        _check(_lib.ncclAllReduce(ctypes.c_void_p(send.data_ptr()), ctypes.c_void_p(recv.data_ptr()), send.numel(),
                                  _NCCL_TYPES[send.dtype], NCCL_SUM, self.h, ctypes.c_void_p(stream.cuda_stream)),
               self.h)

    def all_gather(self, send, recv, stream=None):
        """ncclAllGather: recv holds n_ranks * send.numel() elements, in rank order."""
        assert send.is_contiguous() and recv.is_contiguous() and send.dtype == recv.dtype
        assert recv.numel() == send.numel() * self.n_ranks
        stream = stream or torch.cuda.current_stream()
        _check(_lib.ncclAllGather(ctypes.c_void_p(send.data_ptr()), ctypes.c_void_p(recv.data_ptr()), send.numel(),
                                  _NCCL_TYPES[send.dtype], self.h, ctypes.c_void_p(stream.cuda_stream)), self.h)

    def reduce_scatter(self, send, recv, stream=None):
        """ncclReduceScatter (sum): send holds n_ranks * recv.numel() elements; this rank gets part `rank`."""
        assert send.is_contiguous() and recv.is_contiguous() and send.dtype == recv.dtype
        assert send.numel() == recv.numel() * self.n_ranks
        stream = stream or torch.cuda.current_stream()
        _check(_lib.ncclReduceScatter(ctypes.c_void_p(send.data_ptr()), ctypes.c_void_p(recv.data_ptr()),
                                      recv.numel(), _NCCL_TYPES[send.dtype], NCCL_SUM, self.h,
                                      ctypes.c_void_p(stream.cuda_stream)), self.h)

    def send_recv(self, sends=(), recvs=(), stream=None):
        """One group call of ncclSend (to peer, tensor) and ncclRecv (from peer, tensor), as bytes."""
        stream = ctypes.c_void_p((stream or torch.cuda.current_stream()).cuda_stream)
        _check(_lib.ncclGroupStart())
        try:
            for peer, t in sends:
                assert t.is_contiguous()
                _check(_lib.ncclSend(ctypes.c_void_p(t.data_ptr()), t.numel() * t.element_size(), 0, peer, self.h,
                                     stream), self.h)
            for peer, t in recvs:
                assert t.is_contiguous()
                _check(_lib.ncclRecv(ctypes.c_void_p(t.data_ptr()), t.numel() * t.element_size(), 0, peer, self.h,
                                     stream), self.h)
        finally:
            _check(_lib.ncclGroupEnd())

    def destroy(self):
        if self.h:
            _lib.ncclCommDestroy(self.h)
            self.h = ctypes.c_void_p()


class NcclTP:
    """TPGroup interface for one rank: world 1, rank [this process's TP rank]."""

    def __init__(self, comm):
        self.comm, self.world, self.size, self.rank = comm, 1, comm.n_ranks, [comm.rank]

    def all_reduce(self, x):
        assert x.shape[0] == 1
        x = x.contiguous()
        out = torch.empty_like(x)
        self.comm.all_reduce(x, out)
        return out

    def all_gather(self, x, stream=None):
        """x [1, ...] -> [1, size, ...] (TPGroup.all_gather for one rank)."""
        assert x.shape[0] == 1
        x = x.contiguous()
        out = torch.empty(1, self.size, *x.shape[1:], dtype=x.dtype, device=x.device)
        self.comm.all_gather(x, out, stream=stream)
        return out

    def reduce_scatter(self, x, stream=None):
        """x [1, size, ...] -> [1, ...] (TPGroup.reduce_scatter for one rank)."""
        assert x.shape[0] == 1 and x.shape[1] == self.size
        x = x.contiguous()
        out = torch.empty(1, *x.shape[2:], dtype=x.dtype, device=x.device)
        self.comm.reduce_scatter(x, out, stream=stream)
        return out

    @property
    def comm_stream(self):
        """The communication stream of async TP, created on first use."""
        if getattr(self, "_comm_stream", None) is None:
            self._comm_stream = torch.cuda.Stream()
        return self._comm_stream

    def wait(self):
        torch.cuda.current_stream().synchronize()

    def shard(self, unsharded, dim):
        assert unsharded.shape[dim] % self.size == 0
        return unsharded.chunk(self.size, dim)[self.rank[0]].unsqueeze(0).contiguous()


class NcclDP(DPGroup):
    """DPGroup for one rank: averages gradients over this process's DP communicator."""

    def __init__(self, comm):
        self.comm, self.world, self.size = comm, 1, comm.n_ranks

    def _all_reduce(self, flat, out):
        self.comm.all_reduce(flat.contiguous(), out)

    def wait(self):
        torch.cuda.current_stream().synchronize()

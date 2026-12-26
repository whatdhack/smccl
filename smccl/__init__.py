"""Python bindings for smccl (ctypes). Tensors are torch CUDA tensors.

Buffers for the N virtual ranks are passed as a tensor whose first dimension
is the rank, e.g. shape [N, count] for all-reduce, or as a list of N tensors.

Terms follow NCCL: rank, node, localRank (rank within its node), split by
color and key (ncclCommSplit), group calls (ncclGroupStart/ncclGroupEnd).

    comm = smccl.Comm(8, local_ranks=4)
    by_node = comm.split(color=comm.node)             # 2 communicators of 4 ranks
    by_local = comm.split(color=comm.local_rank)      # 4 communicators of 2 ranks
    x = torch.randn(8, 1024, device="cuda")           # row r = rank r of comm
    smccl.all_reduce(by_node, x, x.clone())           # one group call, one launch

A communicator's own methods take buffers indexed by its ranks. The
module-level collectives take buffers shaped like the root communicator
([root_n_ranks, ...]) and pass each communicator its rows.

Launch modes (mode= of the root communicator; communicators split from it inherit it):
    "coop"   one cooperative launch for all ranks; a group call fuses the
             collectives of several communicators into that one launch (default)
    "green"  every rank in its own green context (its own set of SMs), one
             launch per rank, ordered with the caller's stream by events
"""
import contextlib
import ctypes
import os

import torch

_LIB_PATH = os.environ.get(
    "SMCCL_LIB", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "libsmccl.so"))
_lib = ctypes.CDLL(_LIB_PATH)

SPLIT_NOCOLOR = -1  # NCCL_SPLIT_NOCOLOR
BROADCAST, REDUCE, ALLGATHER, REDUCESCATTER, ALLREDUCE = 0, 1, 2, 3, 4
TREE, RING, PAT = 0, 1, 6
LL, LL128, SIMPLE = 0, 1, 2
_ALGOS = {"tree": TREE, "ring": RING, "pat": PAT}
_PROTOS = {"ll": LL, "ll128": LL128, "simple": SIMPLE}
# Data types and reduction operators: ncclDataType_t and ncclRedOp_t values.
_DTYPES = {torch.int8: 0, torch.uint8: 1, torch.int32: 2, torch.int64: 4, torch.float16: 6, torch.float32: 7,
           torch.float64: 8, torch.bfloat16: 9, torch.float8_e4m3fn: 10, torch.float8_e5m2: 11}
for _name, _v in (("uint32", 3), ("uint64", 5)):
    if hasattr(torch, _name):
        _DTYPES[getattr(torch, _name)] = _v
SUM, PROD, MAX, MIN, AVG = 0, 1, 2, 3, 4
_OPS = {"sum": SUM, "prod": PROD, "max": MAX, "min": MIN, "avg": AVG}


class _Config(ctypes.Structure):
    _fields_ = [("nRanks", ctypes.c_int), ("nChannels", ctypes.c_int), ("localRanks", ctypes.c_int),
                ("buffSizes", ctypes.c_int * 3), ("oneCtaPerSm", ctypes.c_int)]


_lib.smcclCommCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_Config)]
_lib.smcclCommDestroy.argtypes = [ctypes.c_void_p]
_lib.smcclCommSplit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                ctypes.POINTER(ctypes.c_void_p)]
_lib.smcclEnqueue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                              ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_lib.smcclWait.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]


class _P2pOp(ctypes.Structure):
    _fields_ = [("src", ctypes.c_int), ("dst", ctypes.c_int), ("sendbuff", ctypes.c_void_p),
                ("recvbuff", ctypes.c_void_p), ("bytes", ctypes.c_size_t)]


_lib.smcclSendRecv.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_P2pOp), ctypes.c_int, ctypes.c_void_p]
_lib.smcclSendRecvGreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                    ctypes.POINTER(_P2pOp), ctypes.c_int, ctypes.c_void_p]
_lib.smcclLastLaunch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int * 4)]
_lib.smcclLastError.restype = ctypes.c_char_p
_lib.smcclGreenCreate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
_lib.smcclGreenDestroy.argtypes = [ctypes.c_void_p]
_lib.smcclGreenSms.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.smcclEnqueueGreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p]


class _Green:
    """Green contexts of a root communicator's ranks (smcclGreenCreate), shared with its splits."""

    def __init__(self, n_ranks, n_channels):
        self.h = ctypes.c_void_p()
        _check(_lib.smcclGreenCreate(n_ranks, n_channels, ctypes.byref(self.h)))
        self.sms = [_lib.smcclGreenSms(self.h, r) for r in range(n_ranks)]

    def __del__(self):
        if self.h and _lib is not None:
            _lib.smcclGreenDestroy(self.h)
            self.h = ctypes.c_void_p()


class SmcclError(RuntimeError):
    pass


def _check(ret):
    if ret != 0:
        raise SmcclError(_lib.smcclLastError().decode())


def _ptrs(bufs, n):
    if isinstance(bufs, torch.Tensor):
        assert bufs.shape[0] == n, f"first dimension must be nRanks={n}"
        bufs = list(bufs.unbind(0))
    assert len(bufs) == n
    for b in bufs:
        assert b.is_cuda and b.is_contiguous()
    return (ctypes.c_void_p * n)(*[b.data_ptr() for b in bufs]), bufs[0].dtype


class Comm:
    """nRanks ranks, nChannels channels (one CTA each) per rank, localRanks ranks per node (nNodes = nRanks / localRanks)."""

    def __init__(self, n_ranks, n_channels=1, local_ranks=None, buff_sizes=(0, 0, 0), one_cta_per_sm=True,
                 mode="coop"):
        assert mode in ("coop", "green"), f"mode must be coop or green, not {mode}"
        cfg = _Config(n_ranks, n_channels, local_ranks or n_ranks, (ctypes.c_int * 3)(*buff_sizes),
                      int(one_cta_per_sm))
        self._comm = ctypes.c_void_p()
        _check(_lib.smcclCommCreate(ctypes.byref(self._comm), ctypes.byref(cfg)))
        self.mode = mode
        self._green = _Green(n_ranks, n_channels) if mode == "green" else None
        self.n_ranks, self.n_channels = n_ranks, n_channels
        self.local_ranks = local_ranks or n_ranks  # ncclComm::localRanks: ranks per node
        self.n_nodes = n_ranks // self.local_ranks
        self.root_ranks = list(range(n_ranks))  # rank in the root communicator of each rank
        self.root_n_ranks = n_ranks

    @property
    def node(self):
        """node[r]: the node of rank r (ncclComm::node)."""
        return [r // self.local_ranks for r in range(self.n_ranks)]

    @property
    def local_rank(self):
        """local_rank[r]: rank r's index within its node (ncclComm::localRank)."""
        return [r % self.local_ranks for r in range(self.n_ranks)]

    def split(self, color, key=None):
        """cf. ncclCommSplit, called by every rank at once.

        color[r] and key[r] are what rank r would pass: ranks with the same
        color form one new communicator, ordered by (key, rank). Ranks with
        color SPLIT_NOCOLOR join none. Returns the new communicators in
        ascending color order. The children share this communicator's abort
        flag (splitShare) and can be fused with it in group calls.
        """
        n = self.n_ranks
        color = [int(c) for c in color]
        key = list(range(n)) if key is None else [int(k) for k in key]
        assert len(color) == n and len(key) == n, f"color and key need one entry per rank ({n})"
        out = []
        for c in sorted(set(color) - {SPLIT_NOCOLOR}):
            members = sorted((key[r], r) for r in range(n) if color[r] == c)
            out.append(self._split_ranks([r for _, r in members]))
        return out

    def _split_ranks(self, ranks):
        """New communicator whose rank i is rank ranks[i] of this one (smcclCommSplit)."""
        child = Comm.__new__(Comm)
        child._comm = ctypes.c_void_p()
        arr = (ctypes.c_int * len(ranks))(*ranks)
        _check(_lib.smcclCommSplit(self._comm, len(ranks), arr, ctypes.byref(child._comm)))
        child.n_ranks, child.n_channels = len(ranks), self.n_channels
        child.mode, child._green = self.mode, self._green
        child.root_ranks = [self.root_ranks[r] for r in ranks]
        child.root_n_ranks = self.root_n_ranks
        # Same rule as smcclCommSplit: localRanks of the child.
        node = [r // self.local_ranks for r in ranks]
        child.local_ranks = next((i for i in range(1, len(node)) if node[i] != node[0]), len(node))
        child.n_nodes = child.n_ranks // child.local_ranks
        return child

    def rows(self, t):
        """Rows of a [root_n_ranks, ...] tensor that belong to this communicator's ranks, in rank order."""
        assert t.shape[0] == self.root_n_ranks, f"first dimension must be root_n_ranks={self.root_n_ranks}"
        return [t[r] for r in self.root_ranks]

    def close(self):
        if self._comm and _lib is not None:
            _lib.smcclCommDestroy(self._comm)
            self._comm = ctypes.c_void_p()

    def __del__(self):
        self.close()

    def enqueue(self, coll, send, recv, count, algo="ring", proto="simple", root=0, n_channels=0, stream=None,
                op="sum"):
        """op: sum, prod, max, min or avg (ncclRedOp_t); ignored by all_gather and broadcast."""
        sp, dtype = _ptrs(send, self.n_ranks)
        rp, rdtype = _ptrs(recv, self.n_ranks)
        assert dtype == rdtype, f"send is {dtype}, recv is {rdtype}"
        assert dtype in _DTYPES, f"unsupported data type {dtype}"
        redop = _OPS[op]
        stream = stream or torch.cuda.current_stream()
        if self._green is not None:
            roots = (ctypes.c_int * self.n_ranks)(*self.root_ranks)
            _check(_lib.smcclEnqueueGreen(self._green.h, self._comm, roots, coll, _ALGOS[algo], _PROTOS[proto],
                                          _DTYPES[dtype], redop, sp, rp, count, root, n_channels,
                                          ctypes.c_void_p(stream.cuda_stream)))
            return
        _check(_lib.smcclEnqueue(self._comm, coll, _ALGOS[algo], _PROTOS[proto], _DTYPES[dtype], redop, sp, rp,
                                 count, root, n_channels, ctypes.c_void_p(stream.cuda_stream)))

    def send_recv(self, transfers, n_channels=0, stream=None):
        """Point-to-point (cf. ncclSend/ncclRecv in one group call): transfers is a list of
        (src, dst, send, recv), ranks of this communicator; send (on rank src) is copied to recv
        (on rank dst), which must have the same number of bytes. src == dst copies. NCCL's
        sendrecv.h kernel: one cooperative launch for all of them (smcclSendRecv), or, in green
        mode, one launch per rank that sends or receives, in its green context
        (smcclSendRecvGreen). At most one transfer per (src, dst)."""
        ops = (_P2pOp * max(1, len(transfers)))()
        for i, (src, dst, send, recv) in enumerate(transfers):
            assert send.is_cuda and recv.is_cuda and send.is_contiguous() and recv.is_contiguous()
            nb = send.numel() * send.element_size()
            assert nb == recv.numel() * recv.element_size(), f"transfer {i}: {nb} bytes sent, recv holds a different size"
            ops[i] = _P2pOp(src, dst, send.data_ptr(), recv.data_ptr(), nb)
        stream = stream or torch.cuda.current_stream()
        if self._green is not None:
            roots = (ctypes.c_int * self.n_ranks)(*self.root_ranks)
            _check(_lib.smcclSendRecvGreen(self._green.h, self._comm, roots, len(transfers), ops, n_channels,
                                           ctypes.c_void_p(stream.cuda_stream)))
            return
        _check(_lib.smcclSendRecv(self._comm, len(transfers), ops, n_channels, ctypes.c_void_p(stream.cuda_stream)))

    def wait(self, timeout_ms=10000, stream=None):
        stream = stream or torch.cuda.current_stream()
        _check(_lib.smcclWait(self._comm, ctypes.c_void_p(stream.cuda_stream), timeout_ms))

    def last_launch(self):
        out = (ctypes.c_int * 4)()
        _lib.smcclLastLaunch(self._comm, ctypes.byref(out))
        return dict(zip(("channels", "ranks", "threads", "dyn_smem"), list(out)))

    # NCCL-style entry points. send/recv: [N, ...] tensors or lists of N tensors.
    def all_reduce(self, send, recv, **kw):
        self.enqueue(ALLREDUCE, send, recv, send[0].numel(), **kw)

    def all_gather(self, send, recv, **kw):
        self.enqueue(ALLGATHER, send, recv, send[0].numel(), **kw)

    def reduce_scatter(self, send, recv, **kw):
        self.enqueue(REDUCESCATTER, send, recv, recv[0].numel(), **kw)

    def broadcast(self, send, recv, root=0, **kw):
        self.enqueue(BROADCAST, send, recv, send[0].numel(), root=root, **kw)

    def reduce(self, send, recv, root=0, **kw):
        self.enqueue(REDUCE, send, recv, send[0].numel(), root=root, **kw)


def group_start():
    """cf. ncclGroupStart."""
    _check(_lib.smcclGroupStart())


def group_end():
    """cf. ncclGroupEnd: launches the collectives issued since group_start, fused where possible."""
    _check(_lib.smcclGroupEnd())


@contextlib.contextmanager
def group():
    """group_start() on entry, group_end() on exit."""
    _check(_lib.smcclGroupStart())
    ok = False
    try:
        yield
        ok = True
    finally:
        ret = _lib.smcclGroupEnd()
        if ok:
            _check(ret)


def _group_call(name, comms, send, recv, **kw):
    if isinstance(comms, Comm):
        comms = [comms]
    if comms[0].mode == "green":
        # Every rank launches its own part in its own green context: nothing to fuse.
        for c in comms:
            getattr(c, name)(c.rows(send), c.rows(recv), **kw)
        return
    with group():
        for c in comms:
            getattr(c, name)(c.rows(send), c.rows(recv), **kw)


# Collectives on several communicators in one group call. send/recv are shaped
# [root_n_ranks, ...]; each communicator works on the rows of its ranks. root
# is a rank of each communicator.
def all_reduce(comms, send, recv, **kw):
    _group_call("all_reduce", comms, send, recv, **kw)


def all_gather(comms, send, recv, **kw):
    _group_call("all_gather", comms, send, recv, **kw)


def reduce_scatter(comms, send, recv, **kw):
    _group_call("reduce_scatter", comms, send, recv, **kw)


def broadcast(comms, send, recv, **kw):
    _group_call("broadcast", comms, send, recv, **kw)


def reduce(comms, send, recv, **kw):
    _group_call("reduce", comms, send, recv, **kw)


def wait(comms, timeout_ms=10000, stream=None):
    """Wait for the stream. Communicators split from one root share the abort flag, so one wait covers them."""
    (comms[0] if isinstance(comms, (list, tuple)) else comms).wait(timeout_ms, stream)

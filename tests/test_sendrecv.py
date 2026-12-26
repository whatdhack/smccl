"""Point-to-point: smcclSendRecv runs NCCL's sendrecv.h kernel unchanged.

    python tests/test_sendrecv.py      # or pytest tests/test_sendrecv.py
    SMCCL_TEST_MODE=green python tests/test_sendrecv.py   # each rank in its own green context

Checks every received byte against what its sender sent, for the patterns pipeline
parallelism and all-to-all need, on several rank and channel counts.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402

MODE = os.environ.get("SMCCL_TEST_MODE", "coop")  # coop or green (smccl.Comm mode)


def _bytes(n, nb, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(0, 256, (n, nb), dtype=torch.uint8, device="cuda", generator=g)


def _check(got, want, what):
    assert torch.equal(got, want), f"{what}: {(got != want).sum().item()} wrong bytes"


def test_shift_both_ways():
    """Pipeline pattern: every rank sends to rank + 1 and to rank - 1 in one call (forward and backward)."""
    for n, ch, nb in [(2, 1, 1000), (4, 2, 300001), (8, 4, 4 << 20), (16, 2, 65536)]:
        comm = smccl.Comm(n, n_channels=ch, mode=MODE)
        fwd, bwd = _bytes(n, nb, 1), _bytes(n, nb, 2)
        rf, rb = torch.zeros_like(fwd), torch.zeros_like(bwd)
        t = [(r, (r + 1) % n, fwd[r], rf[(r + 1) % n]) for r in range(n)]
        t += [(r, (r - 1) % n, bwd[r], rb[(r - 1) % n]) for r in range(n) if n > 2]
        comm.send_recv(t)
        comm.wait()
        for r in range(n):
            _check(rf[(r + 1) % n], fwd[r], f"n={n} forward {r}")
            if n > 2:
                _check(rb[(r - 1) % n], bwd[r], f"n={n} backward {r}")


def test_pipeline_chain():
    """Stages 0 -> 1 -> ... -> n-1 only (no wrap-around): ranks with a send or a receive only."""
    n, nb = 4, 123457
    comm = smccl.Comm(n, n_channels=2, mode=MODE)
    x = _bytes(n, nb, 3)
    y = torch.zeros_like(x)
    comm.send_recv([(r, r + 1, x[r], y[r + 1]) for r in range(n - 1)])
    comm.wait()
    for r in range(n - 1):
        _check(y[r + 1], x[r], f"stage {r} -> {r + 1}")
    assert not y[0].any(), "rank 0 received something"


def test_all_to_all_sizes():
    """Every (src, dst) including self, with a different size per pair; 16 ranks give 16 works per
    channel, more than one batch (NCCL_MAX_DEV_WORK_P2P_PER_BATCH = 8), so batches are chained."""
    for n, ch in [(3, 1), (8, 2), (16, 2)]:
        comm = smccl.Comm(n, n_channels=ch, mode=MODE)
        size = lambda s, d: 1 + (s * 7919 + d * 104729) % 200000  # noqa: E731
        src = {(s, d): _bytes(1, size(s, d), 100 * s + d)[0] for s in range(n) for d in range(n)}
        dst = {k: torch.zeros_like(v) for k, v in src.items()}
        comm.send_recv([(s, d, src[s, d], dst[s, d]) for s in range(n) for d in range(n)])
        comm.wait()
        for k in src:
            _check(dst[k], src[k], f"n={n} {k[0]} -> {k[1]}")


def test_repeated_and_misaligned():
    """Several calls on the same connections (step counters carry over), buffers at odd offsets."""
    n, nb = 4, 99999
    comm = smccl.Comm(n, n_channels=2, mode=MODE)
    for it in range(5):
        base = _bytes(n, nb + 8, 10 + it)
        out = torch.zeros_like(base)
        off = it % 8
        comm.send_recv([(r, (r + 1) % n, base[r, off:off + nb], out[(r + 1) % n, 7 - off:7 - off + nb])
                        for r in range(n)])
        comm.wait()
        for r in range(n):
            _check(out[(r + 1) % n, 7 - off:7 - off + nb], base[r, off:off + nb], f"call {it} rank {r}")


def test_group_with_collective():
    """send_recv and all_reduce in one group call: two launches, in order."""
    n, nb = 4, 4096
    comm = smccl.Comm(n, n_channels=2, mode=MODE)
    x = torch.randn(n, nb, device="cuda")
    y = torch.zeros_like(x)
    s = torch.randn(n, 1000, device="cuda")
    with smccl.group():
        comm.send_recv([(r, (r + 1) % n, x[r], y[(r + 1) % n]) for r in range(n)])
        comm.all_reduce(s, s)
    comm.wait()
    for r in range(n):
        _check(y[(r + 1) % n], x[r], f"rank {r}")


def test_duplicate_pair_rejected():
    comm = smccl.Comm(2, mode=MODE)
    a = torch.zeros(16, dtype=torch.uint8, device="cuda")
    b = torch.zeros_like(a)
    try:
        comm.send_recv([(0, 1, a, b), (0, 1, a, b)])
    except smccl.SmcclError as e:
        assert "both go from rank 0 to rank 1" in str(e)
    else:
        raise AssertionError("duplicate (src, dst) accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

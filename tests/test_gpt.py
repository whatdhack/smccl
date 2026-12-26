"""GPT training step with TP x DP on smccl against a single-GPU reference.

16 ranks, 2 nodes of 8 by default (SMCCL_TEST_RANKS, SMCCL_TEST_LOCAL; SMCCL_TEST_MODE=green
puts every rank in its own green context): TP inside a node (one TP communicator per node), DP
across nodes (one DP communicator per localRank: ranks {r, r + 8}). Every
collective is a group call over all communicators of its split, one launch of
16 ranks.

Checks, fp32 with TF32 off:
  1. Step 1: the loss and every gradient (after the DP average) match the
     reference on every rank, which also checks that DP copies and replicated
     parameters stay identical.
  2. 100 AdamW steps: the TP x DP run must stay as close to the reference as a
     second correct fp32 run does. Training amplifies rounding differences
     (Adam scales even a gradient of pure rounding noise, such as the key bias's,
     to a full step), so two correct runs drift apart. The second run ("ref2")
     is the unsharded model computing each step's gradient as the average of the DP
     replicas' half batches: the same arithmetic as DP, on one GPU. TP x DP
     passes if its loss and weight differences from the reference are within
     DRIFT_FACTOR times ref2's.

Data: the bytes of tests/gpt_data.txt, character level (vocab 256). It is a fixed
copy of an earlier README.md, the text behind the published results. The
drift checks depend on the text, so the file must not change. Each step takes one
global batch; node d gets its d-th part, the reference gets all of it.

    python tests/test_gpt.py
"""
import copy
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402
from smccl.gpt import UnshardedGPT, DPGroup, GPTConfig, TPGPT  # noqa: E402
from smccl.tp import TPGroup  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

W = int(os.environ.get("SMCCL_TEST_RANKS", 16))     # ranks
LOCAL = int(os.environ.get("SMCCL_TEST_LOCAL", 8))  # ranks per node (TP size); DP size = W / LOCAL
MODE = os.environ.get("SMCCL_TEST_MODE", "coop")     # coop or green (smccl.Comm mode)
ASYNC = int(os.environ.get("SMCCL_TEST_ASYNC", "1"))  # async TP in this many chunks (> 1 implies SP)
SP = os.environ.get("SMCCL_TEST_SP", "0") == "1" or ASYNC > 1   # sequence parallelism in the TP communicators
DP = W // LOCAL
B = 8                            # sequences per node (DP replica); global batch DP * B
CFG = GPTConfig(vocab=256, block=128, n_layer=6, n_head=8, n_embd=512)
STEPS, LR = 100, 1e-3
GRAD_TOL = 1e-4                  # step 1: max |tp - ref| / max |ref| per parameter
LOSS_TOL = 1e-4                  # step 1: |tp - ref| / ref
DRIFT_FACTOR = 10                # training: TP x DP's drift from ref within 10x ref2's

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def data():
    with open(os.path.join(ROOT, "tests", "gpt_data.txt"), "rb") as f:
        return torch.tensor(list(f.read()), dtype=torch.long)


def batch(text, step):
    """Global batch for one step: idx, targets [DP * B, T]."""
    g = torch.Generator().manual_seed(1000 + step)
    T = CFG.block
    off = torch.randint(0, len(text) - T - 1, (DP * B,), generator=g)
    idx = torch.stack([text[o:o + T] for o in off])
    tgt = torch.stack([text[o + 1:o + T + 1] for o in off])
    return idx.cuda(), tgt.cuda()


def per_rank(t):
    """[DP * B, T] -> [W, B, T]: rank r gets node r // LOCAL's part."""
    return torch.stack([t[(r // LOCAL) * B:(r // LOCAL + 1) * B] for r in range(W)])


def node_loss(losses):
    """The global batch's loss from the per-rank losses [W]: the mean over DP replicas of each node's loss."""
    by_node = losses.detach().view(DP, LOCAL)
    return (by_node.sum(1) if SP else by_node[:, 0]).mean().item()


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def main():
    torch.manual_seed(0)
    comm = smccl.Comm(W, local_ranks=LOCAL, mode=MODE)
    tp = TPGroup(comm, comm.split(color=comm.node))
    dp = DPGroup(comm, comm.split(color=comm.local_rank))
    green = f", green contexts of {comm._green.sms[0]} SMs" if MODE == "green" else ""
    print(f"mode {MODE}{green}: {W} ranks: TP {tp.size} x DP {dp.size}; GPT {CFG.n_layer} layers, d {CFG.n_embd}, {CFG.n_head} heads, "
          f"T {CFG.block}, batch {B} per DP replica")

    ref = UnshardedGPT(CFG).cuda()
    model = TPGPT(CFG, tp, sequence_parallel=SP, async_chunks=ASYNC).cuda()
    model.load_unsharded(ref)
    if SP:
        print("sequence parallelism: all-gather / reduce-scatter along T inside each TP communicator"
              + (f"; async TP in {ASYNC} chunks on a communication stream" if ASYNC > 1 else ""))
    n_ref = sum(p.numel() for p in ref.parameters())
    print(f"reference parameters: {n_ref / 1e6:.1f} M")
    text = data()
    fails = 0

    # ---- step 1: loss and gradients
    idx, tgt = batch(text, 0)
    loss_ref = ref(idx, tgt)
    loss_ref.backward()
    losses = model(per_rank(idx), per_rank(tgt))
    losses.sum().backward()
    torch.cuda.synchronize()
    model.reduce_sp_grads()
    launches = dp.all_reduce_grads(model.parameters())
    tp.wait()
    by_node = losses.detach().view(DP, LOCAL)
    # Plain TP: every TP rank computes its node's loss. SP: each has its tokens' share; the node's loss is the sum.
    tp_same = True if SP else (by_node == by_node[:, :1]).all().item()
    loss_tp = node_loss(losses)
    loss_err = abs(loss_tp - loss_ref.item()) / loss_ref.item()
    print(f"\nstep 1: loss tp {loss_tp:.6f}  ref {loss_ref.item():.6f}  rel {loss_err:.1e}; "
          f"TP ranks of a node agree: {tp_same}; DP all-reduce: {launches} launches; "
          f"ranks per launch {tp.comms[0].last_launch()['ranks'] if MODE == 'coop' else '1 (green: per rank)'}")
    fails += loss_err > LOSS_TOL or not tp_same
    errs = sorted(((rel(t, f(ref)), name) for name, t, f in model.pairs(ref, grad=True)), reverse=True)
    print(f"gradients, worst 5 of {len(errs)}: " + "  ".join(f"{n} {e:.1e}" for e, n in errs[:5]))
    bad = [(n, e) for e, n in errs if e > GRAD_TOL]
    fails += len(bad)
    if bad:
        print("  FAIL:", bad)

    # ---- training: 100 AdamW steps from the same start
    ref.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    ref2 = copy.deepcopy(ref)
    opt_ref = torch.optim.AdamW(ref.parameters(), lr=LR, weight_decay=0.0)
    opt_ref2 = torch.optim.AdamW(ref2.parameters(), lr=LR, weight_decay=0.0)
    opt_tp = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    worst, worst2, t0 = 0.0, 0.0, time.time()
    print(f"\n{'step':>5} {'loss tp':>10} {'loss ref':>10} {'loss ref2':>10} {'tp vs ref':>10} {'ref2 vs ref':>12}")
    for step in range(STEPS):
        idx, tgt = batch(text, step)
        opt_ref.zero_grad(set_to_none=True)
        lr_ = ref(idx, tgt)
        lr_.backward()
        opt_ref.step()

        opt_ref2.zero_grad(set_to_none=True)
        l2 = sum(ref2(idx[d * B:(d + 1) * B], tgt[d * B:(d + 1) * B]) for d in range(DP)) / DP
        l2.backward()
        opt_ref2.step()

        opt_tp.zero_grad(set_to_none=True)
        lt = model(per_rank(idx), per_rank(tgt))
        lt.sum().backward()
        model.reduce_sp_grads()
        dp.all_reduce_grads(model.parameters())
        opt_tp.step()
        tp.wait()

        a = node_loss(lt)
        b, c = lr_.item(), l2.item()
        d, d2 = abs(a - b) / b, abs(c - b) / b
        worst, worst2 = max(worst, d), max(worst2, d2)
        if step % 10 == 0 or step == STEPS - 1:
            print(f"{step + 1:>5} {a:>10.5f} {b:>10.5f} {c:>10.5f} {d:>10.1e} {d2:>12.1e}")
    print(f"\nloss curves over {STEPS} steps ({time.time() - t0:.0f} s): worst relative difference from ref: "
          f"tp {worst:.1e}, ref2 {worst2:.1e}")
    fails += worst > DRIFT_FACTOR * max(worst2, LOSS_TOL)
    pairs = model.pairs(ref)
    tp_w = {n: rel(t, f(ref)) for n, t, f in pairs}
    ref2_w = {n: rel(f(ref2), f(ref)) for n, t, f in pairs}
    print(f"weights after {STEPS} steps, relative difference from ref (worst 6 for tp):")
    print(f"  {'parameter':<12} {'tp':>9} {'ref2':>9}")
    for n in sorted(tp_w, key=tp_w.get, reverse=True)[:6]:
        print(f"  {n:<12} {tp_w[n]:>9.1e} {ref2_w[n]:>9.1e}")
    over = [n for n in tp_w if tp_w[n] > DRIFT_FACTOR * max(ref2_w[n], 1e-6)]
    print(f"  median over all {len(tp_w)}: tp {sorted(tp_w.values())[len(tp_w) // 2]:.1e}, "
          f"ref2 {sorted(ref2_w.values())[len(ref2_w) // 2]:.1e}; parameters beyond {DRIFT_FACTOR}x ref2's: {len(over)}")
    if over:
        print("  FAIL:", over)
    fails += len(over)
    print(f"\n{fails} failures")
    return fails


def test_gpt_tp_dp():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

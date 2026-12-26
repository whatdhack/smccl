"""Pipeline-parallel GPT (smccl.pp.PPGPT) against the single-GPU reference.

Stages pass activations and gradients through smccl's point-to-point (NCCL's sendrecv.h);
the tied embedding's two copies are all-reduced between the first and last stage.

Checks, fp32 with TF32 off:
  0. Every schedule's plan, for many stage, chunk and microbatch counts, runs every rank's
     steps exactly once without getting stuck (no GPU).
  1. Step 1, for the interleaved 1F1B, 1F1B and GPipe schedules and several stage, chunk
     and microbatch counts: the loss and every parameter's gradient (stage copy against the
     unsharded parameter) match the reference.
  2. 30 AdamW steps (interleaved: 2 stages of 3 chunks, 4 microbatches): as in tests/test_gpt.py, the pipeline's
     drift from the reference must stay within DRIFT_FACTOR times that of a second correct
     run ("ref2": the unsharded model accumulating its gradient over the same microbatches),
     and the tied embedding's two copies must stay identical.

    python tests/test_gpt_pp.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smccl  # noqa: E402,F401
from smccl.gpt import UnshardedGPT, GPTConfig  # noqa: E402
from smccl.pp import PPGPT, plan, rank_ops  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODE = os.environ.get("SMCCL_TEST_MODE", "coop")  # coop or green (smccl.Comm mode)
CFG = GPTConfig(vocab=256, block=64, n_layer=6, n_head=4, n_embd=128)
B, T = 24, 64  # divisible by every microbatch count used (1, 2, 3, 4, 6, 8)
GRAD_TOL = 1e-4   # max |pp - ref| / max |ref| per parameter
LOSS_TOL = 1e-5
STEPS, LR, DRIFT_FACTOR = 30, 1e-3, 10
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def batches():
    with open(os.path.join(ROOT, "tests", "gpt_data.txt"), "rb") as f:
        d = torch.tensor(list(f.read()), dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    while True:
        i = torch.randint(0, len(d) - T - 1, (B,), generator=g)
        x = torch.stack([d[j:j + T] for j in i]).cuda()
        y = torch.stack([d[j + 1:j + T + 1] for j in i]).cuda()
        yield x, y


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def test_plans():
    n = 0
    for pp in range(1, 9):
        for M in (1, 2, 3, 4, 8, 16):
            cases = [("gpipe", 1), ("1f1b", 1)] + [("interleaved", v) for v in (2, 3, 4) if M % pp == 0]
            for sched, v in cases:
                rounds = plan(sched, pp, v, M)
                done = sorted((r,) + op for now, _ in rounds for r, op in now.items())
                want = sorted((r,) + op for r in range(pp) for op in rank_ops(sched, pp, v, M, r))
                assert done == want and len(set(done)) == 2 * pp * v * M, (sched, pp, v, M)
                n += 1
    print(f"plans: {n} (schedule, stages, chunks, microbatches) cases complete, every step once")


def check_step1(pp, M, sched="1f1b", v=1):
    torch.manual_seed(1)
    unsharded = UnshardedGPT(CFG).cuda()
    model = PPGPT(unsharded, pp, M, schedule=sched, chunks=v, comm=smccl.Comm(pp, mode=MODE))
    x, y = next(batches())
    loss_ref = unsharded(x, y)
    loss_ref.backward()
    model.zero_grad()
    loss = model.forward_backward(x, y)
    lerr = abs(loss.item() - loss_ref.item()) / loss_ref.item()
    # Per parameter, relative to its largest reference gradient, but at least 1e-3 of the model's
    # largest: the key biases' true gradient is zero (softmax ignores a shift shared by all keys),
    # so theirs is rounding noise, and microbatching changes the noise.
    gmax = max(q.grad.abs().max().item() for _, q in model.pairs(unsharded))
    gerr = max(((p.grad - q.grad).abs().max() / max(q.grad.abs().max().item(), 1e-3 * gmax)).item()
               for p, q in model.pairs(unsharded))
    ok = lerr < LOSS_TOL and gerr < GRAD_TOL
    print(f"{sched:11s} pp={pp} chunks={v} micro={M}: loss {loss.item():.6f} (ref {loss_ref.item():.6f}, rel {lerr:.1e}); "
          f"worst gradient rel {gerr:.1e} over {len(model.pairs(unsharded))} parameters  {'ok' if ok else 'FAIL'}")
    return ok


def test_step1():
    cases = [(1, 1, "1f1b", 1), (2, 1, "1f1b", 1), (2, 4, "1f1b", 1), (3, 4, "1f1b", 1), (6, 8, "1f1b", 1),
             (3, 4, "gpipe", 1),
             (1, 4, "interleaved", 2), (2, 2, "interleaved", 2), (2, 4, "interleaved", 3), (3, 6, "interleaved", 2),
             (2, 8, "interleaved", 2)]
    fails = [c for c in cases if not check_step1(*c)]
    assert not fails, fails


def test_training():
    pp, M, sched, v = 2, 4, "interleaved", 3
    torch.manual_seed(2)
    ref = UnshardedGPT(CFG).cuda()
    ref2 = UnshardedGPT(CFG).cuda()
    ref2.load_state_dict(ref.state_dict())
    model = PPGPT(ref, pp, M, schedule=sched, chunks=v, comm=smccl.Comm(pp, mode=MODE))
    o_ref = torch.optim.AdamW(ref.parameters(), lr=LR)
    o_ref2 = torch.optim.AdamW(ref2.parameters(), lr=LR)
    o_pp = torch.optim.AdamW(model.parameters(), lr=LR)
    data = batches()
    d_pp = d_ref2 = 0.0
    for step in range(STEPS):
        x, y = next(data)
        for o in (o_ref, o_ref2, o_pp):
            o.zero_grad(set_to_none=True)
        l_ref = ref(x, y)
        l_ref.backward()
        l_ref2 = sum(ref2(a, b) / M for a, b in zip(x.chunk(M), y.chunk(M)))
        l_ref2.backward()
        l_pp = model.forward_backward(x, y)
        o_ref.step()
        o_ref2.step()
        o_pp.step()
        d_pp = max(d_pp, abs(l_pp.item() - l_ref.item()))
        d_ref2 = max(d_ref2, abs(l_ref2.item() - l_ref.item()))
    w_pp = max(rel(p, q) for p, q in model.pairs(ref))
    w_ref2 = max(rel(p, q) for p, q in zip(ref2.parameters(), ref.parameters()))
    tied = torch.equal(model.first_chunk.wte.weight, model.last_chunk.head.weight)
    print(f"{STEPS} steps, {sched} pp={pp} chunks={v} micro={M}: final loss pp {l_pp.item():.4f} ref {l_ref.item():.4f}; "
          f"max loss diff pp {d_pp:.2e} ref2 {d_ref2:.2e}; weight diff pp {w_pp:.2e} ref2 {w_ref2:.2e}; "
          f"tied copies identical: {tied}")
    assert tied, "tied embedding copies diverged"
    assert d_pp <= DRIFT_FACTOR * max(d_ref2, 1e-6), "loss drift"
    assert w_pp <= DRIFT_FACTOR * max(w_ref2, 1e-6), "weight drift"


if __name__ == "__main__":
    test_plans()
    test_step1()
    test_training()
    print("PASSED")

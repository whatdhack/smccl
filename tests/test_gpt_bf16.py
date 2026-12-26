"""The GPT TP x DP step in bf16 on smccl, against the fp32 reference.

Settings, data and model are those of tests/test_gpt.py (16 ranks, TP 8 x DP 2;
SMCCL_TEST_RANKS, SMCCL_TEST_LOCAL, SMCCL_TEST_MODE), except the learning rate.
bf16 as in Megatron: model parameters, activations and every TP collective
(all-reduce in forward and backward) in bf16; fp32 main parameters for AdamW;
the DP gradient all-reduce in fp32 (on the main gradients) or in bf16 (on the
model's); cross-entropy in fp32.

bf16 alone moves a run far from the fp32 reference, so the yardstick is the
spread of equally valid bf16 runs on one GPU without collectives, the unsharded
model with the same main-parameter scheme ("twins"):
  unsharded  the global batch at once
  halves     the mean of the DP replicas' half-batch losses (DP's arithmetic,
             as ref2 in tests/test_gpt.py)
  nudged     initial bf16 weights one ulp up at every other element (reported
             only: it changes the starting point, which TP x DP does not)
TP x DP in bf16 passes if its difference from the fp32 reference is within
FACTOR times the larger of unsharded's and halves', for the step-1 loss, every parameter's
step-1 gradient (after the DP average), the loss curve over 100 AdamW steps,
and every parameter after them. Runs: ring with the DP all-reduce in fp32,
tree with it in fp32, ring with it in bf16.

Learning rate 3e-4 instead of test_gpt.py's 1e-3: at 1e-3 this model has a
loss spike near step 40, and a one-ulp change decides whether a bf16 run hits
it (the nudged twin spikes to a loss of 7 and ends at 3.44 against 3.10 for
the plain twin), so a 100-step curve says nothing about the collectives.

    python tests/test_gpt_bf16.py
"""
import copy
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import smccl  # noqa: E402
import test_gpt as t  # noqa: E402  (settings, data)
from smccl.gpt import UnshardedGPT, DPGroup, MainParams, TPGPT, train_step  # noqa: E402
from smccl.tp import TPGroup  # noqa: E402

LR = 3e-4
FACTOR = 3
FLOOR = 1e-3   # relative differences below this count as this (per-parameter checks)
RUNS = [("ring", "fp32"), ("tree", "fp32"), ("ring", "bf16")]
TWINS = ["unsharded", "halves", "nudged"]
YARDSTICK = ["unsharded", "halves"]   # twins that differ from fp32 in arithmetic only
BF16 = torch.bfloat16


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def shadow(fp32_model, main):
    """fp32_model holding the fp32 main parameters (and their gradients) of a bf16 model of the same layout."""
    for p, m in zip(fp32_model.parameters(), main.main):
        p.data = m.data
        p.grad = m.grad
    return fp32_model


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def unsharded_run(init, text, twin=None):
    """fp32 reference (twin None) or a bf16 twin: (step-1 loss, fp32 model with step-1 gradients, losses, final fp32 model)."""
    m = UnshardedGPT(t.CFG).cuda()
    m.load_state_dict(init)
    main = None
    if twin is not None:
        m = m.to(BF16)
        if twin == "nudged":
            with torch.no_grad():
                for p in m.parameters():
                    e = p.view(-1)[::2]
                    e.copy_((e.view(torch.int16) + 1).view(BF16))
        main = MainParams(m)
    params = main.main if main else list(m.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

    def loss_fn(idx, tgt):
        if twin == "halves":
            return sum(m(idx[d * t.B:(d + 1) * t.B], tgt[d * t.B:(d + 1) * t.B]) for d in range(t.DP)) / t.DP
        return m(idx, tgt)
    idx, tgt = t.batch(text, 0)
    loss1 = loss_fn(idx, tgt)
    loss1.backward()
    if main:
        main.grads_to_main()
    g1 = UnshardedGPT(t.CFG).cuda()
    for p, q in zip(g1.parameters(), params if main else m.parameters()):
        p.grad = q.grad.detach().float().clone()
    if main:
        main.zero_grad()
    else:
        m.zero_grad(set_to_none=True)
    losses = []
    for step in range(t.STEPS):
        idx, tgt = t.batch(text, step)
        losses.append(train_step(m, lambda: loss_fn(idx, tgt), opt, main=main).item())
    final = shadow(UnshardedGPT(t.CFG).cuda(), main) if main else m
    return loss1.item(), g1, losses, final


def tp_run(init, text, algo, grad_reduce):
    W, LOCAL, DP = t.W, t.LOCAL, t.DP
    comm = smccl.Comm(W, local_ranks=LOCAL, mode=t.MODE)
    tp = TPGroup(comm, comm.split(color=comm.node), algo=algo)
    dp = DPGroup(comm, comm.split(color=comm.local_rank), algo=algo)
    d0 = UnshardedGPT(t.CFG).cuda()
    d0.load_state_dict(init)
    model = TPGPT(t.CFG, tp).cuda()
    model.load_unsharded(d0)
    model = model.to(BF16)
    main = MainParams(model)
    opt = torch.optim.AdamW(main.main, lr=LR, weight_decay=0.0)

    idx, tgt = t.batch(text, 0)
    losses = model(t.per_rank(idx), t.per_rank(tgt))
    losses.sum().backward()
    if grad_reduce == "bf16":
        dp.all_reduce_grads(model.parameters())
    main.grads_to_main()
    if grad_reduce == "fp32":
        dp.all_reduce_grads(main.main)
    tp.wait()
    loss1 = losses.detach().view(DP, LOCAL)[:, 0].mean().item()
    g1 = shadow(TPGPT(t.CFG, tp).cuda(), main)
    g1 = [(n, x.detach().clone()) for n, x, _ in g1.pairs(d0, grad=True)]
    main.zero_grad()
    curve = []
    for step in range(t.STEPS):
        idx, tgt = t.batch(text, step)
        lt = train_step(model, lambda: model(t.per_rank(idx), t.per_rank(tgt)).sum(), opt, dp=dp, main=main,
                        grad_reduce=grad_reduce)
        tp.wait()
        curve.append(lt.item() / W)        # mean over ranks = mean over DP replicas
    final = shadow(TPGPT(t.CFG, tp).cuda(), main)
    comm.close()
    return loss1, g1, curve, final


def main():
    torch.manual_seed(0)
    text = t.data()
    init = copy.deepcopy(UnshardedGPT(t.CFG).cuda().state_dict())
    print(f"mode {t.MODE}: {t.W} ranks: TP {t.LOCAL} x DP {t.DP}; GPT {t.CFG.n_layer} layers, d {t.CFG.n_embd}; "
          f"bf16 against fp32, {t.STEPS} AdamW steps at lr {LR}; pass: within {FACTOR}x the yardstick twins")
    t0 = time.time()
    l_ref, g_ref, c_ref, w_ref = unsharded_run(init, text)
    twins = {k: unsharded_run(init, text, k) for k in TWINS}
    print(f"fp32 reference and {len(twins)} bf16 twins: {time.time() - t0:.0f} s")

    def drift(curve):
        return max(abs(a - b) / b for a, b in zip(curve, c_ref))

    # Per-parameter yardsticks: the largest twin difference from fp32 (names in TPGPT's layout).
    layout_comm = smccl.Comm(t.W, local_ranks=t.LOCAL)
    probe = TPGPT(t.CFG, TPGroup(layout_comm, layout_comm.split(color=layout_comm.node))).cuda()
    names = [n for n, _, _ in probe.pairs(g_ref, grad=True)]
    layout_g = {n: f for n, _, f in probe.pairs(g_ref, grad=True)}
    layout_w = {n: f for n, _, f in probe.pairs(w_ref)}
    ys = [twins[k] for k in YARDSTICK]
    tw_l1 = max(abs(tw[0] - l_ref) / l_ref for tw in ys)
    tw_curve = max(drift(tw[2]) for tw in ys)
    tw_g = {n: max(rel(layout_g[n](tw[1]), layout_g[n](g_ref)) for tw in ys) for n in names}
    tw_w = {n: max(rel(layout_w[n](tw[3]), layout_w[n](w_ref)) for tw in ys) for n in names}
    print(f"yardstick ({' and '.join(YARDSTICK)}) vs fp32: step-1 loss {tw_l1:.1e}; loss curve {tw_curve:.1e}; "
          f"all twins' loss curves "
          f"({', '.join(f'{k} {drift(v[2]):.1e}' for k, v in twins.items())}); final loss "
          f"{', '.join(f'{k} {v[2][-1]:.4f}' for k, v in twins.items())}, fp32 {c_ref[-1]:.4f}")

    fails = 0
    curves = {"fp32": c_ref, **{f"twin {k}": v[2] for k, v in twins.items()}}
    for algo, grad_reduce in RUNS:
        t0 = time.time()
        l1, g1, curve, final = tp_run(init, text, algo, grad_reduce)
        curves[f"tp {algo}/{grad_reduce}"] = curve
        e_l1 = abs(l1 - l_ref) / l_ref
        e_g = {n: rel(x, layout_g[n](g_ref)) for n, x in g1}
        e_w = {n: rel(x, layout_w[n](w_ref)) for n, x, _ in final.pairs(w_ref)}
        e_c = drift(curve)
        bad_g = [n for n in names if e_g[n] > FACTOR * max(tw_g[n], FLOOR)]
        bad_w = [n for n in names if e_w[n] > FACTOR * max(tw_w[n], FLOOR)]
        ok = e_l1 <= FACTOR * max(tw_l1, 1e-4) and e_c <= FACTOR * tw_curve and not bad_g and not bad_w
        fails += not ok
        print(f"\nTP x DP bf16, {algo}, DP all-reduce in {grad_reduce} ({time.time() - t0:.0f} s): {'ok' if ok else 'FAIL'}")
        print(f"  step-1 loss vs fp32 {e_l1:.1e} (twins {tw_l1:.1e})")
        print(f"  step-1 gradients vs fp32: median {median(e_g.values()):.1e} (twins {median(tw_g.values()):.1e}); "
              f"worst against the twins {max(names, key=lambda n: e_g[n] / max(tw_g[n], FLOOR))}; "
              f"beyond {FACTOR}x: {bad_g or 'none'}")
        print(f"  loss curve vs fp32 {e_c:.1e} (twins {tw_curve:.1e}); final loss {curve[-1]:.4f}")
        print(f"  weights vs fp32 after {t.STEPS} steps: median {median(e_w.values()):.1e} "
              f"(twins {median(tw_w.values()):.1e}); beyond {FACTOR}x: {bad_w or 'none'}")
    print(f"\n{'step':>5} " + " ".join(f"{k:>16}" for k in curves))
    for s in list(range(0, t.STEPS, 20)) + [t.STEPS - 1]:
        print(f"{s + 1:>5} " + " ".join(f"{v[s]:>16.4f}" for v in curves.values()))
    print(f"\n{fails} failures")
    return fails


def test_gpt_bf16():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)

"""One process per rank: the GPT TP x DP step as W processes under MPS.

Each rank is a process of its own holding only its own tensors, as in an
ordinary NCCL program, and talks through smccl's NCCL API layer
(libsmccl_nccl.so, SMCCL_PROCS=1): ncclCommInitRank, ncclCommSplit by node
(TP) and by localRank (DP), ncclAllReduce on its own stream. The model code is
the same as in tests/test_gpt.py (smccl.gpt.TPGPT, with a rank dimension of 1).

Settings and pass criteria are those of tests/test_gpt.py (SMCCL_TEST_RANKS,
SMCCL_TEST_LOCAL): step 1 matches the unsharded reference on every rank, and over
100 AdamW steps the loss curve and weights drift from the reference no more
than DRIFT_FACTOR times a second correct fp32 run (ref2) does.

Flow: a reference process trains the unsharded reference and ref2 and saves their
step-1 gradients, losses and weights; then W worker processes run under a
private MPS daemon (SMCCL_PPR_MPS=0 to skip MPS), each comparing its own rank
with the reference; this process prints the summary.

    python tests/test_gpt_ppr.py
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


GRAPH = os.environ.get("SMCCL_TEST_GRAPH", "0") == "1"   # train by replaying one CUDA graph per rank


def settings():
    import test_gpt as t  # shared settings (W, LOCAL, B, CFG, STEPS, LR, tolerances) and data
    return t


# ----------------------------------------------------------------------------- reference process


def run_reference(path):
    import torch
    from smccl.gpt import UnshardedGPT
    t = settings()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    ref = UnshardedGPT(t.CFG).cuda()
    init = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
    text = t.data()
    idx, tgt = t.batch(text, 0)
    loss1 = ref(idx, tgt)
    loss1.backward()
    grads = {n: p.grad.detach().cpu().clone() for n, p in ref.named_parameters()}
    ref.zero_grad(set_to_none=True)
    ref2 = copy.deepcopy(ref)
    opt, opt2 = (torch.optim.AdamW(m.parameters(), lr=t.LR, weight_decay=0.0) for m in (ref, ref2))
    losses, losses2 = [], []
    for step in range(t.STEPS):
        idx, tgt = t.batch(text, step)
        opt.zero_grad(set_to_none=True)
        a = ref(idx, tgt)
        a.backward()
        opt.step()
        opt2.zero_grad(set_to_none=True)
        b = sum(ref2(idx[d * t.B:(d + 1) * t.B], tgt[d * t.B:(d + 1) * t.B]) for d in range(t.DP)) / t.DP
        b.backward()
        opt2.step()
        losses.append(a.item())
        losses2.append(b.item())
    torch.save(dict(init=init, loss1=loss1.item(), grads=grads, losses=losses, losses2=losses2,
                    final={k: v.detach().cpu() for k, v in ref.state_dict().items()},
                    final2={k: v.detach().cpu() for k, v in ref2.state_dict().items()}), path)


# ----------------------------------------------------------------------------- worker (one rank)


def run_worker(rank, ref_path, out_path):
    import torch
    from smccl import nccl
    from smccl.gpt import UnshardedGPT, TPGPT
    t = settings()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    W, LOCAL = t.W, t.LOCAL
    node, local = rank // LOCAL, rank % LOCAL
    comm = nccl.Comm.init(W, rank)
    tp = nccl.NcclTP(comm.split(color=node, key=rank, n_ranks=LOCAL, rank=local))
    dp = nccl.NcclDP(comm.split(color=local, key=rank, n_ranks=W // LOCAL, rank=node))

    R = torch.load(ref_path)
    unsharded = UnshardedGPT(t.CFG).cuda()
    unsharded.load_state_dict(R["init"])
    model = TPGPT(t.CFG, tp, sequence_parallel=t.SP, async_chunks=t.ASYNC).cuda()
    model.load_unsharded(unsharded)
    text = t.data()
    mine = slice(node * t.B, (node + 1) * t.B)

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()

    # step 1
    idx, tgt = t.batch(text, 0)
    loss = model(idx[mine].unsqueeze(0), tgt[mine].unsqueeze(0))
    loss.sum().backward()
    model.reduce_sp_grads()
    dp.all_reduce_grads(model.parameters())
    torch.cuda.synchronize()
    for n, p in unsharded.named_parameters():
        p.grad = R["grads"][n].cuda()
    grad_errs = {name: rel(x, f(unsharded)) for name, x, f in model.pairs(unsharded, grad=True)}

    # training
    model.zero_grad(set_to_none=True)
    graph = None
    if GRAPH:
        # Forward, backward and the gradient collectives as one CUDA graph, replayed every step. The
        # capture's warm-up iterations run forward and backward only (no optimizer step), so training
        # starts from the same weights. A fresh model: step 1 ran eagerly on the default stream, and
        # PyTorch's gradient accumulators would keep that stream, which capture rejects.
        from smccl.gpt import capture_step
        model = TPGPT(t.CFG, tp, sequence_parallel=t.SP, async_chunks=t.ASYNC).cuda()
        model.load_unsharded(unsharded)
        idx, tgt = t.batch(text, 0)
        s_idx, s_tgt = idx[mine].unsqueeze(0).clone(), tgt[mine].unsqueeze(0).clone()
        graph, g_loss = capture_step(model, dp, s_idx, s_tgt)
    opt = torch.optim.AdamW(model.parameters(), lr=t.LR, weight_decay=0.0)
    losses, times = [], []
    for step in range(t.STEPS):
        idx, tgt = t.batch(text, step)
        torch.cuda.synchronize()
        t0 = time.time()
        if graph is not None:
            s_idx.copy_(idx[mine].unsqueeze(0))
            s_tgt.copy_(tgt[mine].unsqueeze(0))
            graph.replay()
            opt.step()
            losses.append(g_loss.item())
            times.append(time.time() - t0)
            continue
        opt.zero_grad(set_to_none=True)
        lt = model(idx[mine].unsqueeze(0), tgt[mine].unsqueeze(0))
        lt.sum().backward()
        model.reduce_sp_grads()
        dp.all_reduce_grads(model.parameters())
        opt.step()
        losses.append(lt.item())          # synchronizes
        times.append(time.time() - t0)
    for name, d in (("final", R["final"]),):
        unsharded.load_state_dict(d)
    param_errs = {name: rel(x, f(unsharded)) for name, x, f in model.pairs(unsharded)}
    tp.comm.destroy()
    dp.comm.destroy()
    comm.destroy()
    json.dump(dict(rank=rank, loss1=loss.item(), grad_errs=grad_errs, losses=losses, param_errs=param_errs,
                   step_ms=1e3 * sorted(times[10:])[len(times[10:]) // 2]), open(out_path, "w"))


# ----------------------------------------------------------------------------- driver


class Mps:
    """A private MPS daemon for the workers (its own short pipe directory)."""

    def __init__(self, on):
        self.on, self.dir, self.env = on, None, {}

    def __enter__(self):
        if self.on:
            self.dir = tempfile.mkdtemp(prefix="mps", dir=os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
            os.makedirs(f"{self.dir}/p")
            os.makedirs(f"{self.dir}/l")
            self.env = {"CUDA_MPS_PIPE_DIRECTORY": f"{self.dir}/p", "CUDA_MPS_LOG_DIRECTORY": f"{self.dir}/l"}
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env={**os.environ, **self.env}, check=True)
            time.sleep(1)
        return self

    def __exit__(self, *exc):
        if self.on:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env={**os.environ, **self.env},
                           capture_output=True)
            time.sleep(1)
            shutil.rmtree(self.dir, ignore_errors=True)
        return False


def main():
    t = settings()
    W, LOCAL, DP = t.W, t.LOCAL, t.DP
    work = tempfile.mkdtemp(prefix="ppr_", dir=os.path.join(ROOT, "build"))
    ref_path = os.path.join(work, "ref.pt")
    me = os.path.abspath(__file__)
    t0 = time.time()
    subprocess.run([sys.executable, me, "--reference", ref_path], check=True)
    print(f"process per rank: {W} processes, TP {LOCAL} x DP {DP}{', sequence parallel' if t.SP else ''}; GPT {t.CFG.n_layer} layers, d {t.CFG.n_embd}; "
          f"reference trained in {time.time() - t0:.0f} s")
    use_mps = os.environ.get("SMCCL_PPR_MPS", "1") != "0"
    fails = 0
    with Mps(use_mps) as mps:
        env = {**os.environ, **mps.env, "SMCCL_PROCS": "1", "NCCL_COMM_ID": f"smccl:ppr{os.getpid()}"}
        if GRAPH:
            env["SMCCL_CAPTURE_ARGS"] = "4096"
        t0 = time.time()
        procs = [subprocess.Popen([sys.executable, me, "--worker", str(r), ref_path, os.path.join(work, f"r{r}.json")],
                                  env=env) for r in range(W)]
        codes = []
        for p in procs:
            try:
                codes.append(p.wait(timeout=1800))
            except subprocess.TimeoutExpired:
                codes.append(-1)
        if any(codes):
            for p in procs:
                if p.poll() is None:
                    p.kill()
            print(f"worker exit codes: {codes}")
            return 1
        wall = time.time() - t0
    import torch
    R = torch.load(ref_path)
    res = [json.load(open(os.path.join(work, f"r{r}.json"))) for r in range(W)]
    shutil.rmtree(work, ignore_errors=True)

    # step 1
    # Each rank's loss is its node's half batch (with SP: its tokens' share, summed over the node's TP ranks);
    # the reference loss is the mean over the DP replicas.
    def node_loss(n, key, s=None):
        get = (lambda x: x[key]) if s is None else (lambda x: x[key][s])  # noqa: E731
        ranks = range(n * LOCAL, (n + 1) * LOCAL) if t.SP else [n * LOCAL]
        return sum(get(res[r]) for r in ranks)
    l1 = sum(node_loss(n, "loss1") for n in range(DP)) / DP
    loss_err = abs(l1 - R["loss1"]) / R["loss1"]
    gworst = max((e, n, x["rank"]) for x in res for n, e in x["grad_errs"].items())
    print(f"\nstep 1: loss ppr (mean over DP replicas) {l1:.6f}, ref {R['loss1']:.6f} (rel {loss_err:.1e}); "
          f"worst gradient {gworst[1]} on rank {gworst[2]}: {gworst[0]:.1e}")
    fails += loss_err > t.LOSS_TOL or gworst[0] > t.GRAD_TOL

    # loss curves: TP ranks of a node agree; the DP mean of their losses against the reference
    agree = t.SP or all(res[n * LOCAL + i]["losses"] == res[n * LOCAL]["losses"] for n in range(DP) for i in range(LOCAL))
    curve = [sum(node_loss(n, "losses", s) for n in range(DP)) / DP for s in range(t.STEPS)]
    worst = max(abs(a - b) / b for a, b in zip(curve, R["losses"]))
    worst2 = max(abs(a - b) / b for a, b in zip(R["losses2"], R["losses"]))
    print(f"TP ranks of each node give identical losses: {agree}")
    print(f"{'step':>5} {'loss ppr':>10} {'loss ref':>10} {'loss ref2':>10}")
    for s in list(range(0, t.STEPS, 10)) + [t.STEPS - 1]:
        print(f"{s + 1:>5} {curve[s]:>10.5f} {R['losses'][s]:>10.5f} {R['losses2'][s]:>10.5f}")
    print(f"loss curves: worst relative difference from ref: ppr {worst:.1e}, ref2 {worst2:.1e}")
    fails += (not agree) + (worst > t.DRIFT_FACTOR * max(worst2, t.LOSS_TOL))

    # weights after training, against ref2's drift per parameter
    from smccl.gpt import UnshardedGPT
    from smccl.tp import TPGroup  # noqa: F401  (only for the layout of names)
    d1, d2 = UnshardedGPT(t.CFG), UnshardedGPT(t.CFG)
    d1.load_state_dict(R["final"])
    d2.load_state_dict(R["final2"])

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()
    ref2_drift = {}
    for (n, p1), (_, p2) in zip(d1.named_parameters(), d2.named_parameters()):
        ref2_drift[n] = rel(p2, p1)
    tp_w = {}
    for x in res:
        for n, e in x["param_errs"].items():
            tp_w[n] = max(tp_w.get(n, 0), e)
    # parameter names differ between the models (TPGPT pairs vs unsharded names): compare medians and the worst
    med = sorted(tp_w.values())[len(tp_w) // 2]
    med2 = sorted(ref2_drift.values())[len(ref2_drift) // 2]
    print(f"weights after {t.STEPS} steps: worst {max(tp_w, key=tp_w.get)} {max(tp_w.values()):.1e} "
          f"(ref2's worst {max(ref2_drift.values()):.1e}); median ppr {med:.1e}, ref2 {med2:.1e}")
    fails += max(tp_w.values()) > t.DRIFT_FACTOR * max(ref2_drift.values()) or med > t.DRIFT_FACTOR * max(med2, 1e-6)

    steps = sorted(x["step_ms"] for x in res)
    tokens = DP * t.B * t.CFG.block
    print(f"\nstep time (median over steps 11-{t.STEPS}, slowest rank): {steps[-1]:.1f} ms, "
          f"{tokens / (steps[-1] / 1e3):.0f} tokens/s; workers' wall time {wall:.0f} s; MPS {'on' if use_mps else 'off'}")
    print(f"\n{fails} failures")
    return fails


def test_gpt_ppr():
    assert main() == 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reference":
        run_reference(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        sys.exit(1 if main() else 0)

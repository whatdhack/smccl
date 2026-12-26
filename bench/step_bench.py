"""Training-step benchmark for every TP variant, measured the same way.

    python bench/step_bench.py                          # cooperative mode, fp32, all variants
    python bench/step_bench.py --mode ppr               # one process per rank under MPS
    python bench/step_bench.py --dtype bf16 --json out.json

The model, batch, ranks and launch mode are fixed for all variants (defaults:
tests/test_gpt.py's GPT, 16 ranks as TP 8 x DP 2, 8 sequences of 128 tokens per
DP replica). A step is forward, backward, the DP gradient all-reduce and the
AdamW update. Each variant runs three times with the same inputs:

  plain         step time; tokens/s = tokens per step / step time
  timed         CUDA events around every collective on its stream: collective
                time per step and calls per step
  compute-only  every collective skipped: a TP all-reduce returns its input,
                a DP bucket keeps its output buffer as allocated (the result
                is wrong; the time is that of the compute alone)

and reports exposed communication = step - compute-only, and hidden =
1 - exposed / collective time: the share of the collectives' GPU time that is
not on the step's critical path. A variant without overlap still hides some
when the GPU would otherwise wait for the host (host issue time close to the
step time); hidden is negative when the collectives also slow the work around
them. GEMM slowdown (GEMM time while collectives run against alone) applies to
variants that overlap and is reported by them. Times are medians over --steps steps after --warmup steps; in ppr mode,
the slowest rank's.

Variants (VARIANTS):
  unsharded     the reference: one model, the whole global batch, no collectives
  tp_allreduce  Megatron TP, 2 all-reduces per layer in forward and 2 in
                backward over the TP communicators; DP gradient all-reduce
  tp_sp         sequence parallelism: per layer 2 all-gathers and 2
                reduce-scatters along T in forward, the reverse in backward,
                plus one TP all-reduce of the token-part gradients; DP as above
  tp_async      tp_sp with every all-gather + matmul and matmul +
                reduce-scatter split into --chunks chunks along the batch, the
                collectives on a communication stream overlapping the matmuls
                (calls per step: tp_sp's 48 TP calls times --chunks)

Modes:
  --nccl LIB  with --mode ppr: the same processes on one GPU each (rank r on
        GPU r) through the real NCCL library LIB instead of smccl, without MPS:
        the multi-GPU reference for the ppr rows. --nccl-match pins NCCL to
        smccl's settings (--algo, --proto, --channels, NVLS off); without it
        NCCL's tuner chooses.
  coop  one process, ranks batched as [W, ...] tensors, one cooperative launch
        per group call (smccl.Comm, mode="coop")
  ppr   one process per rank under a private MPS daemon, through smccl's NCCL
        API layer; each rank's process may use 100 / W percent of the SMs
        (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, --pct), as one GPU per rank. The
        unsharded reference runs as one process on the whole GPU.

Absolute times are not those of W GPUs: one GPU does the work of all ranks.
Compare variants within one mode and SM share.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

VARIANTS = ["unsharded", "tp_allreduce", "tp_sp", "tp_async"]
DTYPES = {"fp32": "float32", "bf16": "bfloat16"}


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


# ----------------------------------------------------------------------------- collective probes


class Probe:
    """Wraps a collective call: plain, timed with CUDA events, or replaced by a copy (compute-only)."""

    def __init__(self, kind):
        import torch
        self.torch, self.kind = torch, kind
        self.events, self.calls = [], 0

    def __call__(self, run, x, out, stream=None):
        """Run the collective run() (x -> out) on stream (default: current), unless compute-only; False if skipped."""
        self.calls += 1
        if self.kind == "noop":
            return False
        if self.kind == "timed":
            s = stream or self.torch.cuda.current_stream()
            a, b = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(enable_timing=True)
            a.record(s)
            run()
            b.record(s)
            self.events.append((a, b))
            return True
        run()
        return True

    def step_start(self):
        self.events, self.calls = [], 0

    def step_end(self):
        """(collective ms, calls) of the step; call after synchronizing."""
        return sum(a.elapsed_time(b) for a, b in self.events), self.calls


def probed_groups(tp_cls, dp_cls, probe):
    """Subclasses of a TP group class and a DP group class whose collectives go through probe."""
    import torch

    # Compute-only: TP returns its input as the result; DP leaves the bucket's
    # output buffer as allocated (wrong values, same work around it).
    class TP(tp_cls):
        def all_reduce(self, x):
            x = x.contiguous()
            out = torch.empty_like(x)
            return out if probe(lambda: self._raw_all_reduce(x, out), x, out) else x

        def all_gather(self, x, stream=None):          # [W, ...] -> [W, size, ...]
            x = x.contiguous()
            out = torch.empty(x.shape[0], self.size, *x.shape[1:], dtype=x.dtype, device=x.device)
            probe(lambda: self._raw_all_gather(x, out, stream), x, out, stream)
            return out

        def reduce_scatter(self, x, stream=None):      # [W, size, ...] -> [W, ...]
            x = x.contiguous()
            out = torch.empty(x.shape[0], *x.shape[2:], dtype=x.dtype, device=x.device)
            probe(lambda: self._raw_reduce_scatter(x, out, stream), x, out, stream)
            return out

    class DP(dp_cls):
        def _all_reduce(self, flat, out):
            flat = flat.contiguous()
            probe(lambda: super(DP, self)._all_reduce(flat, out), flat, out)

    return TP, DP


# ----------------------------------------------------------------------------- one run of steps


def config(args):
    from smccl.gpt import GPTConfig
    return GPTConfig(vocab=256, block=args.block, n_layer=args.layers, n_head=args.heads, n_embd=args.embd)


def batches(args, n):
    import torch
    g = torch.Generator().manual_seed(1234)
    dp = args.ranks // args.local
    shape = (n, dp * args.batch, args.block)
    idx = torch.randint(0, 256, shape, generator=g)
    tgt = torch.randint(0, 256, shape, generator=g)
    return idx.cuda(), tgt.cuda()


def time_steps(step, probe, n_warm, n_steps):
    """Run step(i) n_warm + n_steps times; per step after warm-up: (wall ms, collective ms, calls, host ms).

    host ms: until step(i) returns, before waiting for the GPU (the time to issue the step's work).
    """
    import torch
    out = []
    for i in range(n_warm + n_steps):
        probe.step_start()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step(i)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0)
        coll_ms, calls = probe.step_end()
        if i >= n_warm:
            out.append((ms, coll_ms, calls, 1e3 * (t1 - t0)))
    return out


def setup_torch(dtype):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    return getattr(torch, DTYPES[dtype])


def optimizer(model, dt):
    """(AdamW, MainParams or None): bf16 models train fp32 main parameters (smccl.gpt.MainParams)."""
    import torch
    from smccl.gpt import MainParams
    main = MainParams(model) if dt == torch.bfloat16 else None
    return torch.optim.AdamW(main.main if main else model.parameters(), lr=1e-3, weight_decay=0.0), main


def run_unsharded(args, kind):
    from smccl.gpt import UnshardedGPT, train_step
    dt = setup_torch(args.dtype)
    probe = Probe(kind)
    model = UnshardedGPT(config(args)).cuda().to(dt)
    opt, main = optimizer(model, dt)
    idx, tgt = batches(args, args.warmup + args.steps)

    def step(i):
        train_step(model, lambda: model(idx[i], tgt[i]), opt, main=main)
    return time_steps(step, probe, args.warmup, args.steps)


def run_coop(args, variant, kind):
    import torch
    import smccl
    from smccl.gpt import DPGroup, TPGPT, train_step
    from smccl.tp import TPGroup
    dt = setup_torch(args.dtype)
    probe = Probe(kind)
    TP, DP = probed_groups(TPGroup, DPGroup, probe)
    TP._raw_all_reduce = lambda self, x, out: smccl.all_reduce(self.comms, x, out, algo=self.algo,
                                                               proto=self.proto)
    TP._raw_all_gather = lambda self, x, out, stream=None: smccl.all_gather(
        self.comms, x.view(self.world, -1), out.view(self.world, -1), algo=self.algo, proto=self.proto, stream=stream)
    TP._raw_reduce_scatter = lambda self, x, out, stream=None: smccl.reduce_scatter(
        self.comms, x.view(self.world, -1), out.view(self.world, -1), algo=self.algo, proto=self.proto, stream=stream)
    comm = smccl.Comm(args.ranks, local_ranks=args.local, n_channels=args.channels)
    tp = TP(comm, comm.split(color=comm.node), algo=args.algo, proto=args.proto)
    dp = DP(comm, comm.split(color=comm.local_rank), algo=args.algo, proto=args.proto)
    model = TPGPT(config(args), tp, sequence_parallel=variant in ("tp_sp", "tp_async"),
                  async_chunks=args.chunks if variant == "tp_async" else 1).cuda().to(dt)
    opt, main = optimizer(model, dt)
    idx, tgt = batches(args, args.warmup + args.steps)
    W, L, B = args.ranks, args.local, args.batch

    def per_rank(t):
        return torch.stack([t[(r // L) * B:(r // L + 1) * B] for r in range(W)])

    def step(i):
        train_step(model, lambda: model(per_rank(idx[i]), per_rank(tgt[i])).sum(), opt, dp=dp, main=main,
                   grad_reduce=args.grad_reduce)
    res = time_steps(step, probe, args.warmup, args.steps)
    tp.wait()
    return res


def graph_step(args, model, opt, main, dp, idx, tgt, mine):
    """Forward, backward, the SP gradient sum and the DP all-reduce in one CUDA graph (smccl.gpt.capture_step).

    Each step copies its batch into the graph's static inputs, replays the
    graph and runs the optimizer eagerly. The DP all-reduce is on the model's
    gradients (--grad-reduce bf16 for bf16 models). Needs smccl's capture pool
    (SMCCL_CAPTURE_ARGS, set by run_ppr with --graph).
    """
    from smccl.gpt import capture_step
    s_idx = idx[0][mine].unsqueeze(0).clone()
    s_tgt = tgt[0][mine].unsqueeze(0).clone()
    graph, _ = capture_step(model, dp, s_idx, s_tgt)

    def step(i):
        s_idx.copy_(idx[i][mine].unsqueeze(0))
        s_tgt.copy_(tgt[i][mine].unsqueeze(0))
        graph.replay()
        if main is None:
            opt.step()
        else:
            main.grads_to_main()
            opt.step()
            main.to_model()
    return step


def run_ppr_rank(args, variant, kind, rank):
    import torch
    if args.nccl:
        torch.cuda.set_device(rank % torch.cuda.device_count())   # real NCCL: one GPU per rank
    from smccl import nccl
    from smccl.gpt import TPGPT, train_step
    dt = setup_torch(args.dtype)
    probe = Probe(kind)
    TP, DP = probed_groups(nccl.NcclTP, nccl.NcclDP, probe)

    TP._raw_all_reduce = lambda self, x, out: self.comm.all_reduce(x, out)
    TP._raw_all_gather = lambda self, x, out, stream=None: self.comm.all_gather(x, out, stream=stream)
    TP._raw_reduce_scatter = lambda self, x, out, stream=None: self.comm.reduce_scatter(x, out, stream=stream)
    W, L, B = args.ranks, args.local, args.batch
    node, local = rank // L, rank % L
    comm = nccl.Comm.init(W, rank)
    tp = TP(comm.split(color=node, key=rank, n_ranks=L, rank=local))
    dp = DP(comm.split(color=local, key=rank, n_ranks=W // L, rank=node))
    model = TPGPT(config(args), tp, sequence_parallel=variant in ("tp_sp", "tp_async"),
                  async_chunks=args.chunks if variant == "tp_async" else 1).cuda().to(dt)
    opt, main = optimizer(model, dt)
    idx, tgt = batches(args, args.warmup + args.steps)
    mine = slice(node * B, (node + 1) * B)

    def step(i):
        train_step(model, lambda: model(idx[i][mine].unsqueeze(0), tgt[i][mine].unsqueeze(0)).sum(), opt, dp=dp,
                   main=main, grad_reduce=args.grad_reduce)
    if args.graph:
        step = graph_step(args, model, opt, main, dp, idx, tgt, mine)
    res = time_steps(step, probe, args.warmup, args.steps)
    torch.cuda.synchronize()
    if args.nccl:
        # Real NCCL: ncclCommDestroy blocked after CUDA graph capture (B200, NCCL from nvidia-nccl-cu13);
        # main() writes the results and exits the process, which releases the communicators.
        return res
    tp.comm.destroy()
    dp.comm.destroy()
    comm.destroy()
    return res


def run_ppr(args, variant, kind):
    """W worker processes under MPS (or, with --nccl, on W GPUs); returns the slowest rank's per-step results."""
    from nccl_tests import Mps, remove_shm
    pct = args.pct if args.pct is not None else max(1, 100 // args.ranks)
    with Mps(not args.nccl) as mps, tempfile.TemporaryDirectory() as work:
        if args.nccl:
            comm_id = f"127.0.0.1:{29500 + os.getpid() % 2000}"
            env = {**os.environ, "SMCCL_NCCL_LIB": args.nccl, "NCCL_COMM_ID": comm_id,
                   "LOCAL_WORLD_SIZE": str(args.local)}
            if args.nccl_match:
                env.update(NCCL_ALGO=args.algo, NCCL_PROTO=args.proto, NCCL_MIN_CTAS=str(args.channels),
                           NCCL_MAX_CTAS=str(args.channels), NCCL_NVLS_ENABLE="0")
        else:
            comm_id = f"smccl:sb{os.getpid()}"
            env = {**os.environ, **mps.env, "SMCCL_PROCS": "1", "NCCL_COMM_ID": comm_id,
                   "LOCAL_WORLD_SIZE": str(args.local), "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(pct),
                   "NCCL_ALGO": args.algo, "NCCL_PROTO": args.proto, "SMCCL_NCHANNELS": str(args.channels)}
        if args.graph:
            env["SMCCL_CAPTURE_ARGS"] = "4096"      # capture pool entries per communicator rank (csrc/comm.cu)
        me = os.path.abspath(__file__)
        procs = [subprocess.Popen([sys.executable, me, "--worker", str(r), variant, kind, os.path.join(work, f"{r}.json")]
                                  + sys.argv[1:], env=env) for r in range(args.ranks)]
        try:
            codes = [p.wait(timeout=1800) for p in procs]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            if not args.nccl:
                remove_shm(comm_id)
        if any(codes):
            raise RuntimeError(f"ppr workers failed: exit codes {codes}")
        per_rank = [json.load(open(os.path.join(work, f"{r}.json"))) for r in range(args.ranks)]
    # Slowest rank per step (the step ends when every rank's has).
    return [max((r[i] for r in per_rank), key=lambda x: x[0]) for i in range(len(per_rank[0]))]


def measure(args, variant, kind):
    if variant == "unsharded":
        return run_unsharded(args, kind)
    if args.mode == "coop":
        return run_coop(args, variant, kind)
    return run_ppr(args, variant, kind)


# ----------------------------------------------------------------------------- report


def summarize(args, variant):
    tokens = (args.ranks // args.local) * args.batch * args.block
    plain = measure(args, variant, "plain")
    step = median([x[0] for x in plain])
    row = dict(variant=variant, mode="unsharded" if variant == "unsharded" else args.mode, dtype=args.dtype,
               step_ms=step, tokens_per_s=tokens / (step / 1e3), host_ms=median([x[3] for x in plain]))
    if variant == "unsharded":
        row.update(compute_ms=step, compute_host_ms=row["host_ms"], exposed_ms=0.0, coll_ms=0.0, overlap=None,
                   calls=0)
        return row
    noop = measure(args, variant, "noop")
    compute = median([x[0] for x in noop])
    if args.graph:      # CUDA events cannot be timed inside a graph: no per-collective time
        timed, coll = [(0, 0, 0, 0)], float("nan")
    else:
        timed = measure(args, variant, "timed")
        coll = median([x[1] for x in timed])
    exposed = step - compute
    row.update(compute_ms=compute, compute_host_ms=median([x[3] for x in noop]), exposed_ms=exposed, coll_ms=coll,
               overlap=(1 - exposed / coll) if coll > 0 else None, calls=None if args.graph else timed[0][2],
               graph=bool(args.graph))
    return row


def table(rows):
    head = ("| variant | mode | dtype | step (ms) | tokens/s | host issue (ms) | compute-only (ms) | "
            "compute-only host issue (ms) | exposed comm (ms) | collectives (ms) | hidden | calls/step | "
            "GEMM slowdown |")
    lines = [head, "|" + "---|" * 13]
    for r in rows:
        ov = "—" if r["overlap"] is None else f"{r['overlap']:.2f}"
        calls = "—" if r["calls"] is None else r["calls"]
        lines.append(f"| {r['variant']} | {r['mode']} | {r['dtype']} | {r['step_ms']:.1f} | {r['tokens_per_s']:,.0f} | "
                     f"{r['host_ms']:.1f} | {r['compute_ms']:.1f} | {r['compute_host_ms']:.1f} | {r['exposed_ms']:.1f} | "
                     f"{r['coll_ms']:.1f} | {ov} | {calls} | — |")
    return "\n".join(lines)


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["coop", "ppr"], default="coop")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32",
                    help="bf16: bf16 model, activations and TP collectives, fp32 main parameters")
    ap.add_argument("--grad-reduce", choices=["fp32", "bf16"], default="fp32",
                    help="bf16 runs: dtype of the DP gradient all-reduce")
    ap.add_argument("--ranks", type=int, default=16)
    ap.add_argument("--local", type=int, default=8, help="ranks per node = TP size")
    ap.add_argument("--batch", type=int, default=8, help="sequences per DP replica")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--embd", type=int, default=512)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--chunks", type=int, default=2, help="tp_async: chunks per collective (must divide --batch)")
    ap.add_argument("--nccl", help="ppr: path of the real libnccl.so: one GPU per rank, NCCL instead of smccl")
    ap.add_argument("--nccl-match", action="store_true",
                    help="--nccl: NCCL_ALGO/PROTO/MIN_CTAS/MAX_CTAS from --algo/--proto/--channels, NVLS off")
    ap.add_argument("--graph", action="store_true",
                    help="ppr: forward, backward and the gradient collectives in one CUDA graph per rank")
    ap.add_argument("--algo", default="ring")
    ap.add_argument("--proto", default="simple")
    ap.add_argument("--pct", type=int, help="ppr: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE per rank (default 100 / ranks)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--json", help="append the rows to this JSON file")
    return ap


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        rank, variant, kind, out = int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
        args = parser().parse_args(sys.argv[6:])
        with open(out, "w") as f:
            json.dump(run_ppr_rank(args, variant, kind, rank), f)
        if args.nccl:
            os._exit(0)           # skip interpreter teardown, which would also wait in NCCL
        return
    args = parser().parse_args()
    if args.graph and args.mode != "ppr":
        raise SystemExit("--graph needs --mode ppr (cooperative launches use shared argument slots)")
    if args.graph and args.dtype == "bf16" and args.grad_reduce != "bf16":
        raise SystemExit("--graph with bf16 captures the DP all-reduce of the model's gradients: add --grad-reduce bf16")
    import torch
    gpu = torch.cuda.get_device_name()
    extra = f", {args.pct or max(1, 100 // args.ranks)}% of the SMs per rank" if args.mode == "ppr" else ""
    if args.nccl:
        extra = f", real NCCL on {args.ranks} GPUs ({'matched to smccl' if args.nccl_match else 'NCCL defaults'})"
    print(f"{gpu}: {args.ranks} ranks, TP {args.local} x DP {args.ranks // args.local}, mode {args.mode}{extra}, "
          f"{args.dtype}; GPT {args.layers} layers, d {args.embd}, {args.heads} heads, "
          f"{args.batch} x {args.block} tokens per DP replica; {args.algo}/{args.proto}, {args.channels} channel(s)",
          flush=True)
    rows = []
    for v in args.variants:
        rows.append(summarize(args, v))
        rows[-1].update(gpu=gpu, ranks=args.ranks, tp=args.local, pct=args.pct if args.mode == "ppr" else None,
                        library="nccl-match" if args.nccl and args.nccl_match else "nccl" if args.nccl else "smccl")
        print(f"  {v}: step {rows[-1]['step_ms']:.1f} ms", flush=True)
    print()
    print(table(rows))
    if args.json:
        old = json.load(open(args.json)) if os.path.exists(args.json) else []
        json.dump(old + rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()

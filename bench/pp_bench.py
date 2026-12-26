"""Pipeline-parallel GPT step on smccl and on real NCCL, same model, data and schedule.

    python bench/pp_bench.py --pp 4 --micro 4                      # smccl: every stage on one GPU
    python bench/pp_bench.py --pp 4 --micro 4 --nccl /path/libnccl.so   # real NCCL: stage s on GPU s
    python bench/pp_bench.py --pp 4 --micro 4 --smccl-procs             # smccl, a process per rank, MPS

--schedule interleaved (Megatron's interleaved 1F1B, --chunks model chunks per rank), 1f1b or gpipe
(smccl/pp.py). smccl runs smccl.pp.PPGPT: all ranks in one process on one GPU, the steps of each
round of the schedule's plan one after another, transfers through smccl's point-to-point (NCCL's
sendrecv.h). Real NCCL runs one process per rank (rank r on GPU r), each running only its own
steps of the same rounds and exchanging activations and gradients with ncclSend/ncclRecv in one
group call per round; the tied embedding's gradient is all-reduced between the first and last
rank, as in PPGPT.

--smccl-procs runs the real-NCCL code unchanged on smccl's NCCL API (build/libsmccl_nccl.so) with a
process per rank on the one GPU under a private MPS daemon (SMCCL_PROCS=1), each rank with 100/pp
percent of the SMs (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE): the ranks run concurrently, as on separate
GPUs, and ncclSend/ncclRecv are smcclSendRecvRank (each rank launches its own part).

All print one line "RESULT {json}":
  step_ms        median time of a forward-backward step (no optimizer, same batch every step)
  loss_hex       the loss of the first step, exact (float.hex)
  digest         per stage: SHA-256 of all its gradients' bytes after the first step; equal
                 digests and loss on smccl and real NCCL mean bit-identical results
  stage_f/b_ms   smccl only: each rank's mean GPU time per forward and per backward step
  predicted_ms   smccl only: the critical path of the plan with each step's measured smccl time
                 and free transfers: the step a pipeline of pp GPUs would take without communication

fp32, TF32 off (bit-identical cuBLAS results across the two).
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def config(args):
    from smccl.gpt import GPTConfig
    return GPTConfig(vocab=256, block=args.block, n_layer=args.layers, n_head=args.heads, n_embd=args.embd)


# The README of 2026-12-11, kept as a file of its own: an edit of the README must not change the digests.
DATA = os.environ.get("PP_DATA") or os.path.join(ROOT, "bench", "pp_data.txt")


def batch(args):
    import torch
    with open(DATA, "rb") as f:
        d = torch.tensor(list(f.read()), dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    i = torch.randint(0, len(d) - args.block - 1, (args.batch,), generator=g)
    x = torch.stack([d[j:j + args.block] for j in i])
    y = torch.stack([d[j + 1:j + args.block + 1] for j in i])
    return x.cuda(), y.cuda()


def setup_torch():
    """fp32, TF32 off, and PyTorch's deterministic algorithms: without them the backward pass (attention)
    gives different gradient bits from run to run even on one GPU, which would hide what the transfers do."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def digest(params):
    """SHA-256 of the gradients' bytes, read from the CPU copies' memory (no NumPy: the Modal image has none)."""
    import ctypes
    h = hashlib.sha256()
    for p in params:
        t = p.grad.detach().contiguous().cpu()
        h.update(ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()))
    return h.hexdigest()[:16]


def unsharded_model(args):
    import torch
    from smccl.gpt import UnshardedGPT
    torch.manual_seed(1)
    return UnshardedGPT(config(args)).cuda()


def time_steps(step, args):
    import torch
    times = []
    for i in range(args.warmup + args.steps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        step(i)
        b.record()
        torch.cuda.synchronize()
        if i >= args.warmup:
            times.append(a.elapsed_time(b))
    return times


# ----------------------------------------------------------------------------- smccl


def run_smccl(args):
    import torch
    from smccl.pp import PPGPT, predict
    setup_torch()
    import smccl
    comm = smccl.Comm(args.pp, n_channels=args.channels, mode="green" if args.green else "coop")
    model = PPGPT(unsharded_model(args), args.pp, args.micro, schedule=args.schedule, chunks=args.chunks, comm=comm)
    x, y = batch(args)
    first = {}

    def step(i):
        model.zero_grad()
        loss = model.forward_backward(x, y)
        if i == 0:
            first["loss"] = loss.item()
            first["digest"] = [digest(list(st.parameters())) for st in model.stages]

    times = time_steps(step, args)
    runs = []
    for _ in range(3):
        model.zero_grad()
        t = {}
        model.forward_backward(x, y, op_times=t)
        runs.append(t)
    op_t = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
    f = [statistics.mean(v for k, v in op_t.items() if k[0] == r and k[1] == "f") for r in range(args.pp)]
    b = [statistics.mean(v for k, v in op_t.items() if k[0] == r and k[1] == "b") for r in range(args.pp)]
    return {"mode": "smccl-green" if args.green else "smccl", "schedule": args.schedule, "chunks": args.chunks, "pp": args.pp, "micro": args.micro,
            "rounds": len(model.rounds), "step_ms": statistics.median(times),
            "loss_hex": float(first["loss"]).hex(), "digest": first["digest"],
            "stage_f_ms": f, "stage_b_ms": b, "predicted_ms": predict(model.rounds, args.pp, args.chunks, op_t)}


# ----------------------------------------------------------------------------- real NCCL


def run_nccl_rank(args, rank, out_path):
    import torch
    torch.cuda.set_device(rank % torch.cuda.device_count())
    setup_torch()
    from smccl import nccl
    from smccl.pp import RankExecutor, build_rank, plan
    pp, M = args.pp, args.micro
    unsharded = unsharded_model(args)
    mods = build_rank(unsharded, pp, args.chunks, rank)
    del unsharded
    rounds = plan(args.schedule, pp, args.chunks, M)
    comm = nccl.Comm.init(pp, rank)
    emb = None
    if pp > 1:
        member = rank in (0, pp - 1)
        emb = comm.split(color=0 if member else -1, key=rank, n_ranks=2, rank=0 if rank == 0 else 1)
        if not member:
            emb = None
    x, y = batch(args)
    xs, ys = x.chunk(M), y.chunk(M)
    shape = (args.batch // M, args.block, args.embd)
    first = {}

    def step(i):
        for p in mods.parameters():
            p.grad = None
        ex = RankExecutor(mods, rank, pp, M, xs, ys)
        for now, transfers in rounds:
            sends, recvs = [], []
            if rank in now:
                sent = ex.compute(now[rank])
                if sent is not None:
                    sends.append((sent[0], sent[4]))
            for src, dst, kind, vs, m in transfers:
                if dst == rank:
                    buf = torch.empty(shape, device="cuda")
                    ex.receive(kind, vs, m, buf)
                    recvs.append((src, buf))
            if sends or recvs:
                comm.send_recv(sends, recvs)
        if emb is not None:
            g = (mods[0].wte if rank == 0 else mods[-1].head).weight.grad
            emb.all_reduce(g, g)
        if i == 0:
            torch.cuda.synchronize()
            first["digest"] = digest(list(mods.parameters()))
            if rank == pp - 1:
                first["loss"] = ex.loss().item()

    times = time_steps(step, args)
    with open(out_path, "w") as f:
        json.dump({"times": times, **first}, f)
    os._exit(0)  # leave the communicators to process exit


def run_nccl(args):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from nccl_tests import Mps, remove_shm
    with Mps(args.smccl_procs) as mps, tempfile.TemporaryDirectory() as work:
        if args.smccl_procs:
            comm_id = f"smccl:pp{os.getpid()}"
            env = {**os.environ, **mps.env, "SMCCL_NCCL_LIB": os.path.join(ROOT, "build", "libsmccl_nccl.so"),
                   "SMCCL_PROCS": "1", "NCCL_COMM_ID": comm_id, "LOCAL_WORLD_SIZE": str(args.pp),
                   "SMCCL_NCHANNELS": str(args.channels),
                   "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(args.mps_pct or max(1, 100 // args.pp))}
        else:
            comm_id = None
            env = {**os.environ, "SMCCL_NCCL_LIB": args.nccl,
                   "NCCL_COMM_ID": f"127.0.0.1:{29500 + os.getpid() % 2000}"}
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", str(r),
                                   os.path.join(work, f"{r}.json")] + sys.argv[1:], env=env) for r in range(args.pp)]
        try:
            codes = [p.wait(timeout=args.timeout) for p in procs]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            if comm_id:
                remove_shm(comm_id)
        if any(codes):
            raise RuntimeError(f"workers failed: exit codes {codes}")
        per = [json.load(open(os.path.join(work, f"{r}.json"))) for r in range(args.pp)]
    steps = [max(p["times"][i] for p in per) for i in range(len(per[0]["times"]))]
    return {"mode": "smccl-procs" if args.smccl_procs else "nccl", "schedule": args.schedule, "chunks": args.chunks, "pp": args.pp, "micro": args.micro,
            "step_ms": statistics.median(steps),
            "loss_hex": float(per[-1]["loss"]).hex(), "digest": [p["digest"] for p in per]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pp", type=int, default=4)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--schedule", choices=["interleaved", "1f1b", "gpipe"], default="interleaved")
    ap.add_argument("--chunks", type=int, default=2, help="model chunks per rank (interleaved; 1 otherwise)")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--embd", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--channels", type=int, default=1, help="smccl channels (p2p channels: largest power of two <=)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--nccl", help="real NCCL library: one process per stage, stage s on GPU s")
    ap.add_argument("--green", action="store_true",
                    help="smccl in one process, with each rank's transfers in its own green context")
    ap.add_argument("--smccl-procs", action="store_true",
                    help="smccl's NCCL API, a process per rank on one GPU under MPS (SMCCL_PROCS=1)")
    ap.add_argument("--mps-pct", type=int, default=0,
                    help="--smccl-procs: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE per rank (default 100 / pp)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()
    if args.schedule != "interleaved":
        args.chunks = 1
    assert args.batch % args.micro == 0 and args.layers >= args.pp * args.chunks
    if args.worker:
        return run_nccl_rank(args, int(args.worker[0]), args.worker[1])
    res = run_nccl(args) if (args.nccl or args.smccl_procs) else run_smccl(args)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

"""Flash-KMeans (arXiv 2603.09229), follow-up to bench_assign.py: torch.compile baselines.

Question: does a compiled standard baseline (Inductor, incl. max-autotune) make the "standard" assignment faster,
and so shrink FlashAssign's speedup further? Same inputs, timing protocol and fp64 correctness check as
bench_assign.py. The eager std_fp16 arm is re-timed in the same process as an anchor.

Methods:
  flash, flash_autotune     authors' FlashAssign kernel (heuristic / repo autotune), unmodified
  std_fp16                  eager: baddbmm(||c||^2, x, c^T, alpha=-2).argmin(-1)   (anchor, same as bench_assign.py)
  compile_default           torch.compile(std_fp16)                                  mode="default"
  compile_max_nocg          torch.compile(std_fp16)                                  mode="max-autotune-no-cudagraphs"
  compile_max               torch.compile(std_fp16)                                  mode="max-autotune" (CUDA graphs)
  compile_fp32_max_nocg     torch.compile(fp32 version)                              mode="max-autotune-no-cudagraphs"
  compile_unfused_nocg      torch.compile of the expanded form ||x||^2+||c||^2-2xc^T then argmin (lets Inductor
                            fuse the elementwise epilogue + argmin), mode="max-autotune-no-cudagraphs"

Compilation happens in warmup (not timed). Each shape resets dynamo so kernels are tuned for that exact shape.

Usage:  python falsify/bench_compile.py [--shapes B,N,K;...] [--seed 0] [--out results/compile.csv]
"""
import argparse
import csv
import os
import platform
import statistics

import torch

p = argparse.ArgumentParser()
p.add_argument("--shapes", default="1,1048576,8192")
p.add_argument("--d", type=int, default=128)
p.add_argument("--reps", type=int, default=50)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--check_rows", type=int, default=20000)
p.add_argument("--out", default="results/compile.csv")
args = p.parse_args()

from flash_kmeans.assign_euclid_triton import euclid_assign_triton  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| python", platform.python_version(), flush=True)
try:
    import triton
    print("triton", triton.__version__, flush=True)
except Exception:
    pass


def std_fp16(x, c, c_sq):
    return torch.baddbmm(c_sq.unsqueeze(1).to(x.dtype), x, c.transpose(1, 2), alpha=-2.0).argmin(dim=-1)


def std_fp32(x, c, c_sq):
    return torch.baddbmm(c_sq.unsqueeze(1), x.float(), c.float().transpose(1, 2), alpha=-2.0).argmin(dim=-1)


def unfused(x, c, x_sq, c_sq):
    cross = torch.bmm(x, c.transpose(1, 2)).float()
    return (x_sq[:, :, None] + c_sq[:, None, :] - 2.0 * cross).argmin(dim=-1)


def time_ms(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), min(ts), max(ts)


os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
rows = []
for shape in args.shapes.split(";"):
    B, N, K = (int(v) for v in shape.split(","))
    D = args.d
    torch._dynamo.reset()
    g = torch.Generator(device=dev).manual_seed(args.seed)
    x = torch.randn(B, N, D, device=dev, dtype=torch.float16, generator=g)
    c = torch.randn(B, K, D, device=dev, dtype=torch.float16, generator=g)
    x_sq = (x.float() ** 2).sum(-1)
    c_sq = (c.float() ** 2).sum(-1)
    out = torch.empty((B, N), device=dev, dtype=torch.int32)
    print(f"\n== B={B} N={N} K={K} d={D} | free GPU memory {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB", flush=True)

    c_default = torch.compile(std_fp16, mode="default", dynamic=False)
    c_max_nocg = torch.compile(std_fp16, mode="max-autotune-no-cudagraphs", dynamic=False)
    c_max = torch.compile(std_fp16, mode="max-autotune", dynamic=False)
    c_fp32 = torch.compile(std_fp32, mode="max-autotune-no-cudagraphs", dynamic=False)
    c_unf = torch.compile(unfused, mode="max-autotune-no-cudagraphs", dynamic=False)

    methods = {
        "flash": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq),
        "flash_autotune": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq, use_heuristic=False),
        "std_fp16": lambda: std_fp16(x, c, c_sq),
        "compile_default": lambda: c_default(x, c, c_sq),
        "compile_max_nocg": lambda: c_max_nocg(x, c, c_sq),
        "compile_max": lambda: c_max(x, c, c_sq),
        "compile_fp32_max_nocg": lambda: c_fp32(x, c, c_sq),
        "compile_unfused_nocg": lambda: c_unf(x, c, x_sq, c_sq),
    }
    sel = torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(1), device=dev)[:min(max(2000, args.check_rows // B), N)]
    ref = []
    for b in range(B):
        dist = torch.cdist(x[b, sel].double(), c[b].double()) ** 2
        ref.append((dist, dist.min(dim=1).values))

    def check(ids):
        ids = ids.long()
        same = strict = loose = 0
        for b in range(B):
            dist, best = ref[b]
            chosen = dist.gather(1, ids[b, sel].unsqueeze(1)).squeeze(1)
            gap = (chosen - best) / best.abs().clamp_min(1e-3)
            same += int((dist.argmin(dim=1) == ids[b, sel]).sum())
            strict += int((gap > 1e-6).sum())
            loose += int((gap > 2e-2).sum())
        n = len(sel) * B
        return 100.0 * same / n, strict, loose, n

    res, cor = {}, {}
    for name, fn in methods.items():
        try:
            med, lo, hi = time_ms(fn, args.reps, args.warmup)
            res[name] = med
            cor[name] = check(fn().clone())  # clone: CUDA-graph outputs are reused buffers
            em, st, lo2, n = cor[name]
            print(f"{name:22s} median {med:9.3f} ms  (min {lo:.3f}, max {hi:.3f}) | exact match {em:.3f}%, "
                  f"strict violations {st}/{n}, violations at 2e-2 tol {lo2}/{n}", flush=True)
        except Exception as e:  # noqa: BLE001  (record and continue; do not hide)
            torch.cuda.empty_cache()
            res[name] = float("nan")
            cor[name] = (float("nan"), -1, -1, 0)
            print(f"{name:22s} ERROR {e!r}", flush=True)

    for name, med in res.items():
        em, st, lo2, n = cor[name]
        rows.append(dict(gpu=torch.cuda.get_device_name(0), B=B, N=N, K=K, d=D, seed=args.seed, method=name,
                         median_ms=med,
                         speedup_flash_vs_this=med / res.get("flash", float("nan")),
                         speedup_flash_autotune_vs_this=med / res.get("flash_autotune", float("nan")),
                         exact_match_pct=em, strict_violations=st, violations_tol2e2=lo2, checked_rows=n))
    del ref, methods, c_default, c_max_nocg, c_max, c_fp32, c_unf
    del x, c, x_sq, c_sq, out
    torch.cuda.empty_cache()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out, f"({len(rows)} rows so far)", flush=True)

for r in rows:
    if not r["method"].startswith("flash"):
        print(f"B={r['B']} N={r['N']} K={r['K']}: FlashAssign is {r['speedup_flash_vs_this']:.2f}x "
              f"(autotuned {r['speedup_flash_autotune_vs_this']:.2f}x) faster than {r['method']}")

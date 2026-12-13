"""Flash-KMeans (arXiv 2603.09229), run 3: HOW does the compiled baseline reach 13.6 ms?

For each method at the headline shape (B=1, N=1M, K=8192, d=128), this script records:
  1. the CUDA kernels it launches, with per-kernel GPU time (torch.profiler);
  2. peak extra GPU memory during one call, which shows whether the N x K distance matrix is materialized
     (fp16: 1M x 8192 x 2 B = 17.2 GB; fp32: 34.4 GB);
  3. for the compiled methods, the full Inductor-generated code. Run with TORCH_COMPILE_DEBUG=1 and
     TORCH_LOGS=output_code; the debug folder is archived by the caller.

Methods: flash, flash_autotune, std_fp16 (eager baddbmm), compile_max_nocg (compiled baddbmm),
compile_unfused_nocg (compiled ||x||^2+||c||^2-2 bmm(x,c^T), then argmin). These are identical to bench_compile.py.

Usage: TORCH_COMPILE_DEBUG=1 TORCH_LOGS=output_code python falsify/inspect_compile.py --out results/inspect
"""
import argparse
import json
import os

import torch
from torch.profiler import ProfilerActivity, profile

p = argparse.ArgumentParser()
p.add_argument("--shape", default="1,1048576,8192")
p.add_argument("--d", type=int, default=128)
p.add_argument("--out", default="results/inspect")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

from flash_kmeans.assign_euclid_triton import euclid_assign_triton  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
B, N, K = (int(v) for v in args.shape.split(","))
D = args.d
g = torch.Generator(device=dev).manual_seed(0)
x = torch.randn(B, N, D, device=dev, dtype=torch.float16, generator=g)
c = torch.randn(B, K, D, device=dev, dtype=torch.float16, generator=g)
x_sq = (x.float() ** 2).sum(-1)
c_sq = (c.float() ** 2).sum(-1)
out = torch.empty((B, N), device=dev, dtype=torch.int32)


def std_fp16(x, c, c_sq):
    return torch.baddbmm(c_sq.unsqueeze(1).to(x.dtype), x, c.transpose(1, 2), alpha=-2.0).argmin(dim=-1)


def unfused(x, c, x_sq, c_sq):
    cross = torch.bmm(x, c.transpose(1, 2)).float()
    return (x_sq[:, :, None] + c_sq[:, None, :] - 2.0 * cross).argmin(dim=-1)


c_max_nocg = torch.compile(std_fp16, mode="max-autotune-no-cudagraphs", dynamic=False)
c_unf = torch.compile(unfused, mode="max-autotune-no-cudagraphs", dynamic=False)

methods = {
    "flash": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq),
    "flash_autotune": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq, use_heuristic=False),
    "std_fp16": lambda: std_fp16(x, c, c_sq),
    "compile_max_nocg": lambda: c_max_nocg(x, c, c_sq),
    "compile_unfused_nocg": lambda: c_unf(x, c, x_sq, c_sq),
}

summary = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "B": B, "N": N, "K": K, "d": D,
           "methods": {}}
ref = None
for name, fn in methods.items():
    print(f"\n######## {name}", flush=True)
    for _ in range(5):  # compile + autotune + warm up (not profiled)
        res = fn()
    torch.cuda.synchronize()
    ids = (out if name.startswith("flash") else res).long().clone()
    if ref is None:
        ref = ids
    agree = float((ids == ref).float().mean())

    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    peak_extra_gb = (torch.cuda.max_memory_allocated() - base) / 1e9

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
    kernels = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t > 0:
            kernels.append({"kernel": e.key, "calls_per_iter": e.count / 10, "gpu_ms_per_iter": t / 10 / 1000})
    kernels.sort(key=lambda r: -r["gpu_ms_per_iter"])
    total = sum(k["gpu_ms_per_iter"] for k in kernels)
    print(f"peak extra GPU memory during one call: {peak_extra_gb:.2f} GB | agreement with flash: {agree:.5f}")
    print(f"total GPU kernel time per call: {total:.3f} ms")
    for k in kernels:
        print(f"  {k['gpu_ms_per_iter']:9.3f} ms  x{k['calls_per_iter']:.0f}  {k['kernel'][:160]}")
    summary["methods"][name] = {"peak_extra_gb": peak_extra_gb, "agreement_with_flash": agree,
                                "gpu_ms_per_call": total, "kernels": kernels}

with open(os.path.join(args.out, "inspect_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print("\nwrote", os.path.join(args.out, "inspect_summary.json"))
print(f"reference sizes: N x K fp16 = {N * K * 2 / 1e9:.1f} GB, fp32 = {N * K * 4 / 1e9:.1f} GB")

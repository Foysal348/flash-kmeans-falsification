"""Flash-KMeans (arXiv 2603.09229): is FlashAssign really ~20x faster than a *reasonable* standard baseline?

Claim (paper, assignment microbenchmark, H200, d=128): FlashAssign is 17.5-21.2x faster than the standard
"materialize the N x K distance matrix, then argmin" implementation, e.g. 122.5 ms -> 5.8 ms at B=1, N=1M, K=8192.
Organizers' falsification criterion: on an H200 or comparable Hopper GPU, with a reasonable standard baseline
(e.g. a PyTorch/cuBLAS matmul-based distance plus torch.argmin), the speedup at B=1, N=1M, K=8192, d=128 is
well below ~10x, or FlashAssign's assignments differ from the exact argmin.

Methods timed (same inputs, same synchronized protocol):
  flash        authors' FlashAssign Triton kernel (euclid_assign_triton), unmodified
  authors_ref  authors' own PyTorch "standard" assignment (torch_fallback.euclid_assign_torch_native_chunked)
  std_fp16     reasonable standard baseline: one fused cuBLAS call
                 dist = baddbmm(||c||^2, x, c^T, alpha=-2)   (fp16, N x K matrix materialized in HBM)
                 then torch.argmin.  ||x||^2 is dropped because it is constant per row and cannot change argmin.
  std_fp32acc  same, but with the distance matrix in fp32 (fp16 inputs upcast) for a numerically safer baseline
  std_chunk    std_fp16 processed in N-chunks of 262144 rows (bounded memory; still materializes each chunk)

  flash_autotune   FlashAssign with the repo's own Triton autotune (use_heuristic=False); paper-favourable arm
  authors_fallback assignment part of the authors' torch fallback (einsum + elementwise + argmin), the baseline
                   used by AnantPoddar1004/flash-kmeans-fig4-repro

Correctness: EVERY method's assignment is compared with an exact fp64 argmin on the same random subset of rows:
exact-match %, strict violations (chosen centroid farther than the true nearest by >1e-6 relative) and
violations under the authors' fp16 tie tolerance (2e-2 relative).

Usage:  python falsify/bench_assign.py [--shapes B,N,K;B,N,K;...] [--d 128] [--reps 50] [--out results/bench.csv]
"""
import argparse
import csv
import os
import platform
import statistics
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--shapes", default="1,1048576,8192")
p.add_argument("--d", type=int, default=128)
p.add_argument("--reps", type=int, default=50)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--check_rows", type=int, default=20000)
p.add_argument("--out", default="results/bench.csv")
args = p.parse_args()

from flash_kmeans.assign_euclid_triton import euclid_assign_triton  # noqa: E402
from flash_kmeans.torch_fallback import euclid_assign_torch_native_chunked  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False  # fp32 baseline must be real fp32
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| python", platform.python_version(), flush=True)
try:
    import triton
    print("triton", triton.__version__, flush=True)
except Exception:
    pass


def authors_fallback(x, c, x_sq16):
    # Assignment part of the authors' torch fallback (benchmark_flash_kmeans.py::_euclid_iter_torch),
    # as used by AnantPoddar1004/flash-kmeans-fig4-repro (67.4 ms on H200 at the headline shape).
    cent_sq = (c ** 2).sum(-1)
    cross = torch.einsum("bnd,bkd->bnk", x, c)
    dist = (x_sq16[:, :, None] + cent_sq[:, None, :] - 2.0 * cross).clamp_min_(0.0)
    return dist.argmin(dim=-1)


def std_fp16(x, c, c_sq):
    d = torch.baddbmm(c_sq.unsqueeze(1).to(x.dtype), x, c.transpose(1, 2), alpha=-2.0)
    return d.argmin(dim=-1)


def std_fp32acc(x, c, c_sq):
    d = torch.baddbmm(c_sq.unsqueeze(1), x.float(), c.float().transpose(1, 2), alpha=-2.0)
    return d.argmin(dim=-1)


def std_chunk(x, c, c_sq, chunk=262144):
    B, N, _ = x.shape
    out = torch.empty((B, N), dtype=torch.int64, device=x.device)
    bias = c_sq.unsqueeze(1).to(x.dtype)
    ct = c.transpose(1, 2)
    for s in range(0, N, chunk):
        out[:, s:s + chunk] = torch.baddbmm(bias, x[:, s:s + chunk], ct, alpha=-2.0).argmin(dim=-1)
    return out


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
    g = torch.Generator(device=dev).manual_seed(args.seed)
    x = torch.randn(B, N, D, device=dev, dtype=torch.float16, generator=g)
    c = torch.randn(B, K, D, device=dev, dtype=torch.float16, generator=g)
    x_sq = (x.float() ** 2).sum(-1)
    c_sq = (c.float() ** 2).sum(-1)
    x_sq16 = (x ** 2).sum(-1)
    out = torch.empty((B, N), device=dev, dtype=torch.int32)
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n== B={B} N={N} K={K} d={D} | free GPU memory {free_gb:.1f} GB", flush=True)

    methods = {
        "flash": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq),
        "flash_autotune": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq, use_heuristic=False),
        "authors_ref": lambda: euclid_assign_torch_native_chunked(x, c, x_sq),
        "authors_fallback": lambda: authors_fallback(x, c, x_sq16),
        "std_fp16": lambda: std_fp16(x, c, c_sq),
        "std_fp32acc": lambda: std_fp32acc(x, c, c_sq),
        "std_chunk": lambda: std_chunk(x, c, c_sq),
    }
    # exact fp64 reference on a fixed random row subset (same rows for every method)
    sel = torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(1), device=dev)[:min(max(2000, args.check_rows // B), N)]
    ref = []  # kept small (rows split across the batch) so it does not crowd an 80 GB GPU
    for b in range(B):
        dist = torch.cdist(x[b, sel].double(), c[b].double()) ** 2
        ref.append((dist, dist.min(dim=1).values))

    def check(ids):
        """exact-match %, strict violations (farther than the true nearest by >1e-6 rel),
        and violations under the authors' fp16 tie tolerance (rel 2e-2)."""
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
            cor[name] = check(fn())
            em, st, lo2, n = cor[name]
            print(f"{name:16s} median {med:9.3f} ms  (min {lo:.3f}, max {hi:.3f}) | exact match {em:.3f}%, "
                  f"strict violations {st}/{n}, violations at 2e-2 tol {lo2}/{n}", flush=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res[name] = float("nan")
            cor[name] = (float("nan"), -1, -1, 0)
            print(f"{name:16s} OOM", flush=True)
        except Exception as e:  # noqa: BLE001  (record and continue; do not hide)
            torch.cuda.empty_cache()
            res[name] = float("nan")
            cor[name] = (float("nan"), -1, -1, 0)
            print(f"{name:16s} ERROR {e!r}", flush=True)

    for name, med in res.items():
        em, st, lo2, n = cor[name]
        rows.append(dict(gpu=torch.cuda.get_device_name(0), B=B, N=N, K=K, d=D, seed=args.seed, method=name,
                         median_ms=med,
                         speedup_flash_vs_this=(med / res["flash"]) if name != "flash" else 1.0,
                         speedup_flash_autotune_vs_this=med / res.get("flash_autotune", float("nan")),
                         exact_match_pct=em, strict_violations=st, violations_tol2e2=lo2, checked_rows=n))
    del ref
    del x, c, x_sq, c_sq, x_sq16, out
    torch.cuda.empty_cache()
    # write after every shape, so a stopped run keeps all finished shapes
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out, f"({len(rows)} rows so far)", flush=True)

for r in rows:
    if not r["method"].startswith("flash"):
        print(f"B={r['B']} N={r['N']} K={r['K']}: FlashAssign is {r['speedup_flash_vs_this']:.2f}x "
              f"(autotuned {r['speedup_flash_autotune_vs_this']:.2f}x) faster than {r['method']}")

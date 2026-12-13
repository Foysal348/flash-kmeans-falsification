"""Flash-KMeans (arXiv 2603.09229), run 4: one script that measures, for every method and every Figure 4 shape,
  - time: all repetitions kept (raw per-rep times in the JSON), median / mean / std / min / max;
  - peak extra GPU memory of one call (torch.cuda.max_memory_allocated above the inputs);
  - exactness on ALL B x N rows against an fp64 nearest-centroid reference;
over several seeds, plus an optional FAISS GPU brute-force arm.

Methods (all on the same fp16 inputs; identical to bench_assign.py / bench_compile.py where the names match):
  flash, flash_autotune     authors' FlashAssign kernel (heuristic launch config / the repo's Triton autotune)
  authors_ref               authors' torch_fallback.euclid_assign_torch_native_chunked (the paper's 122.5 ms baseline)
  authors_fallback          assignment part of the authors' benchmark_flash_kmeans.py::_euclid_iter_torch
  std_fp16                  baddbmm(||c||^2, x, c^T, alpha=-2).argmin(-1), one cuBLAS call, fp16 N x K matrix
  std_fp32acc               same with an fp32 N x K matrix
  std_chunk                 std_fp16 in N-chunks of 262144 rows
  compile_default / compile_max_nocg / compile_max / compile_fp32_max_nocg / compile_unfused_nocg
                            torch.compile of the above (as bench_compile.py); compiled once per shape, warm-up untimed
  faiss_flat_l2             faiss.GpuIndexFlatL2 on fp32 copies, k = 1 (B = 1 shapes only; skipped if FAISS is absent)

Reference: for every row, the fp64 argmin of ||x - c_k||^2 over all K centroids (computed in row chunks), and the
fp64 distance of the centroid each method picked. Reported per method: exact-match %, strict violations (picked
centroid farther than the true nearest by > 1e-6 relative) and violations at the authors' fp16 tolerance (2e-2).

Usage: python falsify/bench_full.py --seeds 0,1,2,3,4 --out results/full [--shapes "1,1048576,8192;..."] [--faiss]
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import time

import torch

SHAPES = "1,524288,8192;1,1048576,1024;1,1048576,4096;1,1048576,8192;32,65536,1024;32,65536,4096"
p = argparse.ArgumentParser()
p.add_argument("--shapes", default=SHAPES)
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--d", type=int, default=128)
p.add_argument("--reps", type=int, default=50)
p.add_argument("--warmup", type=int, default=10)
p.add_argument("--methods", default="", help="comma list to restrict methods (default: all)")
p.add_argument("--no_compile", action="store_true")
p.add_argument("--faiss", action="store_true")
p.add_argument("--out", default="results/full")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

from flash_kmeans.assign_euclid_triton import euclid_assign_triton  # noqa: E402
from flash_kmeans.torch_fallback import euclid_assign_torch_native_chunked  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
           python=platform.python_version(),
           allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
           allow_tf32=False)
try:
    import triton
    env["triton"] = triton.__version__
except Exception:  # noqa: BLE001
    pass
faiss = None
if args.faiss:
    try:
        import faiss as _f
        env["faiss"] = _f.__version__
        env["faiss_num_gpus"] = _f.get_num_gpus()
        faiss = _f if _f.get_num_gpus() > 0 else None
    except Exception as e:  # noqa: BLE001
        env["faiss"] = f"unavailable: {e!r}"
print("ENV", json.dumps(env), flush=True)
json.dump(env, open(os.path.join(args.out, "env.json"), "w"), indent=1)


def authors_fallback(x, c, x_sq16):
    cent_sq = (c ** 2).sum(-1)
    cross = torch.einsum("bnd,bkd->bnk", x, c)
    dist = (x_sq16[:, :, None] + cent_sq[:, None, :] - 2.0 * cross).clamp_min_(0.0)
    return dist.argmin(dim=-1)


def std_fp16(x, c, c_sq):
    return torch.baddbmm(c_sq.unsqueeze(1).to(x.dtype), x, c.transpose(1, 2), alpha=-2.0).argmin(dim=-1)


def std_fp32(x, c, c_sq):
    return torch.baddbmm(c_sq.unsqueeze(1), x.float(), c.float().transpose(1, 2), alpha=-2.0).argmin(dim=-1)


def std_chunk(x, c, c_sq, chunk=262144):
    B, N, _ = x.shape
    out = torch.empty((B, N), dtype=torch.int64, device=x.device)
    bias = c_sq.unsqueeze(1).to(x.dtype)
    ct = c.transpose(1, 2)
    for s in range(0, N, chunk):
        out[:, s:s + chunk] = torch.baddbmm(bias, x[:, s:s + chunk], ct, alpha=-2.0).argmin(dim=-1)
    return out


def unfused(x, c, x_sq, c_sq):
    cross = torch.bmm(x, c.transpose(1, 2)).float()
    return (x_sq[:, :, None] + c_sq[:, None, :] - 2.0 * cross).argmin(dim=-1)


def time_all(fn, reps, warmup):
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1e3  # includes compilation / autotuning for compiled and autotuned arms
    for _ in range(warmup - 1):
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
    return first, ts


def gpu_state():
    """SM/memory clocks, temperature and power, logged around every method so throttling can be ruled out."""
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable {e!r}"


def finite_median(v):
    v = [x for x in v if x == x]
    return (statistics.median(v) if v else float("nan")), len(v)


def peak_extra_gb(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    r = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    return peak / 2 ** 30, r


@torch.no_grad()
def reference(x, c, chunk=32768):
    """fp64 nearest centroid for every row: (ids [B,N] int64, best squared distance [B,N] fp64)."""
    B, N, _ = x.shape
    ids = torch.empty((B, N), dtype=torch.int64, device=dev)
    best = torch.empty((B, N), dtype=torch.float64, device=dev)
    for b in range(B):
        cb = c[b].double()
        csq = (cb ** 2).sum(-1)
        for s in range(0, N, chunk):
            xb = x[b, s:s + chunk].double()
            d = (xb ** 2).sum(-1, keepdim=True) + csq[None, :] - 2.0 * xb @ cb.T
            v, i = d.min(dim=1)
            ids[b, s:s + chunk] = i
            best[b, s:s + chunk] = v
    return ids, best


@torch.no_grad()
def check(pick, x, c, ref_ids, best, chunk=262144):
    pick = pick.long().reshape(ref_ids.shape)
    B, N = ref_ids.shape
    K = c.shape[1]
    # a kernel that wrote nothing leaves -1 (buffer is filled with -1 before the call); never index with it
    assert int(pick.min()) >= 0 and int(pick.max()) < K, f"invalid centroid ids: min {int(pick.min())} max {int(pick.max())}"
    same = strict = loose = ties = 0
    for b in range(B):
        for s in range(0, N, chunk):
            xb = x[b, s:s + chunk].double()
            chosen = ((xb - c[b, pick[b, s:s + chunk]].double()) ** 2).sum(-1)
            bb = best[b, s:s + chunk].clamp_min(0)
            gap = (chosen - bb) / bb.abs().clamp_min(1e-3)
            same += int((pick[b, s:s + chunk] == ref_ids[b, s:s + chunk]).sum())
            strict += int((gap > 1e-6).sum())
            loose += int((gap > 2e-2).sum())
            # different id but the same fp64 distance: an exact tie, not an error
            ties += int(((gap.abs() <= 1e-12) & (pick[b, s:s + chunk] != ref_ids[b, s:s + chunk])).sum())
    n = B * N
    return dict(exact_match_pct=100.0 * same / n, strict_violations=strict, violations_tol2e2=loose,
                exact_ties=ties, checked_rows=n)


rows, raw = [], []
csv_path = os.path.join(args.out, "full.csv")
for shape in args.shapes.split(";"):
    B, N, K = (int(v) for v in shape.split(","))
    D = args.d
    compiled = {}  # drop the previous shape's compiled graphs (and CUDA-graph pools) before resetting dynamo
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    if not args.no_compile:
        compiled = dict(
            compile_default=torch.compile(std_fp16, mode="default", dynamic=False),
            compile_max_nocg=torch.compile(std_fp16, mode="max-autotune-no-cudagraphs", dynamic=False),
            compile_max=torch.compile(std_fp16, mode="max-autotune", dynamic=False),
            compile_fp32_max_nocg=torch.compile(std_fp32, mode="max-autotune-no-cudagraphs", dynamic=False),
            compile_unfused_nocg=torch.compile(unfused, mode="max-autotune-no-cudagraphs", dynamic=False))
    for seed in [int(s) for s in args.seeds.split(",")]:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(B, N, D, device=dev, dtype=torch.float16, generator=g)
        c = torch.randn(B, K, D, device=dev, dtype=torch.float16, generator=g)
        x_sq = (x.float() ** 2).sum(-1)
        c_sq = (c.float() ** 2).sum(-1)
        x_sq16 = (x ** 2).sum(-1)
        out = torch.empty((B, N), device=dev, dtype=torch.int32)
        t0 = time.time()
        ref_ids, best = reference(x, c)
        print(f"\n== B={B} N={N} K={K} d={D} seed={seed} | fp64 reference on all {B * N} rows in {time.time() - t0:.1f}s"
              f" | free GPU memory {torch.cuda.mem_get_info()[0] / 1e9:.1f} GB", flush=True)
        methods = {
            "flash": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq),
            "flash_autotune": lambda: euclid_assign_triton(x, c, x_sq, out, c_sq, use_heuristic=False),
            "authors_ref": lambda: euclid_assign_torch_native_chunked(x, c, x_sq),
            "authors_fallback": lambda: authors_fallback(x, c, x_sq16),
            "std_fp16": lambda: std_fp16(x, c, c_sq),
            "std_fp32acc": lambda: std_fp32(x, c, c_sq),
            "std_chunk": lambda: std_chunk(x, c, c_sq),
        }
        for name, f in compiled.items():
            if name == "compile_unfused_nocg":
                methods[name] = (lambda f=f: f(x, c, x_sq, c_sq))
            else:
                methods[name] = (lambda f=f: f(x, c, c_sq))
        if faiss is not None and B == 1:
            try:  # any FAISS problem drops only the FAISS arm
                import faiss.contrib.torch_utils  # noqa: F401  (enables torch tensors in index.search)
                res_f = faiss.StandardGpuResources()
                try:  # run FAISS on torch's current stream if this FAISS build accepts it
                    res_f.setDefaultStream(torch.cuda.current_device(), faiss.cast_integer_to_cudastream_t(
                        torch.cuda.current_stream().cuda_stream))
                    env_stream = "torch current stream"
                except Exception as e:  # noqa: BLE001
                    env_stream = f"FAISS default stream ({e!r:.120})"
                print("faiss stream:", env_stream, flush=True)
                index = faiss.GpuIndexFlatL2(res_f, D)
                index.add(c[0].float().cpu().numpy())
                xf = x[0].float().contiguous()
                Dbuf = torch.empty((N, 1), device=dev, dtype=torch.float32)
                Ibuf = torch.empty((N, 1), device=dev, dtype=torch.int64)

                def faiss_call():
                    # GPU-resident query and output (no host copies). The device-wide synchronize makes the CUDA-event
                    # timing cover FAISS's kernels whichever stream they ran on.
                    index.search(xf, 1, D=Dbuf, I=Ibuf)
                    torch.cuda.synchronize()
                    return Ibuf[:, 0]
                methods["faiss_flat_l2"] = faiss_call
            except Exception as e:  # noqa: BLE001
                print("faiss arm unavailable:", repr(e), flush=True)
        if args.methods:
            keep = set(args.methods.split(","))
            methods = {k: v for k, v in methods.items() if k in keep}
        res = {}
        # rotate the method order per seed so no method always runs first (cool GPU) or last
        items = list(methods.items())
        k0 = seed % len(items)
        items = items[k0:] + items[:k0]
        for name, fn in items:
            try:
                g_before = gpu_state()
                if name.startswith("flash"):
                    out.fill_(-1)
                first, ts = time_all(fn, args.reps, args.warmup)
                if name.startswith("flash"):
                    out.fill_(-1)  # the checked output must come from the measured call itself
                mem, ids = peak_extra_gb(fn)
                if name == "compile_max" or name == "faiss_flat_l2":
                    # CUDA-graph private pools / FAISS's own allocator are invisible to max_memory_allocated
                    mem = float("nan")
                ids = ids.clone() if ids is not None else out.clone()
                if name.startswith("flash"):
                    ids = out.clone()
                g_after = gpu_state()
                cor = check(ids, x, c, ref_ids, best)
                med = statistics.median(ts)
                res[name] = med
                r = dict(gpu=env["gpu"], cuda=env["cuda"], torch=env["torch"], B=B, N=N, K=K, d=D, seed=seed,
                         method=name, median_ms=med, mean_ms=statistics.mean(ts), std_ms=statistics.pstdev(ts),
                         min_ms=min(ts), max_ms=max(ts), first_call_ms=first, reps=len(ts),
                         peak_extra_GiB=mem, gpu_state_before=g_before, gpu_state_after=g_after, order=k0, **cor)
                rows.append(r)
                raw.append(dict(B=B, N=N, K=K, seed=seed, method=name, times_ms=ts, first_call_ms=first))
                print(f"{name:22s} median {med:9.3f} ms (mean {r['mean_ms']:.3f}, std {r['std_ms']:.3f}, "
                      f"min {r['min_ms']:.3f}, max {r['max_ms']:.3f}; first call {first:.0f} ms) | peak extra "
                      f"{mem:6.2f} GiB | exact {cor['exact_match_pct']:.4f}% strict {cor['strict_violations']}"
                      f"/{cor['checked_rows']} tol2e-2 {cor['violations_tol2e2']} ties {cor['exact_ties']}"
                      f" | gpu {g_before} -> {g_after}", flush=True)
            except Exception as e:  # noqa: BLE001  (record and continue; do not hide)
                torch.cuda.empty_cache()
                print(f"{name:22s} ERROR {e!r}", flush=True)
                rows.append(dict(gpu=env["gpu"], cuda=env["cuda"], torch=env["torch"], B=B, N=N, K=K, d=D,
                                 seed=seed, method=name, error=repr(e)[:300]))
        for r in rows:
            if r.get("seed") == seed and (r["B"], r["N"], r["K"]) == (B, N, K) and "median_ms" in r:
                r["speedup_flash_vs_this"] = r["median_ms"] / res["flash"] if "flash" in res else float("nan")
                r["speedup_flash_autotune_vs_this"] = (r["median_ms"] / res["flash_autotune"]
                                                       if "flash_autotune" in res else float("nan"))
        del methods, items, ref_ids, best, x, c, x_sq, c_sq, x_sq16, out
        for v in ("res_f", "index", "xf", "Dbuf", "Ibuf", "faiss_call", "fn"):
            globals().pop(v, None)
        torch.cuda.empty_cache()
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        json.dump(raw, open(os.path.join(args.out, "raw_times.json"), "w"))
        print("wrote", csv_path, f"({len(rows)} rows so far)", flush=True)

# summary: per shape and method, median over seeds of the per-seed medians, and the seed range.
# DECISION statistic (README run-4 rule 1): ratio of medians = median_seeds(std_fp16) / median_seeds(flash_autotune).
print("\nSUMMARY (median over seeds of per-seed median ms; [min-max over seeds]; n; median of per-seed FlashAssign"
      " speed-up heuristic / autotune; RATIO OF MEDIANS heuristic / autotune; max peak extra GiB; min exact %;"
      " max strict violations; max tol2e-2 violations; max exact ties)")
groups = {}
for r in rows:
    if "median_ms" in r:
        groups.setdefault((r["B"], r["N"], r["K"], r["method"]), []).append(r)
for (B, N, K, m), rs in groups.items():
    med = statistics.median(r["median_ms"] for r in rs)
    s1, n1 = finite_median([r["speedup_flash_vs_this"] for r in rs])
    s2, n2 = finite_median([r["speedup_flash_autotune_vs_this"] for r in rs])
    fl = groups.get((B, N, K, "flash"), [])
    fa = groups.get((B, N, K, "flash_autotune"), [])
    q1 = med / statistics.median(r["median_ms"] for r in fl) if fl else float("nan")
    q2 = med / statistics.median(r["median_ms"] for r in fa) if fa else float("nan")
    mems = [r["peak_extra_GiB"] for r in rs if r["peak_extra_GiB"] == r["peak_extra_GiB"]]
    print(f"B={B} N={N} K={K} {m:22s} {med:9.3f} ms [{min(r['median_ms'] for r in rs):.3f}-"
          f"{max(r['median_ms'] for r in rs):.3f}] n={len(rs)} | {s1:6.2f}x / {s2:6.2f}x (n={n1}/{n2}) | "
          f"ratio {q1:6.2f}x / {q2:6.2f}x | {(max(mems) if mems else float('nan')):6.2f} GiB | "
          f"{min(r['exact_match_pct'] for r in rs):.4f}% strict {max(r['strict_violations'] for r in rs)} "
          f"tol2e-2 {max(r['violations_tol2e2'] for r in rs)} ties {max(r['exact_ties'] for r in rs)}", flush=True)
errs = [r for r in rows if "error" in r]
print(f"ERRORS: {len(errs)}", flush=True)
for r in errs:
    print("ERROR_ROW", r["B"], r["N"], r["K"], r["seed"], r["method"], r["error"], flush=True)

"""Summarise the H200 benchmark CSVs: per shape and method, median over seeds/repeats.

Usage: python falsify/summarize.py results/ > results/SUMMARY.md
"""
import glob
import os
import sys

import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "results"
files = [f for f in glob.glob(os.path.join(d, "*.csv")) if "smoke" not in os.path.basename(f)]
df = pd.concat([pd.read_csv(f).assign(src=os.path.basename(f)) for f in files])
df = df.dropna(subset=["median_ms"])

g = df.groupby(["B", "N", "K", "d", "method"])
s = g.agg(ms=("median_ms", "median"), ms_min=("median_ms", "min"), ms_max=("median_ms", "max"),
          runs=("median_ms", "size"), exact_pct_min=("exact_match_pct", "min"),
          strict_viol_max=("strict_violations", "max"), viol_2e2_max=("violations_tol2e2", "max")).reset_index()

order = ["flash", "flash_autotune", "authors_ref", "authors_fallback", "std_fp16", "std_chunk", "std_fp32acc",
         "compile_default", "compile_max_nocg", "compile_max", "compile_fp32_max_nocg", "compile_unfused_nocg"]
print("# H200 summary (median over all runs of each shape)\n")
for (B, N, K, dd), sub in s.groupby(["B", "N", "K", "d"]):
    sub = sub.set_index("method").reindex([m for m in order if m in set(sub.method)])
    fl, fa = sub.loc["flash", "ms"], sub.loc["flash_autotune", "ms"]
    print(f"## B={B}, N={N}, K={K}, d={dd}\n")
    print("| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |")
    print("|---|---|---|---|---|---|---|")
    for m, r in sub.iterrows():
        print(f"| {m} | {r.ms:.2f} ({r.ms_min:.2f}-{r.ms_max:.2f}) | {int(r.runs)} | "
              f"{r.ms / fl:.2f}x / {r.ms / fa:.2f}x | {r.exact_pct_min:.3f} | {int(r.strict_viol_max)} | {int(r.viol_2e2_max)} |")
    print()

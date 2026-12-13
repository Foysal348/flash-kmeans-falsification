# Flash-KMeans (arXiv 2603.09229): the FlashAssign speedup claim, re-measured on H200

**Verdict: FALSIFIED** under the claim card's criterion. Evidence strength: moderate to strong (see caveats).

**Claim (paper, Figure 4 left).** FlashAssign is 17.5–21.2x faster than the standard assignment on an H200 at d=128. At the headline shape (B=1, N=1M, K=8192) the paper reports 122.5 ms → 5.8 ms.

**Criterion (claim card).** On an H200 or comparable Hopper GPU, with a reasonable standard baseline (PyTorch/cuBLAS matmul + argmin), the claim is falsified if the speedup at the headline shape is well below ~10x, or if the assignments are not exact.

## Result at the headline shape

Setup: 1× NVIDIA H200, paper stack (torch 2.7.1+cu128, triton 3.3.1, CUDA 12.8), fp16 inputs, TF32 off. 7 runs (seeds 0–4, plus the headline shape inside the two paper-shape runs); medians, range in brackets.

| baseline | ms | FlashAssign speedup (heuristic / autotuned) |
|---|---|---|
| FlashAssign, default heuristic | 7.48 (7.47–7.53) | – |
| FlashAssign, autotuned | 6.12 (6.05–6.15) | – |
| **one cuBLAS call: `baddbmm(‖c‖², x, cᵀ, α=−2).argmin(-1)`, fp16** | **43.93** | **5.87x / 7.18x** |
| same, in 262k-row chunks | 43.35 | 5.80x / 7.08x |
| same, fp32 | 99.21 | 13.27x / 16.21x |
| authors' own baseline (`euclid_assign_torch_native_chunked`) | 121.69 | 16.27x / 19.89x |

1. **The paper's baseline reproduces.** The authors' chunked torch function gives 121.7 ms against the paper's 122.5 ms, and it matches at every paper shape (14.3 / 58.5 / 121.7 / 60.8 / 28.9 / 119.9 ms vs the paper's ~14.6 / 57.3 / 122.5 / 61.2 / 29.3 / 114.6). So the paper's numbers are measured honestly, and against that baseline I get 16–20x.
2. **That baseline is slow, though.** A single standard `baddbmm` + `argmin`, which is exactly the "PyTorch/cuBLAS matmul + argmin" the criterion names, runs 2.8x faster than the authors' function. Its exactness is the same as the authors' baseline.
3. **Against it, FlashAssign is 5.9x (default) / 7.2x (autotuned) faster.** That is well below ~10x. Across all six paper shapes the range is 4.6–5.9x (default) / 5.6–7.2x (autotuned). The full table is in [results/SUMMARY.md](results/SUMMARY.md).
4. **Exactness holds for FlashAssign.** It matched an fp64 `cdist` reference on 100% of checked rows in every run, with 0 violations. The fp16 baselines (the authors' and mine) differ on ~0.25–0.33% of rows, but only at near-ties: 0 violations at 2e-2 relative tolerance. The exactness branch of the criterion is not triggered.
5. **Side finding.** The paper says its default heuristic is within 0.3% of autotuning. On H200 I measured a gap of about 22% at the headline shape (7.48 vs 6.12 ms).

## Caveats

- "Well below ~10x" is not a precise threshold. 5.9x / 7.2x is clearly below 10x, but the call is a judgement.
- Against an **exact fp32** baseline, the speedup is 13–16x. If the "standard" baseline must be exact, the claim is closer to holding, though still below 17.5x.
- I did not measure `torch.compile` or hand-written fused baselines. Those can only be faster than `baddbmm`, which would push the speedup lower, not higher.
- The authors' selftest (`logs/authors_selftest.log`) reports a single near-tie mismatch against its own fp16 reference. This is not evidence against FlashAssign's exactness, which I checked against fp64.
- One GPU and one node. Run-to-run spread was under 1%.

## Repository layout

```
falsify/
  bench_assign.py    benchmark that produced every number above (sha256 c06e98a9...; all methods + fp64 exactness check)
  bench_compile.py   follow-up: torch.compile baselines (default / max-autotune, fp16 / fp32), same protocol
  summarize.py       builds results/SUMMARY.md from the CSVs
results/             raw CSVs from the H200 run, SUMMARY.md, pip_freeze.txt, nvidia_smi_end.txt
logs/                full stdout of every job, the authors' selftest and the complete VM run log (run_all.log)
docs/LOR_PROMPTS.md  the exact prompts used to run the jobs on a cloud H200 VM
```

## Reproduce

On an H200 (the exact sequence I ran is in `logs/run_all.log`):

```
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128   # brings triton 3.3.1
git clone https://github.com/svg-project/flash-kmeans.git && cd flash-kmeans && pip install -e .
cp <this repo>/falsify/bench_assign.py falsify/
python falsify/bench_assign.py --shapes 1,1048576,8192 --seed 0 --out results/bench_main.csv   # repeat for seeds 1-4
python falsify/bench_assign.py --shapes '1,1048576,1024;1,1048576,4096;1,1048576,8192;1,524288,8192;32,65536,1024;32,65536,4096' --out results/bench_paper_shapes.csv
python <this repo>/falsify/summarize.py results
```

The script I ran has sha256 `c06e98a9c8e1e66fe9d1ea9c285f907e64da21b7238636444bba560bfd2cf256` (logged in `logs/run_all.log`).

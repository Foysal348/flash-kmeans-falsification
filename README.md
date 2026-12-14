# Flash-KMeans (arXiv 2603.09229): the FlashAssign speedup claim, re-measured on H200

**Verdict: FALSIFIED** under the claim card's criterion. Evidence strength: strong. A plain `torch.compile` of the textbook distance formula brings FlashAssign's advantage down to about 2x.

**Claim (paper, Figure 4 left).** FlashAssign is 17.5–21.2x faster than the standard assignment on an H200 at d=128. At the headline shape (B=1, N=1M, K=8192) the paper reports 122.5 ms → 5.8 ms.

**Criterion (claim card).** On an H200 or comparable Hopper GPU, with a reasonable standard baseline (PyTorch/cuBLAS matmul + argmin), the claim is falsified if the speedup at the headline shape is well below ~10x, or if the assignments are not exact.

**Decision rule for runs 1–3 (post hoc).** I wrote this rule down after the runs. The 10x threshold and the exactness requirement come from the claim card, not from me. The rule: FALSIFIED if, at the headline shape, the default FlashAssign is less than 10x faster than the fastest standard PyTorch/cuBLAS baseline (matmul + argmin, no hand-written kernel) that agrees with fp64 on at least 99% of assignments, or if FlashAssign's assignments are not exact against fp64. Measured: 1.81x against the compiled baseline (99.84% agreement) and 5.87x against the eager one, with FlashAssign 100% exact. Run 4 has its own rule, committed before it started (next section); where the two differ, the run-4 rule decides the run-4 verdict, and this rule is kept only as the record of runs 1–3. Both speed-ups are below 10x.

**Baseline choice.** A speedup is only as meaningful as the baseline it is measured against, so I did not stop at one baseline. I first reproduced the authors' own baseline (121.7 ms against the paper's 122.5 ms) to confirm my setup matches theirs. Then I measured progressively stronger standard baselines, ending with the strongest one I could build from plain PyTorch. For runs 1–3 the verdict rests on that strongest baseline; run 4 decides against eager `std_fp16` (the baseline the criterion names) and keeps the compiled baselines as secondary evidence. I checked FlashAssign's assignments for exactness against fp64.

## The authors' own definition of "standard" (OpenReview forum WVswOFOoe5)

- **The question.** Reviewer LLwd asked what the Figure 4 "standard" assignment is.
- **The authors' answer.** In their rebuttal (note uT8Xn5k14a), the authors said it is eager PyTorch that materializes the **FP32** N×K distance matrix before argmin (CUDA 12.8, D = 128).
- **My numbers against that baseline.** My `std_fp32acc` arm is exactly this: the same fp16 inputs, with an fp32 N×K matrix.
  - Eager fp32: 99.21 ms. FlashAssign is 13.27x (default) / 16.21x (autotuned) faster.
  - `torch.compile`, fp32: 89.74 ms. FlashAssign is 12.00x / 14.78x faster.
  - The authors' own chunked baseline: 121.69 ms. FlashAssign is 16.27x / 19.89x faster, close to the paper's 21.2x.
  - So against the baseline the authors describe, the speed-up is above the claim card's ~10x line.
  - My FALSIFIED verdict rests on the fp16 standard baselines (eager `baddbmm` 5.87x / 7.18x, compiled 1.81x / 2.23x).
  - Those baselines are not exact: they agree with fp64 on about 99.8% of assignments, while FlashAssign is 100% exact.
  - The claim card asks for "a reasonable standard baseline (PyTorch/cuBLAS matmul + argmin)" and does not fix its precision. A reader who requires the baseline to be exact, or to match the authors' FP32 definition, should read the speed claim as holding at 12–16x (below the paper's 17.5–21.2x, above 10x).
- **The authors' own statements on precision do not agree with each other:**
  - the repository README says the in-core plots were "Tested on NVIDIA H200 GPU with FP16 precision";
  - the rebuttal to reviewer CC8g says "All latency comparisons use FP32";
  - the rebuttal to reviewer YLVM reports a B200 comparison "with FP16 inputs";
  - the paper itself names no precision anywhere.
- **Exactness wording.** In the same rebuttal (uT8Xn5k14a) the authors write that they will replace "identical" with "numerically equivalent convergence".

## Run 4: decision rules, committed and pushed before run 4 started

Run 4 (`falsify/bench_full.py`) adds, at all six Figure 4 shapes and over seeds 0–4: peak extra GPU memory for every method, exactness on all B×N rows against fp64, all raw per-repetition times, a FAISS GPU brute-force arm, and a repeat at the headline shape on a CUDA 13 build of PyTorch. Fixed in advance:

1. **Speed (verdict basis).** The baseline is the one the criterion names: eager `baddbmm` + `argmin` (`std_fp16`). Statistic: ratio of medians, i.e. (median over the 5 seeds of the per-seed median time of `std_fp16`) / (the same for autotuned FlashAssign), at B=1, N=1M, K=8192; it is printed as `ratio … / …` in the SUMMARY line of `std_fp16` (second value). `std_fp16` must agree with fp64 on at least 99% of assignments at every seed; if it does not, the next-fastest eager standard baseline that does is used. The verdict stays **FALSIFIED** if the autotuned FlashAssign (the paper-favourable arm) is less than 10x faster than this baseline. The paper's 17.5–21.2x range is checked and reported at all six shapes; only the headline shape decides. If it is 10x or more, the speed branch is **not** falsified and I will say so. Compiled baselines are reported as secondary evidence and do not decide the verdict.
2. **Exactness.** The exactness branch triggers if FlashAssign has any violation at the 2e-2 relative tolerance on any row of any shape and seed (`tol2e-2` in the SUMMARY). I also report strict violations (picked centroid farther than the fp64 nearest by >1e-6 relative) and exact fp64 ties (different id, same distance; these are not errors). The checked ids come from a separate call made after timing, into an output buffer filled with −1 first, so a kernel that writes nothing cannot pass on stale ids.
3. **Memory.** Reported per method and shape. It does not decide the verdict. If FlashAssign's peak extra memory stays below 1 GiB while the eager baselines and the `*_nocg` compiled baselines materialize the N×K matrix, I state that the paper's memory claim holds. `compile_max` (CUDA graphs keep a private pool) and FAISS (its own allocator) are not visible to `max_memory_allocated`, so their memory is recorded as NaN.
4. **Second stack.** Stack B counts as CUDA 13 only if `torch.version.cuda` starts with 13; otherwise it is labelled with its real CUDA version. If the CUDA 13 headline speed-up (autotuned vs `std_fp16`) is 10x or more while the paper stack gives less, I report the verdict as stack-dependent.
5. **FAISS.** Reported if it runs, with the error if it does not; it does not decide the verdict. FAISS runs on fp32 copies (made outside the timed region) and each timed FAISS call ends with a device-wide synchronize (so the timing covers its kernels on whatever stream it uses; this adds a few microseconds), so its time is not a like-for-like fp16 comparison.
6. **Fairness and hardware.** Every arm gets the same precomputed squared norms where it uses them. The method order is rotated per seed, and SM/memory clocks, temperature and power are logged before and after every method, so clock drift or throttling can be checked afterwards. All arms, compiled and eager, run on the same VM in the same process.

## Run 4 result: FALSIFIED under the pre-registered run-4 rule

1× H200, harness `bench_full.py` sha256 `522d580d…` (as committed), raw data in [results/run4/](results/run4/). Paper stack: torch 2.7.1+cu128, triton 3.3.1, 5 seeds. Stack B: torch 2.14.1+cu130 (`torch.version.cuda` = 13.0), 3 seeds.

1. **Speed (decides).** At B=1, N=1M, K=8192, autotuned FlashAssign takes 6.20 ms and eager `std_fp16` 43.93 ms. The ratio of medians is **7.08x**, below 10x. `std_fp16` agrees with fp64 on at least 99.73% of rows at every seed, so it is the deciding baseline. Default FlashAssign: 5.87x.
   - All six paper shapes: 5.57–7.08x (autotuned) and 4.59–5.88x (default) against `std_fp16`. That is below the paper's 17.5–21.2x at every shape.
2. **Exactness.** FlashAssign has 0 violations at 2e-2 and 0 strict violations on every row, shape and seed. The exactness branch is not triggered.
3. **Memory.** FlashAssign's peak extra memory is 0.00 GiB at every shape. Eager and `*_nocg` baselines use up to 33 GiB. **The paper's memory claim holds.**
4. **Second stack (CUDA 13).** 7.96x at the headline shape, also below 10x. The verdict is not stack-dependent.
5. **FAISS.** Not measured. In an earlier attempt of this run, the FAISS GPU arm (faiss 1.14.1 pip build) killed the whole process on the H200. That cannot be caught inside Python, so the arm was dropped and run 4 was restarted without it. FAISS never decided the verdict.
6. **The authors' FP32 definition of "standard" (secondary).** Against FP32 baselines, which do not decide under the rule, the same run gives:
   - eager `std_fp32acc`: 16.09x;
   - compiled `compile_fp32_max_nocg`: 14.66x;
   - the authors' own function: 19.64x.
   
   So the claim of more than 10x holds only against FP32 or slower baselines (see the section above).
7. **Secondary.** Compiled fp16 baselines give 5.38x (`compile_max_nocg`, stack A) and 3.05x (stack B), with 99.77% agreement on stack B. The default heuristic is 21% slower than autotuning on stack A and 40% slower on stack B, against the paper's "within 0.3%".

## Result at the headline shape

Two runs on two separate 1× H200 VMs, both on the paper stack. Run 1 (`bench_assign.py`) times eager baselines; run 2 (`bench_compile.py`) times `torch.compile` baselines and re-times FlashAssign and the eager `baddbmm` baseline in the same process. Common setup: 1× NVIDIA H200, paper stack (torch 2.7.1+cu128, triton 3.3.1, CUDA 12.8), fp16 inputs, TF32 off. 7 runs (seeds 0–4, plus the headline shape inside the two paper-shape runs); medians, range in brackets.

| baseline | ms | FlashAssign speedup (heuristic / autotuned) |
|---|---|---|
| FlashAssign, default heuristic | 7.48 (7.47–7.53) | – |
| FlashAssign, autotuned | 6.12 (6.05–6.15) | – |
| **one cuBLAS call: `baddbmm(‖c‖², x, cᵀ, α=−2).argmin(-1)`, fp16** | **43.93** | **5.87x / 7.18x** |
| same, in 262k-row chunks | 43.35 | 5.80x / 7.08x |
| same, fp32 | 99.21 | 13.27x / 16.21x |
| authors' own baseline (`euclid_assign_torch_native_chunked`) | 121.69 | 16.27x / 19.89x |
| *run 2:* FlashAssign default / autotuned (re-timed) | 7.48 / 6.07 | – |
| *run 2:* eager `baddbmm` fp16 (re-timed) | 43.92 | 5.87x / 7.23x |
| *run 2:* `torch.compile(baddbmm…argmin)`, max-autotune | 33.33 | 4.46x / 5.49x |
| ***run 2:* `torch.compile` of `‖x‖² + ‖c‖² − 2·bmm(x, cᵀ)` then `argmin`, max-autotune** | **13.56** | **1.81x / 2.23x** |
| *run 2:* same as the line above but fp32 `baddbmm` (exact) | 89.74 | 12.00x / 14.78x |

1. **The paper's baseline reproduces.** The authors' chunked torch function gives 121.7 ms against the paper's 122.5 ms, and it matches at every paper shape (14.3 / 58.5 / 121.7 / 60.8 / 28.9 / 119.9 ms vs the paper's ~14.6 / 57.3 / 122.5 / 61.2 / 29.3 / 114.6). So the paper's numbers are measured honestly, and against that baseline I get 16–20x.
2. **That baseline is slow, though.** A single standard `baddbmm` + `argmin`, which is exactly the "PyTorch/cuBLAS matmul + argmin" the criterion names, runs 2.8x faster than the authors' function. Its exactness is the same as the authors' baseline.
3. **Against it, FlashAssign is 5.9x (default) / 7.2x (autotuned) faster.** That is well below ~10x. Across all six paper shapes the range is 4.6–5.9x (default) / 5.6–7.2x (autotuned). The full table is in [results/SUMMARY.md](results/SUMMARY.md).
4. **With `torch.compile`, the gap shrinks to about 2x.** Writing the distance the textbook way (`‖x‖² + ‖c‖² − 2·x·cᵀ`, fp16 matmul, fp32 elementwise) and compiling it with Inductor's `max-autotune` gives 13.56 ms at the headline shape. FlashAssign is then only **1.81x (default) / 2.23x (autotuned)** faster, and 1.68–1.97x / 1.84–2.23x across all six paper shapes ([results/compile/SUMMARY.md](results/compile/SUMMARY.md)). Unlike FlashAssign, the compiled baseline needs no hand-written kernel: it is plain PyTorch. It is also slightly more accurate than the eager fp16 baselines (99.84% exact match against fp64 vs 99.69%, 0 violations at 2e-2). I inspected how it gets there (run 3, [results/inspect/](results/inspect/), generated code in `torch_compile_debug.tgz`). Inductor emits only two kernels: one cuBLAS GEMM (`extern_kernels.bmm`) that writes the full N×K fp16 distance matrix (17.2 GB, measured peak extra memory 17.19 GB), then one generated Triton reduction (`triton_red_fused__to_copy_add_argmin_mul_sub_0`) that reads that matrix once, adds the norms, and takes the argmin. It does not fuse or tile anything the way FlashAssign does. It just avoids the eager path's wasted passes. The profiler shows where eager `baddbmm` loses time: it first copies the broadcast `‖c‖²` bias into the 17.2 GB output (13.4 ms), and then eager `argmin` takes 17.4 ms. The GEMM itself takes 14.0 ms. So a conventional, fully materializing two-kernel pipeline already comes within about 2x of FlashAssign. FlashAssign uses no extra memory (0.00 GB peak extra); that is its real advantage, not a 17–21x speed gap.
5. **Exactness holds for FlashAssign.** It matched an fp64 `cdist` reference on 100% of checked rows in every run, with 0 violations. The fp16 baselines (the authors' and mine) differ on ~0.25–0.33% of rows, but only at near-ties: 0 violations at 2e-2 relative tolerance. The exactness branch of the criterion is not triggered.
6. **Side finding.** The paper says its default heuristic is within 0.3% of autotuning. On H200 I measured a gap of about 22% at the headline shape (7.48 vs 6.12 ms).

## Caveats

- "Well below ~10x" is not a precise threshold. 5.9x / 7.2x is clearly below 10x, but the call is a judgement.
- Against an **exact fp32** baseline, the speedup is 12–16x (eager or compiled). If the "standard" baseline has to be bit-exact, the claim is closer to holding, though still below the paper's 17.5x. The criterion names a "PyTorch/cuBLAS matmul + argmin" baseline, which is fp16 in the authors' own code.
- The best baseline (1.8x / 2.2x) is a compiled one. The verdict does not depend on it: the eager single-call cuBLAS baseline already gives 5.9x / 7.2x.
- I did not write a custom fused kernel for the baseline. One could only make the baseline faster and the speedup smaller.
- The authors' selftest (`logs/authors_selftest.log`) reports a single near-tie mismatch against its own fp16 reference. This is not evidence against FlashAssign's exactness, which I checked against fp64.
- One GPU model, two separate VMs. FlashAssign and eager `baddbmm` timings agree between the two VMs to within 1% (7.48 vs 7.48 ms, 43.93 vs 43.92 ms). Run-to-run spread was under 1%, except the compiled fused baseline (13.1–16.2 ms; median used).

## Compute

Each run used a fresh 1× H200 VM on Lor Compute (Mirendil's hackathon credit), driven by the Lor agent with the prompts in `docs/LOR_PROMPTS.md`. All VMs were deleted after the run: `lor vm get` reported `VM_STATE_DELETED`, at 2026-12-12T19:41:05Z (run 1), 2026-12-13T13:39:59Z (run 2) and 2026-12-13T16:05:50Z (run 3, kernel inspection). Estimated GPU cost was about $1.16, $1.15 and $0.34 (VM rate $5.43/h × runtime, as reported by the agent).

## Repository layout

```
falsify/
  bench_assign.py    benchmark that produced every number above (sha256 c06e98a9...; all methods + fp64 exactness check)
  bench_compile.py   run 2: torch.compile baselines (sha256 5d6c7a17...), same inputs, timing and fp64 check
  inspect_compile.py run 3: profiler kernel tables, peak memory and Inductor code (sha256 ec89223e...)
  summarize.py       builds results/SUMMARY.md from the CSVs
results/             run 1 CSVs and SUMMARY.md; results/compile/ = run 2 CSVs and SUMMARY.md; pip_freeze, nvidia-smi;
                     results/inspect/ = run 3 kernel tables, inspect_summary.json, generated code (torch_compile_debug.tgz)
logs/                full stdout of every job and the VM run log (run_all.log); logs/compile/ = run 2
lor_runs/            the cloud agent's verbatim reports and the original results tarballs of all three runs
docs/LOR_PROMPTS.md  the exact prompts used (run 3: docs/LOR_PROMPT_D.txt) to run the jobs on a cloud H200 VM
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

For run 2, replace the script with `bench_compile.py` and the output names with `compile_*` (sequence in `logs/compile/run_all.log`). For run 3: `TORCH_COMPILE_DEBUG=1 TORCH_LOGS=output_code python falsify/inspect_compile.py --out results/inspect`.

The run 1 script has sha256 `c06e98a9c8e1e66fe9d1ea9c285f907e64da21b7238636444bba560bfd2cf256` (logged in `logs/run_all.log`).

## Agent trace

Raw Claude Code session (personal data removed): [Foysal348/neurips26-falsification-trace](https://huggingface.co/datasets/Foysal348/neurips26-falsification-trace). The GPU/CPU runs were executed on Lor Compute VMs from the prompts in `docs/` (Lor's outputs are in this repository).

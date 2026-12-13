# H200 summary (median over all runs of each shape)

## B=1, N=524288, K=8192, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 3.84 (3.84-3.84) | 1 | 1.00x / 1.27x | 100.000 | 0 | 0 |
| flash_autotune | 3.02 (3.02-3.02) | 1 | 0.79x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 21.67 (21.67-21.67) | 1 | 5.65x / 7.17x | 99.740 | 52 | 0 |
| compile_default | 17.88 (17.88-17.88) | 1 | 4.66x / 5.91x | 99.740 | 52 | 0 |
| compile_max_nocg | 16.41 (16.41-16.41) | 1 | 4.28x / 5.43x | 99.740 | 52 | 0 |
| compile_max | 16.48 (16.48-16.48) | 1 | 4.30x / 5.45x | 99.740 | 52 | 0 |
| compile_fp32_max_nocg | 44.91 (44.91-44.91) | 1 | 11.71x / 14.86x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 6.64 (6.64-6.64) | 1 | 1.73x / 2.20x | 99.875 | 25 | 0 |

## B=1, N=1048576, K=1024, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 0.91 (0.91-0.91) | 1 | 1.00x / 1.09x | 100.000 | 0 | 0 |
| flash_autotune | 0.83 (0.83-0.83) | 1 | 0.92x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 4.63 (4.63-4.63) | 1 | 5.09x / 5.57x | 99.835 | 33 | 0 |
| compile_default | 5.32 (5.32-5.32) | 1 | 5.85x / 6.39x | 99.835 | 33 | 0 |
| compile_max_nocg | 2.11 (2.11-2.11) | 1 | 2.32x / 2.53x | 99.830 | 34 | 0 |
| compile_max | 2.26 (2.26-2.26) | 1 | 2.48x / 2.71x | 99.830 | 34 | 0 |
| compile_fp32_max_nocg | 11.47 (11.47-11.47) | 1 | 12.60x / 13.77x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 1.53 (1.53-1.53) | 1 | 1.68x / 1.84x | 99.925 | 15 | 0 |

## B=1, N=1048576, K=4096, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 3.80 (3.80-3.80) | 1 | 1.00x / 1.26x | 100.000 | 0 | 0 |
| flash_autotune | 3.03 (3.03-3.03) | 1 | 0.80x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 17.58 (17.58-17.58) | 1 | 4.63x / 5.81x | 99.760 | 48 | 0 |
| compile_default | 19.48 (19.48-19.48) | 1 | 5.13x / 6.44x | 99.760 | 48 | 0 |
| compile_max_nocg | 16.61 (16.61-16.61) | 1 | 4.37x / 5.49x | 99.760 | 48 | 0 |
| compile_max | 16.72 (16.72-16.72) | 1 | 4.40x / 5.53x | 99.760 | 48 | 0 |
| compile_fp32_max_nocg | 45.03 (45.03-45.03) | 1 | 11.86x / 14.88x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 6.61 (6.61-6.61) | 1 | 1.74x / 2.18x | 99.820 | 35 | 0 |

## B=1, N=1048576, K=8192, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 7.48 (7.48-7.53) | 6 | 1.00x / 1.23x | 100.000 | 0 | 0 |
| flash_autotune | 6.07 (6.04-6.10) | 6 | 0.81x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 43.92 (43.91-43.92) | 6 | 5.87x / 7.23x | 99.685 | 62 | 0 |
| compile_default | 36.29 (36.28-36.29) | 6 | 4.85x / 5.98x | 99.685 | 62 | 0 |
| compile_max_nocg | 33.33 (33.32-33.33) | 6 | 4.46x / 5.49x | 99.685 | 62 | 0 |
| compile_max | 33.45 (33.44-33.45) | 6 | 4.47x / 5.51x | 99.685 | 62 | 0 |
| compile_fp32_max_nocg | 89.74 (89.73-89.82) | 6 | 12.00x / 14.78x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 13.56 (13.26-13.72) | 6 | 1.81x / 2.23x | 99.840 | 32 | 0 |

## B=32, N=65536, K=1024, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 1.74 (1.74-1.74) | 1 | 1.00x / 1.07x | 100.000 | 0 | 0 |
| flash_autotune | 1.62 (1.62-1.62) | 1 | 0.93x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 10.33 (10.33-10.33) | 1 | 5.95x / 6.38x | 99.769 | 148 | 0 |
| compile_default | 11.83 (11.83-11.83) | 1 | 6.81x / 7.30x | 99.769 | 148 | 0 |
| compile_max_nocg | 9.05 (9.05-9.05) | 1 | 5.21x / 5.58x | 99.769 | 148 | 0 |
| compile_max | 9.33 (9.33-9.33) | 1 | 5.37x / 5.76x | 99.769 | 148 | 0 |
| compile_fp32_max_nocg | 22.89 (22.89-22.89) | 1 | 13.18x / 14.13x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 3.41 (3.41-3.41) | 1 | 1.97x / 2.11x | 99.889 | 71 | 0 |

## B=32, N=65536, K=4096, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 7.51 (7.51-7.51) | 1 | 1.00x / 1.25x | 100.000 | 0 | 0 |
| flash_autotune | 6.01 (6.01-6.01) | 1 | 0.80x / 1.00x | 100.000 | 0 | 0 |
| std_fp16 | 38.08 (38.08-38.08) | 1 | 5.07x / 6.34x | 99.730 | 173 | 0 |
| compile_default | 41.83 (41.83-41.83) | 1 | 5.57x / 6.96x | 99.730 | 173 | 0 |
| compile_max_nocg | 36.06 (36.06-36.06) | 1 | 4.80x / 6.00x | 99.730 | 173 | 0 |
| compile_max | 36.33 (36.33-36.33) | 1 | 4.84x / 6.05x | 99.730 | 173 | 0 |
| compile_fp32_max_nocg | 90.17 (90.17-90.17) | 1 | 12.01x / 15.01x | 100.000 | 0 | 0 |
| compile_unfused_nocg | 13.40 (13.40-13.40) | 1 | 1.79x / 2.23x | 99.884 | 74 | 0 |


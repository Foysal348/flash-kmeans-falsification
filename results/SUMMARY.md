# H200 summary (median over all runs of each shape)

## B=1, N=524288, K=8192, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 3.82 (3.82-3.82) | 2 | 1.00x / 1.26x | 100.000 | 0 | 0 |
| flash_autotune | 3.04 (3.01-3.06) | 2 | 0.79x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 60.86 (60.84-60.89) | 2 | 15.93x / 20.04x | 99.735 | 53 | 0 |
| authors_fallback | 33.51 (33.50-33.53) | 2 | 8.77x / 11.04x | 99.045 | 191 | 0 |
| std_fp16 | 21.67 (21.67-21.68) | 2 | 5.67x / 7.14x | 99.740 | 52 | 0 |
| std_chunk | 21.70 (21.70-21.71) | 2 | 5.68x / 7.15x | 99.740 | 52 | 0 |
| std_fp32acc | 49.64 (49.63-49.65) | 2 | 12.99x / 16.35x | 100.000 | 0 | 0 |

## B=1, N=1048576, K=1024, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 0.91 (0.91-0.91) | 2 | 1.00x / 1.09x | 100.000 | 0 | 0 |
| flash_autotune | 0.83 (0.83-0.84) | 2 | 0.91x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 14.35 (14.35-14.35) | 2 | 15.78x / 17.26x | 99.790 | 42 | 0 |
| authors_fallback | 7.57 (7.57-7.57) | 2 | 8.32x / 9.11x | 99.310 | 138 | 0 |
| std_fp16 | 4.64 (4.64-4.64) | 2 | 5.10x / 5.58x | 99.770 | 46 | 0 |
| std_chunk | 4.67 (4.67-4.67) | 2 | 5.14x / 5.62x | 99.770 | 46 | 0 |
| std_fp32acc | 12.12 (12.12-12.13) | 2 | 13.33x / 14.58x | 100.000 | 0 | 0 |

## B=1, N=1048576, K=4096, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 3.80 (3.80-3.80) | 2 | 1.00x / 1.25x | 100.000 | 0 | 0 |
| flash_autotune | 3.03 (3.01-3.04) | 2 | 0.80x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 58.48 (58.48-58.49) | 2 | 15.39x / 19.31x | 99.710 | 58 | 0 |
| authors_fallback | 29.26 (29.26-29.26) | 2 | 7.70x / 9.66x | 99.195 | 161 | 0 |
| std_fp16 | 17.57 (17.56-17.57) | 2 | 4.62x / 5.80x | 99.695 | 61 | 0 |
| std_chunk | 17.22 (17.22-17.22) | 2 | 4.53x / 5.69x | 99.695 | 61 | 0 |
| std_fp32acc | 45.85 (45.83-45.87) | 2 | 12.06x / 15.14x | 100.000 | 0 | 0 |

## B=1, N=1048576, K=8192, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 7.48 (7.47-7.53) | 7 | 1.00x / 1.22x | 100.000 | 0 | 0 |
| flash_autotune | 6.12 (6.05-6.15) | 7 | 0.82x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 121.69 (121.64-121.78) | 7 | 16.27x / 19.89x | 99.675 | 64 | 0 |
| authors_fallback | 67.20 (67.19-67.31) | 7 | 8.99x / 10.98x | 99.100 | 179 | 0 |
| std_fp16 | 43.93 (43.93-43.96) | 7 | 5.87x / 7.18x | 99.685 | 62 | 0 |
| std_chunk | 43.35 (43.34-43.40) | 7 | 5.80x / 7.08x | 99.685 | 62 | 0 |
| std_fp32acc | 99.21 (99.20-99.26) | 7 | 13.27x / 16.21x | 100.000 | 0 | 0 |

## B=32, N=65536, K=1024, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 1.76 (1.74-1.77) | 2 | 1.00x / 1.08x | 100.000 | 0 | 0 |
| flash_autotune | 1.63 (1.63-1.64) | 2 | 0.93x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 28.88 (28.88-28.89) | 2 | 16.44x / 17.67x | 99.775 | 144 | 0 |
| authors_fallback | 16.44 (16.43-16.44) | 2 | 9.35x / 10.06x | 99.347 | 418 | 0 |
| std_fp16 | 10.34 (10.34-10.35) | 2 | 5.89x / 6.33x | 99.769 | 148 | 0 |
| std_chunk | 10.36 (10.36-10.36) | 2 | 5.90x / 6.34x | 99.769 | 148 | 0 |
| std_fp32acc | 24.25 (24.24-24.25) | 2 | 13.80x / 14.84x | 99.998 | 0 | 0 |

## B=32, N=65536, K=4096, d=128

| method | median ms (min-max) | runs | FlashAssign speedup (heuristic / autotune) | exact match % (min) | strict viol. (max) | viol. @2e-2 (max) |
|---|---|---|---|---|---|---|
| flash | 7.52 (7.52-7.52) | 2 | 1.00x / 1.25x | 100.000 | 0 | 0 |
| flash_autotune | 6.01 (6.00-6.02) | 2 | 0.80x / 1.00x | 100.000 | 0 | 0 |
| authors_ref | 119.89 (119.88-119.90) | 2 | 15.94x / 19.94x | 99.737 | 168 | 0 |
| authors_fallback | 62.31 (62.29-62.33) | 2 | 8.29x / 10.36x | 99.192 | 517 | 0 |
| std_fp16 | 38.16 (38.16-38.16) | 2 | 5.08x / 6.35x | 99.730 | 173 | 0 |
| std_chunk | 38.19 (38.19-38.19) | 2 | 5.08x / 6.35x | 99.730 | 173 | 0 |
| std_fp32acc | 92.02 (91.90-92.14) | 2 | 12.24x / 15.31x | 100.000 | 0 | 0 |


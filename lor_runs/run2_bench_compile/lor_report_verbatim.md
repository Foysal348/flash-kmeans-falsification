# Flash-KMeans torch.compile follow-up: results/ (1x H200 VM, 2026-12-13)

VM 88ecff9a-d3b1-4c76-86cd-06ca847c035d, flash-kmeans commit b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0, bench_compile.py sha256 5d6c7a17b6424dfbe6cb1a83d4a72adbad0f645a83f87c67e3d8939c221e7835. Every file below is verbatim.

## results/compile_main_s0.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,0,flash,7.529664039611816,1.0,1.235878509898764,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash_autotune,6.092560052871704,0.8091410215409557,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp16,43.910545349121094,5.831673912423967,7.207240465102028,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_default,36.27744102478027,4.817936209893705,5.95438382387073,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_max_nocg,33.33014488220215,4.426511555742724,5.470630505560978,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_max,33.44759941101074,4.442110462704668,5.489908859453154,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_fp32_max_nocg,89.73199844360352,11.917131756681876,14.728127037715236,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_unfused_nocg,13.256080150604248,1.7605141585158495,2.1757816148822444,99.86,28,0,20000
````

## results/compile_main_s0.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash                  median     7.530 ms  (min 7.516, max 7.548) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.093 ms  (min 6.037, max 6.121) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.911 ms  (min 43.898, max 43.980) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.277 ms  (min 36.254, max 36.322) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.330 ms  (min 33.302, max 33.447) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.448 ms  (min 33.428, max 33.503) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_fx.py:236: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.
  warnings.warn(
compile_fp32_max_nocg  median    89.732 ms  (min 89.663, max 89.841) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.256 ms  (min 13.083, max 16.159) | exact match 99.860%, strict violations 28/20000, violations at 2e-2 tol 0/20000
wrote results/compile_main_s0.csv (8 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 5.83x (autotuned 7.21x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.82x (autotuned 5.95x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.43x (autotuned 5.47x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.44x (autotuned 5.49x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 11.92x (autotuned 14.73x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.76x (autotuned 2.18x) faster than compile_unfused_nocg
````

## results/compile_main_s1.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,1,flash,7.475712060928345,1.0,1.2262341863609183,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,flash_autotune,6.096479892730713,0.8155049101735525,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_fp16,43.922494888305664,5.8753593678207165,7.204566513977636,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,compile_default,36.2835693359375,4.853526866768028,5.951560568452149,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,compile_max_nocg,33.33254432678223,4.458778515694054,5.467506645355642,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,compile_max,33.447967529296875,4.474218276023763,5.486439407301151,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,compile_fp32_max_nocg,89.79878234863281,12.012070772223064,14.729611829886718,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,compile_unfused_nocg,13.71779203414917,1.834981326507334,2.2501168338971995,99.845,30,0,20000
````

## results/compile_main_s1.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash                  median     7.476 ms  (min 7.467, max 7.554) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.096 ms  (min 6.086, max 6.160) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.922 ms  (min 43.905, max 43.975) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.284 ms  (min 36.263, max 36.341) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.333 ms  (min 33.302, max 33.784) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.448 ms  (min 33.427, max 33.493) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    89.799 ms  (min 89.647, max 90.176) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.718 ms  (min 13.219, max 14.245) | exact match 99.845%, strict violations 30/20000, violations at 2e-2 tol 0/20000
wrote results/compile_main_s1.csv (8 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 5.88x (autotuned 7.20x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.85x (autotuned 5.95x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.46x (autotuned 5.47x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.47x (autotuned 5.49x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 12.01x (autotuned 14.73x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.83x (autotuned 2.25x) faster than compile_unfused_nocg
````

## results/compile_main_s2.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,2,flash,7.478368043899536,1.0,1.2371277524831752,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,flash_autotune,6.0449440479278564,0.8083239568369476,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,std_fp16,43.91756820678711,5.872613911080878,7.265173649016916,99.685,62,0,20000
NVIDIA H200,1,1048576,8192,128,2,compile_default,36.29052925109863,4.852733783369028,6.003451638818501,99.685,62,0,20000
NVIDIA H200,1,1048576,8192,128,2,compile_max_nocg,33.32700729370117,4.456454549717917,5.513203601135948,99.685,62,0,20000
NVIDIA H200,1,1048576,8192,128,2,compile_max,33.44403266906738,4.472103067506725,5.532562816777708,99.685,62,0,20000
NVIDIA H200,1,1048576,8192,128,2,compile_fp32_max_nocg,89.8231201171875,12.0110590425488,14.859214478251113,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,compile_unfused_nocg,13.582128047943115,1.8161887684870912,2.246857529243621,99.84,32,0,20000
````

## results/compile_main_s2.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash                  median     7.478 ms  (min 7.466, max 7.495) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.045 ms  (min 6.035, max 6.121) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.918 ms  (min 43.901, max 43.967) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.291 ms  (min 36.265, max 36.344) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.327 ms  (min 33.301, max 33.363) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.444 ms  (min 33.425, max 33.470) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    89.823 ms  (min 89.665, max 90.174) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.582 ms  (min 13.198, max 14.166) | exact match 99.840%, strict violations 32/20000, violations at 2e-2 tol 0/20000
wrote results/compile_main_s2.csv (8 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.27x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.85x (autotuned 6.00x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.46x (autotuned 5.51x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.47x (autotuned 5.53x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 12.01x (autotuned 14.86x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.82x (autotuned 2.25x) faster than compile_unfused_nocg
````

## results/compile_main_s3.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,3,flash,7.4804158210754395,1.0,1.2359224813921117,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,flash_autotune,6.052495956420898,0.8091122340242775,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,std_fp16,43.92385673522949,5.871846938171236,7.2571476381792674,99.7,59,0,20000
NVIDIA H200,1,1048576,8192,128,3,compile_default,36.28691101074219,4.850921643755001,5.995363114988383,99.7,59,0,20000
NVIDIA H200,1,1048576,8192,128,3,compile_max_nocg,33.332223892211914,4.455931954785346,5.5071864784727085,99.7,59,0,20000
NVIDIA H200,1,1048576,8192,128,3,compile_max,33.44964790344238,4.471629479366752,5.526587402005073,99.7,59,0,20000
NVIDIA H200,1,1048576,8192,128,3,compile_fp32_max_nocg,89.73846054077148,11.996453497670672,14.826686574746214,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,compile_unfused_nocg,13.541215896606445,1.8102223486634546,2.237294497031593,99.86,27,0,20000
````

## results/compile_main_s3.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash                  median     7.480 ms  (min 7.466, max 7.522) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.052 ms  (min 6.037, max 6.178) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.924 ms  (min 43.908, max 43.974) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.287 ms  (min 36.254, max 36.411) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.332 ms  (min 33.305, max 33.470) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.450 ms  (min 33.430, max 33.534) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    89.738 ms  (min 89.676, max 90.210) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.541 ms  (min 13.200, max 14.090) | exact match 99.860%, strict violations 27/20000, violations at 2e-2 tol 0/20000
wrote results/compile_main_s3.csv (8 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.26x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.85x (autotuned 6.00x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.46x (autotuned 5.51x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.47x (autotuned 5.53x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 12.00x (autotuned 14.83x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.81x (autotuned 2.24x) faster than compile_unfused_nocg
````

## results/compile_main_s4.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,4,flash,7.477967977523804,1.0,1.2275127179098424,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,flash_autotune,6.091967821121216,0.8146555106188704,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,std_fp16,43.92190361022949,5.873507848956241,7.209805583337068,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,4,compile_default,36.27537536621094,4.850966930487296,5.954623601333226,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,4,compile_max_nocg,33.32383918762207,4.4562693084247025,5.470127250522619,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,4,compile_max,33.44860649108887,4.472953961774624,5.490607874703565,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,4,compile_fp32_max_nocg,89.75140762329102,12.002111789332721,14.732744863181571,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,compile_unfused_nocg,13.580384254455566,1.8160527425730526,2.229227837903471,99.85,30,0,20000
````

## results/compile_main_s4.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash                  median     7.478 ms  (min 7.469, max 8.852) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.092 ms  (min 6.085, max 6.153) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.922 ms  (min 43.898, max 43.982) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.275 ms  (min 36.253, max 36.325) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.324 ms  (min 33.303, max 33.439) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.449 ms  (min 33.429, max 33.517) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    89.751 ms  (min 89.680, max 90.112) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.580 ms  (min 13.200, max 14.250) | exact match 99.850%, strict violations 30/20000, violations at 2e-2 tol 0/20000
wrote results/compile_main_s4.csv (8 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.21x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.85x (autotuned 5.95x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.46x (autotuned 5.47x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.47x (autotuned 5.49x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 12.00x (autotuned 14.73x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.82x (autotuned 2.23x) faster than compile_unfused_nocg
````

## results/compile_paper_shapes.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,1024,128,0,flash,0.9098879992961884,1.0,1.092564878563047,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,flash_autotune,0.8327999711036682,0.9152774536512748,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,std_fp16,4.634671926498413,5.09367299061357,5.565168212429588,99.835,33,0,20000
NVIDIA H200,1,1048576,1024,128,0,compile_default,5.3189918994903564,5.845765526751286,6.386878102843066,99.835,33,0,20000
NVIDIA H200,1,1048576,1024,128,0,compile_max_nocg,2.1096800565719604,2.318615102302513,2.5332374276815917,99.83,34,0,20000
NVIDIA H200,1,1048576,1024,128,0,compile_max,2.2608479261398315,2.4847540882928785,2.714755048734743,99.83,34,0,20000
NVIDIA H200,1,1048576,1024,128,0,compile_fp32_max_nocg,11.468608379364014,12.604417673642414,13.77114406496105,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,compile_unfused_nocg,1.5305439829826355,1.6821234967012793,1.8378290539014812,99.925,15,0,20000
NVIDIA H200,1,1048576,4096,128,0,flash,3.797775983810425,1.0,1.2553933887009032,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,flash_autotune,3.0251680612564087,0.7965630606313869,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,std_fp16,17.583312034606934,4.629897105454087,5.81234221655251,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,compile_default,19.476335525512695,5.128352911951245,6.438100340588618,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,compile_max_nocg,16.607232093811035,4.372883541474316,5.489689087525849,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,compile_max,16.72054386138916,4.4027198899217135,5.5271454421096875,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,compile_fp32_max_nocg,45.02836799621582,11.856509754173937,14.884583958457732,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,compile_unfused_nocg,6.607391834259033,1.7398055763230234,2.1841404181408883,99.82,35,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash,7.480096101760864,1.0,1.2376691667687743,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash_autotune,6.04369592666626,0.8079703581941325,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp16,43.92153549194336,5.87178759395938,7.267330458858931,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_default,36.289215087890625,4.851437012867776,6.004474005347252,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_max_nocg,33.32702445983887,4.455427310886215,5.5143450074633815,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_max,33.45319938659668,4.472295399884177,5.535222121118472,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_fp32_max_nocg,89.73715209960938,11.996791335138683,14.848058735659944,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,compile_unfused_nocg,13.447936058044434,1.797829315973454,2.22511791149334,99.86,28,0,20000
NVIDIA H200,1,524288,8192,128,0,flash,3.8362239599227905,1.0,1.2690559139209103,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,flash_autotune,3.022895932197571,0.787987344789539,1.0,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,std_fp16,21.67185688018799,5.649267901612336,7.169236839864706,99.74,52,0,20000
NVIDIA H200,1,524288,8192,128,0,compile_default,17.875024795532227,4.659536299828539,5.913212097426564,99.74,52,0,20000
NVIDIA H200,1,524288,8192,128,0,compile_max_nocg,16.410719871520996,4.2778315455418,5.4288074216272495,99.74,52,0,20000
NVIDIA H200,1,524288,8192,128,0,compile_max,16.4824161529541,4.296520830156599,5.452525168794611,99.74,52,0,20000
NVIDIA H200,1,524288,8192,128,0,compile_fp32_max_nocg,44.90932846069336,11.706649280611142,14.85639250175754,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,compile_unfused_nocg,6.639119863510132,1.7306392778078978,2.196278010365926,99.875,25,0,20000
NVIDIA H200,32,65536,1024,128,0,flash,1.7367520332336426,1.0,1.0719527252588308,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,flash_autotune,1.6201759576797485,0.9328769603701905,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,std_fp16,10.334671974182129,5.950574276824135,6.378734312896728,99.76875,148,0,64000
NVIDIA H200,32,65536,1024,128,0,compile_default,11.834864139556885,6.814366077074147,7.304678287230959,99.76875,148,0,64000
NVIDIA H200,32,65536,1024,128,0,compile_max_nocg,9.048095703125,5.209779824629561,5.584637681010132,99.76875,148,0,64000
NVIDIA H200,32,65536,1024,128,0,compile_max,9.325199604034424,5.369332769210536,5.755670894776779,99.76875,148,0,64000
NVIDIA H200,32,65536,1024,128,0,compile_fp32_max_nocg,22.893919944763184,13.182031462567057,14.130514550746408,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,compile_unfused_nocg,3.413167953491211,1.965259224217671,2.106664981240188,99.8890625,71,0,64000
NVIDIA H200,32,65536,4096,128,0,flash,7.508127927780151,1.0,1.250084592387749,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,flash_autotune,6.006095886230469,0.7999458645353993,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,std_fp16,38.07587242126465,5.071287115445053,6.339537886592373,99.7296875,173,0,64000
NVIDIA H200,32,65536,4096,128,0,compile_default,41.83001518249512,5.571297610383492,6.964593302347088,99.7296875,173,0,64000
NVIDIA H200,32,65536,4096,128,0,compile_max_nocg,36.06118392944336,4.80295278347837,6.004097272592162,99.7296875,173,0,64000
NVIDIA H200,32,65536,4096,128,0,compile_max,36.325679779052734,4.838180719410406,6.048135172522423,99.7296875,173,0,64000
NVIDIA H200,32,65536,4096,128,0,compile_fp32_max_nocg,90.17070388793945,12.009745272760592,15.01319752397962,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,compile_unfused_nocg,13.402320384979248,1.785041559479897,2.231452950277619,99.884375,74,0,64000
````

## results/compile_paper_shapes.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=1024 d=128 | free GPU memory 148.1 GB
flash                  median     0.910 ms  (min 0.905, max 0.919) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     0.833 ms  (min 0.827, max 0.840) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median     4.635 ms  (min 4.627, max 4.653) | exact match 99.835%, strict violations 33/20000, violations at 2e-2 tol 0/20000
compile_default        median     5.319 ms  (min 5.308, max 5.362) | exact match 99.835%, strict violations 33/20000, violations at 2e-2 tol 0/20000
AUTOTUNE baddbmm(1x1048576x1024, 1x1048576x128, 1x128x1024)
  triton_bmm_17 1.2713 ms 100.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_12 1.2882 ms 98.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_13 1.3304 ms 95.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_11 1.3431 ms 94.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_16 1.3666 ms 93.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_9 1.3790 ms 92.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_14 1.4202 ms 89.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_6 1.4446 ms 88.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_10 1.4849 ms 85.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_15 1.5773 ms 80.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
SingleProcess AUTOTUNE benchmarking takes 1.4781 seconds and 1.5992 seconds precompiling for 20 choices
compile_max_nocg       median     2.110 ms  (min 2.086, max 2.122) | exact match 99.830%, strict violations 34/20000, violations at 2e-2 tol 0/20000
compile_max            median     2.261 ms  (min 2.240, max 2.282) | exact match 99.830%, strict violations 34/20000, violations at 2e-2 tol 0/20000
/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_fx.py:236: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.
  warnings.warn(
E1213 13:34:10.191000 2261 torch/_inductor/select_algorithm.py:2100] [1/0] Runtime error during autotuning: 
E1213 13:34:10.191000 2261 torch/_inductor/select_algorithm.py:2100] [1/0] No valid triton configs. OutOfResources: out of resource: shared memory, Required: 262144, Hardware limit: 232448. Reducing block sizes or `num_stages` may help.. 
E1213 13:34:10.191000 2261 torch/_inductor/select_algorithm.py:2100] [1/0] Ignoring this choice.
AUTOTUNE baddbmm(1x1048576x1024, 1x1048576x128, 1x128x1024)
  baddbmm 10.2736 ms 100.0% 
  triton_bmm_49 13.5512 ms 75.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_51 13.6220 ms 75.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_47 13.6982 ms 75.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_53 13.8810 ms 74.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
  triton_bmm_44 19.9349 ms 51.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_43 19.9772 ms 51.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=16, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_54 20.1641 ms 50.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_52 20.2806 ms 50.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_48 20.3183 ms 50.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
SingleProcess AUTOTUNE benchmarking takes 8.9730 seconds and 6.1394 seconds precompiling for 20 choices
compile_fp32_max_nocg  median    11.469 ms  (min 11.457, max 11.479) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
AUTOTUNE bmm(1x1048576x128, 1x128x1024)
  bmm 0.6628 ms 100.0% 
  triton_bmm_73 1.0176 ms 65.1% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_66 1.0569 ms 62.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_74 1.0756 ms 61.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_70 1.1092 ms 59.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_69 1.1194 ms 59.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_68 1.1830 ms 56.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_71 1.2376 ms 53.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_67 1.2642 ms 52.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_72 1.2888 ms 51.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
SingleProcess AUTOTUNE benchmarking takes 1.3895 seconds and 1.2157 seconds precompiling for 20 choices
compile_unfused_nocg   median     1.531 ms  (min 1.483, max 1.557) | exact match 99.925%, strict violations 15/20000, violations at 2e-2 tol 0/20000
wrote results/compile_paper_shapes.csv (8 rows so far)

== B=1 N=1048576 K=4096 d=128 | free GPU memory 140.5 GB
flash                  median     3.798 ms  (min 3.791, max 3.806) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     3.025 ms  (min 2.913, max 3.032) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    17.583 ms  (min 17.563, max 17.670) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
compile_default        median    19.476 ms  (min 19.460, max 19.513) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    16.607 ms  (min 16.588, max 16.664) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
compile_max            median    16.721 ms  (min 16.708, max 16.753) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    45.028 ms  (min 44.994, max 45.109) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median     6.607 ms  (min 6.305, max 6.657) | exact match 99.820%, strict violations 35/20000, violations at 2e-2 tol 0/20000
wrote results/compile_paper_shapes.csv (16 rows so far)

== B=1 N=1048576 K=8192 d=128 | free GPU memory 127.2 GB
flash                  median     7.480 ms  (min 7.467, max 8.013) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     6.044 ms  (min 5.991, max 6.102) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    43.922 ms  (min 43.901, max 43.981) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_default        median    36.289 ms  (min 36.271, max 36.570) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    33.327 ms  (min 33.303, max 33.385) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_max            median    33.453 ms  (min 33.425, max 33.498) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    89.737 ms  (min 89.679, max 89.902) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median    13.448 ms  (min 13.141, max 14.104) | exact match 99.860%, strict violations 28/20000, violations at 2e-2 tol 0/20000
wrote results/compile_paper_shapes.csv (24 rows so far)

== B=1 N=524288 K=8192 d=128 | free GPU memory 110.1 GB
flash                  median     3.836 ms  (min 3.809, max 3.851) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     3.023 ms  (min 2.966, max 3.046) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median    21.672 ms  (min 21.655, max 21.802) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
compile_default        median    17.875 ms  (min 17.851, max 17.980) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
compile_max_nocg       median    16.411 ms  (min 16.398, max 16.842) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
compile_max            median    16.482 ms  (min 16.468, max 16.541) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
compile_fp32_max_nocg  median    44.909 ms  (min 44.878, max 45.005) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
compile_unfused_nocg   median     6.639 ms  (min 6.274, max 6.779) | exact match 99.875%, strict violations 25/20000, violations at 2e-2 tol 0/20000
wrote results/compile_paper_shapes.csv (32 rows so far)

== B=32 N=65536 K=1024 d=128 | free GPU memory 124.9 GB
flash                  median     1.737 ms  (min 1.724, max 1.774) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune         median     1.620 ms  (min 1.571, max 1.649) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_fp16               median    10.335 ms  (min 10.320, max 10.397) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
compile_default        median    11.835 ms  (min 11.828, max 11.889) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
compile_max_nocg       median     9.048 ms  (min 9.039, max 9.068) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
compile_max            median     9.325 ms  (min 9.314, max 9.347) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
compile_fp32_max_nocg  median    22.894 ms  (min 22.880, max 22.940) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
compile_unfused_nocg   median     3.413 ms  (min 3.302, max 3.452) | exact match 99.889%, strict violations 71/64000, violations at 2e-2 tol 0/64000
wrote results/compile_paper_shapes.csv (40 rows so far)

== B=32 N=65536 K=4096 d=128 | free GPU memory 134.3 GB
flash                  median     7.508 ms  (min 7.500, max 7.523) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune         median     6.006 ms  (min 5.991, max 6.019) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_fp16               median    38.076 ms  (min 38.052, max 38.123) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
compile_default        median    41.830 ms  (min 41.804, max 41.906) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
compile_max_nocg       median    36.061 ms  (min 36.028, max 36.156) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
compile_max            median    36.326 ms  (min 36.296, max 36.384) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
compile_fp32_max_nocg  median    90.171 ms  (min 90.096, max 90.909) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
compile_unfused_nocg   median    13.402 ms  (min 13.209, max 15.521) | exact match 99.884%, strict violations 74/64000, violations at 2e-2 tol 0/64000
wrote results/compile_paper_shapes.csv (48 rows so far)
B=1 N=1048576 K=1024: FlashAssign is 5.09x (autotuned 5.57x) faster than std_fp16
B=1 N=1048576 K=1024: FlashAssign is 5.85x (autotuned 6.39x) faster than compile_default
B=1 N=1048576 K=1024: FlashAssign is 2.32x (autotuned 2.53x) faster than compile_max_nocg
B=1 N=1048576 K=1024: FlashAssign is 2.48x (autotuned 2.71x) faster than compile_max
B=1 N=1048576 K=1024: FlashAssign is 12.60x (autotuned 13.77x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=1024: FlashAssign is 1.68x (autotuned 1.84x) faster than compile_unfused_nocg
B=1 N=1048576 K=4096: FlashAssign is 4.63x (autotuned 5.81x) faster than std_fp16
B=1 N=1048576 K=4096: FlashAssign is 5.13x (autotuned 6.44x) faster than compile_default
B=1 N=1048576 K=4096: FlashAssign is 4.37x (autotuned 5.49x) faster than compile_max_nocg
B=1 N=1048576 K=4096: FlashAssign is 4.40x (autotuned 5.53x) faster than compile_max
B=1 N=1048576 K=4096: FlashAssign is 11.86x (autotuned 14.88x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=4096: FlashAssign is 1.74x (autotuned 2.18x) faster than compile_unfused_nocg
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.27x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 4.85x (autotuned 6.00x) faster than compile_default
B=1 N=1048576 K=8192: FlashAssign is 4.46x (autotuned 5.51x) faster than compile_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 4.47x (autotuned 5.54x) faster than compile_max
B=1 N=1048576 K=8192: FlashAssign is 12.00x (autotuned 14.85x) faster than compile_fp32_max_nocg
B=1 N=1048576 K=8192: FlashAssign is 1.80x (autotuned 2.23x) faster than compile_unfused_nocg
B=1 N=524288 K=8192: FlashAssign is 5.65x (autotuned 7.17x) faster than std_fp16
B=1 N=524288 K=8192: FlashAssign is 4.66x (autotuned 5.91x) faster than compile_default
B=1 N=524288 K=8192: FlashAssign is 4.28x (autotuned 5.43x) faster than compile_max_nocg
B=1 N=524288 K=8192: FlashAssign is 4.30x (autotuned 5.45x) faster than compile_max
B=1 N=524288 K=8192: FlashAssign is 11.71x (autotuned 14.86x) faster than compile_fp32_max_nocg
B=1 N=524288 K=8192: FlashAssign is 1.73x (autotuned 2.20x) faster than compile_unfused_nocg
B=32 N=65536 K=1024: FlashAssign is 5.95x (autotuned 6.38x) faster than std_fp16
B=32 N=65536 K=1024: FlashAssign is 6.81x (autotuned 7.30x) faster than compile_default
B=32 N=65536 K=1024: FlashAssign is 5.21x (autotuned 5.58x) faster than compile_max_nocg
B=32 N=65536 K=1024: FlashAssign is 5.37x (autotuned 5.76x) faster than compile_max
B=32 N=65536 K=1024: FlashAssign is 13.18x (autotuned 14.13x) faster than compile_fp32_max_nocg
B=32 N=65536 K=1024: FlashAssign is 1.97x (autotuned 2.11x) faster than compile_unfused_nocg
B=32 N=65536 K=4096: FlashAssign is 5.07x (autotuned 6.34x) faster than std_fp16
B=32 N=65536 K=4096: FlashAssign is 5.57x (autotuned 6.96x) faster than compile_default
B=32 N=65536 K=4096: FlashAssign is 4.80x (autotuned 6.00x) faster than compile_max_nocg
B=32 N=65536 K=4096: FlashAssign is 4.84x (autotuned 6.05x) faster than compile_max
B=32 N=65536 K=4096: FlashAssign is 12.01x (autotuned 15.01x) faster than compile_fp32_max_nocg
B=32 N=65536 K=4096: FlashAssign is 1.79x (autotuned 2.23x) faster than compile_unfused_nocg
````

## results/compile_smoke.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,65536,1024,128,0,flash,0.1297599971294403,1.0,1.0079542075441756,100.0,0,0,20000
NVIDIA H200,1,65536,1024,128,0,flash_autotune,0.1287360042333603,0.9921085625868307,1.0,100.0,0,0,20000
NVIDIA H200,1,65536,1024,128,0,std_fp16,0.3234879970550537,2.4929716724050377,2.512801286489098,99.815,37,0,20000
NVIDIA H200,1,65536,1024,128,0,compile_default,0.3928000032901764,3.027127096021312,3.051205493205663,99.815,37,0,20000
NVIDIA H200,1,65536,1024,128,0,compile_max_nocg,0.18915200233459473,1.4577065853809223,1.469301486099554,99.82,36,0,20000
NVIDIA H200,1,65536,1024,128,0,compile_max,0.21555200219154358,1.6611591165228112,1.6743723208995331,99.82,36,0,20000
NVIDIA H200,1,65536,1024,128,0,compile_fp32_max_nocg,0.7975360155105591,6.1462394663510045,6.195127930682563,99.995,0,0,20000
NVIDIA H200,1,65536,1024,128,0,compile_unfused_nocg,0.16227200627326965,1.2505549465402457,1.2605021201304223,99.9,20,0,20000
````

## results/compile_smoke.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=65536 K=1024 d=128 | free GPU memory 149.4 GB
flash                  median     0.130 ms  (min 0.122, max 0.140) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     0.129 ms  (min 0.122, max 0.133) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median     0.323 ms  (min 0.323, max 0.329) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
compile_default        median     0.393 ms  (min 0.383, max 0.401) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
AUTOTUNE baddbmm(1x65536x1024, 1x65536x128, 1x128x1024)
  triton_bmm_12 0.0867 ms 100.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_17 0.0869 ms 99.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_16 0.0883 ms 98.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_13 0.0888 ms 97.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_11 0.0903 ms 96.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_9 0.0915 ms 94.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_14 0.0954 ms 90.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_6 0.0969 ms 89.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_10 0.0994 ms 87.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_8 0.1057 ms 82.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=5, num_warps=4
SingleProcess AUTOTUNE benchmarking takes 1.2505 seconds and 1.7065 seconds precompiling for 20 choices
compile_max_nocg       median     0.189 ms  (min 0.189, max 0.205) | exact match 99.820%, strict violations 36/20000, violations at 2e-2 tol 0/20000
compile_max            median     0.216 ms  (min 0.211, max 0.255) | exact match 99.820%, strict violations 36/20000, violations at 2e-2 tol 0/20000
/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_fx.py:236: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.
  warnings.warn(
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] Runtime error during autotuning: 
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] No valid triton configs. OutOfResources: out of resource: shared memory, Required: 262144, Hardware limit: 232448. Reducing block sizes or `num_stages` may help.. 
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] Ignoring this choice.
AUTOTUNE baddbmm(1x65536x1024, 1x65536x128, 1x128x1024)
  baddbmm 0.6704 ms 100.0% 
  triton_bmm_49 0.8651 ms 77.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_51 0.8682 ms 77.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_47 0.8749 ms 76.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_53 0.8951 ms 74.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
  triton_bmm_44 1.2589 ms 53.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_43 1.2624 ms 53.1% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=16, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_52 1.2908 ms 51.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_48 1.2932 ms 51.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_54 1.3091 ms 51.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
SingleProcess AUTOTUNE benchmarking takes 1.7003 seconds and 6.0858 seconds precompiling for 20 choices
compile_fp32_max_nocg  median     0.798 ms  (min 0.797, max 0.810) | exact match 99.995%, strict violations 0/20000, violations at 2e-2 tol 0/20000
AUTOTUNE bmm(1x65536x128, 1x128x1024)
  triton_bmm_73 0.0675 ms 100.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  bmm 0.0700 ms 96.4% 
  triton_bmm_66 0.0714 ms 94.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_74 0.0737 ms 91.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_70 0.0745 ms 90.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_69 0.0789 ms 85.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_68 0.0799 ms 84.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_71 0.0826 ms 81.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_67 0.0841 ms 80.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_72 0.0865 ms 78.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
SingleProcess AUTOTUNE benchmarking takes 1.1915 seconds and 1.2230 seconds precompiling for 20 choices
compile_unfused_nocg   median     0.162 ms  (min 0.159, max 0.168) | exact match 99.900%, strict violations 20/20000, violations at 2e-2 tol 0/20000
wrote results/compile_smoke.csv (8 rows so far)
B=1 N=65536 K=1024: FlashAssign is 2.49x (autotuned 2.51x) faster than std_fp16
B=1 N=65536 K=1024: FlashAssign is 3.03x (autotuned 3.05x) faster than compile_default
B=1 N=65536 K=1024: FlashAssign is 1.46x (autotuned 1.47x) faster than compile_max_nocg
B=1 N=65536 K=1024: FlashAssign is 1.66x (autotuned 1.67x) faster than compile_max
B=1 N=65536 K=1024: FlashAssign is 6.15x (autotuned 6.20x) faster than compile_fp32_max_nocg
B=1 N=65536 K=1024: FlashAssign is 1.25x (autotuned 1.26x) faster than compile_unfused_nocg
````

## results/nvidia_smi_end.txt

````text
Sun Dec 13 13:37:57 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:3A:00.0 Off |                    0 |
| N/A   47C    P0            131W /  700W |       4MiB / 143771MiB |      1%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
````

## results/nvidia_smi_start.txt

````text
Sun Dec 13 13:29:13 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:3A:00.0 Off |                    0 |
| N/A   29C    P0             77W /  700W |       4MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
````

## results/pip_freeze.txt

````text
numpy==2.5.4
torch==2.7.1+cu128
torchelastic==0.2.2
torchvision==0.29.2+cu132
triton==3.3.1
````

## results/run_all.log

````text
+ cd /root
+ echo '=== STEP 2: setup ==='
=== STEP 2: setup ===
+ pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
Looking in indexes: https://download.pytorch.org/whl/cu128
Collecting torch==2.7.1
  Downloading torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl.metadata (29 kB)
Requirement already satisfied: filelock in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (4.2.4)
Requirement already satisfied: typing-extensions>=4.10.0 in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (4.16.0)
Requirement already satisfied: setuptools in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (81.0.0)
Requirement already satisfied: sympy>=1.13.3 in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (1.14.0)
Requirement already satisfied: networkx in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (3.7)
Requirement already satisfied: jinja2 in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (3.1.6)
Requirement already satisfied: fsspec in /usr/local/lib/python3.12/dist-packages (from torch==2.7.1) (2026.9.0)
Collecting nvidia-cuda-nvrtc-cu12==12.8.61 (from torch==2.7.1)
  Downloading nvidia_cuda_nvrtc_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (88.0 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 88.0/88.0 MB 139.6 MB/s  0:00:00
Collecting nvidia-cuda-runtime-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_runtime_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (954 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 954.8/954.8 kB 182.7 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_cupti_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (10.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 10.2/10.2 MB 151.9 MB/s  0:00:00
Collecting nvidia-cudnn-cu12==9.7.1.26 (from torch==2.7.1)
  Downloading nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl (726.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 726.9/726.9 MB 149.3 MB/s  0:00:04
Collecting nvidia-cublas-cu12==12.8.3.14 (from torch==2.7.1)
  Downloading nvidia_cublas_cu12-12.8.3.14-py3-none-manylinux_2_27_x86_64.whl (609.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 609.6/609.6 MB 149.8 MB/s  0:00:04
Collecting nvidia-cufft-cu12==11.3.3.41 (from torch==2.7.1)
  Downloading nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (193.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 193.1/193.1 MB 149.1 MB/s  0:00:01
Collecting nvidia-curand-cu12==10.3.9.55 (from torch==2.7.1)
  Downloading nvidia_curand_cu12-10.3.9.55-py3-none-manylinux_2_27_x86_64.whl (63.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.6/63.6 MB 150.3 MB/s  0:00:00
Collecting nvidia-cusolver-cu12==11.7.2.55 (from torch==2.7.1)
  Downloading nvidia_cusolver_cu12-11.7.2.55-py3-none-manylinux_2_27_x86_64.whl (260.4 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 260.4/260.4 MB 149.7 MB/s  0:00:01
Collecting nvidia-cusparse-cu12==12.5.7.53 (from torch==2.7.1)
  Downloading nvidia_cusparse_cu12-12.5.7.53-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (292.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 292.1/292.1 MB 149.7 MB/s  0:00:01
Collecting nvidia-cusparselt-cu12==0.6.3 (from torch==2.7.1)
  Downloading nvidia_cusparselt_cu12-0.6.3-py3-none-manylinux2014_x86_64.whl (156.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 156.8/156.8 MB 150.2 MB/s  0:00:01
Collecting nvidia-nccl-cu12==2.26.2 (from torch==2.7.1)
  Downloading nvidia_nccl_cu12-2.26.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (201.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 201.3/201.3 MB 149.9 MB/s  0:00:01
Collecting nvidia-nvtx-cu12==12.8.55 (from torch==2.7.1)
  Downloading nvidia_nvtx_cu12-12.8.55-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (89 kB)
Collecting nvidia-nvjitlink-cu12==12.8.61 (from torch==2.7.1)
  Downloading nvidia_nvjitlink_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.2/39.2 MB 149.8 MB/s  0:00:00
Collecting nvidia-cufile-cu12==1.13.0.11 (from torch==2.7.1)
  Downloading nvidia_cufile_cu12-1.13.0.11-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.2/1.2 MB 212.4 MB/s  0:00:00
Collecting triton==3.3.1 (from torch==2.7.1)
  Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (1.5 kB)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from sympy>=1.13.3->torch==2.7.1) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch==2.7.1) (3.0.4)
Downloading torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl (1039.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.0/1.0 GB 245.0 MB/s  0:00:04
Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (155.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 155.7/155.7 MB 259.9 MB/s  0:00:00
Installing collected packages: nvidia-cusparselt-cu12, triton, nvidia-nvtx-cu12, nvidia-nvjitlink-cu12, nvidia-nccl-cu12, nvidia-curand-cu12, nvidia-cufile-cu12, nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12, nvidia-cuda-cupti-cu12, nvidia-cublas-cu12, nvidia-cusparse-cu12, nvidia-cufft-cu12, nvidia-cudnn-cu12, nvidia-cusolver-cu12, torch
  Attempting uninstall: triton
    Found existing installation: triton 3.9.0
    Uninstalling triton-3.9.0:
      Successfully uninstalled triton-3.9.0
  Attempting uninstall: torch
    Found existing installation: torch 2.15.0+cu132
    Uninstalling torch-2.15.0+cu132:
      Successfully uninstalled torch-2.15.0+cu132

ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
torchvision 0.29.2+cu132 requires torch>=2.14.0, but you have torch 2.7.1+cu128 which is incompatible.
Successfully installed nvidia-cublas-cu12-12.8.3.14 nvidia-cuda-cupti-cu12-12.8.57 nvidia-cuda-nvrtc-cu12-12.8.61 nvidia-cuda-runtime-cu12-12.8.57 nvidia-cudnn-cu12-9.7.1.26 nvidia-cufft-cu12-11.3.3.41 nvidia-cufile-cu12-1.13.0.11 nvidia-curand-cu12-10.3.9.55 nvidia-cusolver-cu12-11.7.2.55 nvidia-cusparse-cu12-12.5.7.53 nvidia-cusparselt-cu12-0.6.3 nvidia-nccl-cu12-2.26.2 nvidia-nvjitlink-cu12-12.8.61 nvidia-nvtx-cu12-12.8.55 torch-2.7.1+cu128 triton-3.3.1
+ git clone https://github.com/svg-project/flash-kmeans.git
Cloning into 'flash-kmeans'...
+ cd flash-kmeans
+ git checkout b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0
Note: switching to 'b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0'.

You are in 'detached HEAD' state. You can look around, make experimental
changes and commit them, and you can discard any commits you make in this
state without impacting any branches by switching back to a branch.

If you want to create a new branch to retain commits you create, you may
do so (now or later) by using -c with the switch command. Example:

  git switch -c <new-branch-name>

Or undo this operation with:

  git switch -

Turn off this advice by setting config variable advice.detachedHead to false

HEAD is now at b2c1c83 Merge pull request #24 from svg-project/revert-23-feat/cute-backend
+ pip install -e .
Obtaining file:///root/flash-kmeans
  Installing build dependencies: started
  Installing build dependencies: finished with status 'done'
  Checking if build backend supports build_editable: started
  Checking if build backend supports build_editable: finished with status 'done'
  Getting requirements to build editable: started
  Getting requirements to build editable: finished with status 'done'
  Preparing editable metadata (pyproject.toml): started
  Preparing editable metadata (pyproject.toml): finished with status 'done'
Requirement already satisfied: torch>=2.0 in /usr/local/lib/python3.12/dist-packages (from flash-kmeans==0.3.1) (2.7.1+cu128)
Requirement already satisfied: triton>=2.0 in /usr/local/lib/python3.12/dist-packages (from flash-kmeans==0.3.1) (3.3.1)
Requirement already satisfied: numpy in /usr/local/lib/python3.12/dist-packages (from flash-kmeans==0.3.1) (2.5.4)
Collecting tqdm (from flash-kmeans==0.3.1)
  Downloading tqdm-4.70.1-py3-none-any.whl.metadata (57 kB)
Requirement already satisfied: filelock in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (4.2.4)
Requirement already satisfied: typing-extensions>=4.10.0 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (4.16.0)
Requirement already satisfied: setuptools in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (81.0.0)
Requirement already satisfied: sympy>=1.13.3 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (1.14.0)
Requirement already satisfied: networkx in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (3.7)
Requirement already satisfied: jinja2 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (3.1.6)
Requirement already satisfied: fsspec in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (2026.9.0)
Requirement already satisfied: nvidia-cuda-nvrtc-cu12==12.8.61 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.61)
Requirement already satisfied: nvidia-cuda-runtime-cu12==12.8.57 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.57)
Requirement already satisfied: nvidia-cuda-cupti-cu12==12.8.57 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.57)
Requirement already satisfied: nvidia-cudnn-cu12==9.7.1.26 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (9.7.1.26)
Requirement already satisfied: nvidia-cublas-cu12==12.8.3.14 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.3.14)
Requirement already satisfied: nvidia-cufft-cu12==11.3.3.41 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (11.3.3.41)
Requirement already satisfied: nvidia-curand-cu12==10.3.9.55 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (10.3.9.55)
Requirement already satisfied: nvidia-cusolver-cu12==11.7.2.55 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (11.7.2.55)
Requirement already satisfied: nvidia-cusparse-cu12==12.5.7.53 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.5.7.53)
Requirement already satisfied: nvidia-cusparselt-cu12==0.6.3 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (0.6.3)
Requirement already satisfied: nvidia-nccl-cu12==2.26.2 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (2.26.2)
Requirement already satisfied: nvidia-nvtx-cu12==12.8.55 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.55)
Requirement already satisfied: nvidia-nvjitlink-cu12==12.8.61 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (12.8.61)
Requirement already satisfied: nvidia-cufile-cu12==1.13.0.11 in /usr/local/lib/python3.12/dist-packages (from torch>=2.0->flash-kmeans==0.3.1) (1.13.0.11)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from sympy>=1.13.3->torch>=2.0->flash-kmeans==0.3.1) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch>=2.0->flash-kmeans==0.3.1) (3.0.4)
Downloading tqdm-4.70.1-py3-none-any.whl (80 kB)
Building wheels for collected packages: flash-kmeans
  Building editable for flash-kmeans (pyproject.toml): started
  Building editable for flash-kmeans (pyproject.toml): finished with status 'done'
  Created wheel for flash-kmeans: filename=flash_kmeans-0.3.1-0.editable-py3-none-any.whl size=14191 sha256=d0d2c559695b62ed7e79c784f8a718038224106b20bba7a0f6e9dd76e4be7733
  Stored in directory: /tmp/pip-ephem-wheel-cache-jnpsccay/wheels/cf/73/dc/659bc15eea876c675801472adabb093aaa089b67093e3e781a
Successfully built flash-kmeans
Installing collected packages: tqdm, flash-kmeans

Successfully installed flash-kmeans-0.3.1 tqdm-4.70.1

[notice] A new release of pip is available: 26.2.2 -> 26.3.1
[notice] To update, run: python3 -m pip install --upgrade pip
+ mkdir -p falsify results
+ nvidia-smi
+ tee results/nvidia_smi_start.txt
Sun Dec 13 13:29:13 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:3A:00.0 Off |                    0 |
| N/A   29C    P0             77W /  700W |       4MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
+ pip freeze
+ grep -i -E 'torch|triton|numpy'
+ tee results/pip_freeze.txt
numpy==2.5.4
torch==2.7.1+cu128
torchelastic==0.2.2
torchvision==0.29.2+cu132
triton==3.3.1
+ echo '=== STEP 3: script ==='
=== STEP 3: script ===
+ cp /root/bench_compile.py falsify/bench_compile.py
+ sha256sum falsify/bench_compile.py
5d6c7a17b6424dfbe6cb1a83d4a72adbad0f645a83f87c67e3d8939c221e7835  falsify/bench_compile.py
+ echo '=== STEP 4: smoke test ==='
=== STEP 4: smoke test ===
+ python falsify/bench_compile.py --shapes 1,65536,1024 --reps 5 --warmup 3 --out results/compile_smoke.csv
+ tee results/compile_smoke.log
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=65536 K=1024 d=128 | free GPU memory 149.4 GB
flash                  median     0.130 ms  (min 0.122, max 0.140) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune         median     0.129 ms  (min 0.122, max 0.133) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_fp16               median     0.323 ms  (min 0.323, max 0.329) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
compile_default        median     0.393 ms  (min 0.383, max 0.401) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
AUTOTUNE baddbmm(1x65536x1024, 1x65536x128, 1x128x1024)
  triton_bmm_12 0.0867 ms 100.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_17 0.0869 ms 99.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_16 0.0883 ms 98.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_13 0.0888 ms 97.7% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_11 0.0903 ms 96.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_9 0.0915 ms 94.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_14 0.0954 ms 90.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_6 0.0969 ms 89.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_10 0.0994 ms 87.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_8 0.1057 ms 82.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=5, num_warps=4
SingleProcess AUTOTUNE benchmarking takes 1.2505 seconds and 1.7065 seconds precompiling for 20 choices
compile_max_nocg       median     0.189 ms  (min 0.189, max 0.205) | exact match 99.820%, strict violations 36/20000, violations at 2e-2 tol 0/20000
compile_max            median     0.216 ms  (min 0.211, max 0.255) | exact match 99.820%, strict violations 36/20000, violations at 2e-2 tol 0/20000
/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_fx.py:236: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance.
  warnings.warn(
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] Runtime error during autotuning: 
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] No valid triton configs. OutOfResources: out of resource: shared memory, Required: 262144, Hardware limit: 232448. Reducing block sizes or `num_stages` may help.. 
E1213 13:29:55.828000 263 torch/_inductor/select_algorithm.py:2100] [1/0] Ignoring this choice.
AUTOTUNE baddbmm(1x65536x1024, 1x65536x128, 1x128x1024)
  baddbmm 0.6704 ms 100.0% 
  triton_bmm_49 0.8651 ms 77.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_51 0.8682 ms 77.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_47 0.8749 ms 76.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_53 0.8951 ms 74.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
  triton_bmm_44 1.2589 ms 53.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_43 1.2624 ms 53.1% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=16, BLOCK_M=64, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=4
  triton_bmm_52 1.2908 ms 51.9% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_48 1.2932 ms 51.8% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_54 1.3091 ms 51.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
SingleProcess AUTOTUNE benchmarking takes 1.7003 seconds and 6.0858 seconds precompiling for 20 choices
compile_fp32_max_nocg  median     0.798 ms  (min 0.797, max 0.810) | exact match 99.995%, strict violations 0/20000, violations at 2e-2 tol 0/20000
AUTOTUNE bmm(1x65536x128, 1x128x1024)
  triton_bmm_73 0.0675 ms 100.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  bmm 0.0700 ms 96.4% 
  triton_bmm_66 0.0714 ms 94.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_74 0.0737 ms 91.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_70 0.0745 ms 90.5% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_69 0.0789 ms 85.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=128, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=4
  triton_bmm_68 0.0799 ms 84.4% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=64, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=3, num_warps=4
  triton_bmm_71 0.0826 ms 81.6% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=64, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_67 0.0841 ms 80.2% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=64, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=4, num_warps=8
  triton_bmm_72 0.0865 ms 78.0% ACC_TYPE='tl.float32', ALLOW_TF32=False, BLOCK_K=32, BLOCK_M=128, BLOCK_N=128, EVEN_K=True, GROUP_M=8, num_stages=2, num_warps=8
SingleProcess AUTOTUNE benchmarking takes 1.1915 seconds and 1.2230 seconds precompiling for 20 choices
compile_unfused_nocg   median     0.162 ms  (min 0.159, max 0.168) | exact match 99.900%, strict violations 20/20000, violations at 2e-2 tol 0/20000
wrote results/compile_smoke.csv (8 rows so far)
B=1 N=65536 K=1024: FlashAssign is 2.49x (autotuned 2.51x) faster than std_fp16
B=1 N=65536 K=1024: FlashAssign is 3.03x (autotuned 3.05x) faster than compile_default
B=1 N=65536 K=1024: FlashAssign is 1.46x (autotuned 1.47x) faster than compile_max_nocg
B=1 N=65536 K=1024: FlashAssign is 1.66x (autotuned 1.67x) faster than compile_max
B=1 N=65536 K=1024: FlashAssign is 6.15x (autotuned 6.20x) faster than compile_fp32_max_nocg
B=1 N=65536 K=1024: FlashAssign is 1.25x (autotuned 1.26x) faster than compile_unfused_nocg
+ grep -q '^== B=' results/compile_smoke.log
+ echo '=== STEP 4: benchmarks (sequential) ==='
=== STEP 4: benchmarks (sequential) ===
+ for s in 0 1 2 3 4
+ python falsify/bench_compile.py --shapes 1,1048576,8192 --seed 0 --out results/compile_main_s0.csv
+ echo 'compile_main_s0 exit 0'
compile_main_s0 exit 0
+ for s in 0 1 2 3 4
+ python falsify/bench_compile.py --shapes 1,1048576,8192 --seed 1 --out results/compile_main_s1.csv
+ echo 'compile_main_s1 exit 0'
compile_main_s1 exit 0
+ for s in 0 1 2 3 4
+ python falsify/bench_compile.py --shapes 1,1048576,8192 --seed 2 --out results/compile_main_s2.csv
+ echo 'compile_main_s2 exit 0'
compile_main_s2 exit 0
+ for s in 0 1 2 3 4
+ python falsify/bench_compile.py --shapes 1,1048576,8192 --seed 3 --out results/compile_main_s3.csv
+ echo 'compile_main_s3 exit 0'
compile_main_s3 exit 0
+ for s in 0 1 2 3 4
+ python falsify/bench_compile.py --shapes 1,1048576,8192 --seed 4 --out results/compile_main_s4.csv
+ echo 'compile_main_s4 exit 0'
compile_main_s4 exit 0
+ python falsify/bench_compile.py --shapes '1,1048576,1024;1,1048576,4096;1,1048576,8192;1,524288,8192;32,65536,1024;32,65536,4096' --out results/compile_paper_shapes.csv
+ echo 'compile_paper_shapes exit 0'
compile_paper_shapes exit 0
+ nvidia-smi
+ tee results/nvidia_smi_end.txt
Sun Dec 13 13:37:57 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:3A:00.0 Off |                    0 |
| N/A   47C    P0            131W /  700W |       4MiB / 143771MiB |      1%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
+ touch /root/DONE
````

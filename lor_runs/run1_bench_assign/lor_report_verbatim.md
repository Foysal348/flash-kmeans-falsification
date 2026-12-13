# Flash-KMeans FlashAssign benchmark: results/ (1x H200 VM, 2026-12-12)

VM b5e5dc6a-1d4f-4773-a411-9cb95afe5e71, flash-kmeans commit b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0, bench_assign.py sha256 c06e98a9c8e1e66fe9d1ea9c285f907e64da21b7238636444bba560bfd2cf256. Every file below is verbatim.

## results/authors_selftest.log

````text
Correct: False
Cosine Correct: False
Avg time Triton: 2.168 ms for 32x74256 points vs 1000 centroids
ref_ids[10, 69344]=tensor(995, device='cuda:0'), tri_ids[10, 69344]=tensor(995, device='cuda:0', dtype=torch.int32), dist[10, 69344, ref_ids[10, 69344]]=tensor(162.7122, device='cuda:0'), dist[10, 69344, tri_ids[10, 69344]]=tensor(162.7122, device='cuda:0')
Assertion failed: Tensor-likes are not equal!

Mismatched elements: 2187 / 2376192 (0.1%)
Greatest absolute difference: 975 at index (27, 44348)
Greatest relative difference: inf at index (10, 33340)
Avg time Triton Cosine: 1.691 ms for 32x74256 points vs 1000 centroids
ref_ids_cos[10, 69344]=tensor(995, device='cuda:0'), tri_ids_cos[10, 69344]=tensor(995, device='cuda:0', dtype=torch.int32), dist_cos[10, 69344, ref_ids_cos[10, 69344]]=tensor(32.0518, device='cuda:0'), dist_cos[10, 69344, tri_ids_cos[10, 69344]]=tensor(32.0518, device='cuda:0')
Assertion failed: Tensor-likes are not equal!

Mismatched elements: 1 / 2376192 (0.0%)
Greatest absolute difference: 644 at index (8, 54426)
Greatest relative difference: 33.894737243652344 at index (8, 54426)
````

## results/bench_main.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,0,flash,7.526656150817871,1.0,1.244743654225493,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash_autotune,6.046751976013184,0.8033782671679672,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,authors_ref,121.76615905761719,16.177988819694612,20.13744892144584,99.75,50,0,20000
NVIDIA H200,1,1048576,8192,128,0,authors_fallback,67.20961380004883,8.92954486737721,11.114994308789605,99.11,178,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp16,43.932687759399414,5.836946298473532,7.2655018650799095,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp32acc,99.20780944824219,13.180861123496646,16.406793240699955,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_chunk,43.348623275756836,5.759346834390254,7.168910424590949,99.745,51,0,20000
````

## results/bench_main.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash            median     7.527 ms  (min 7.467, max 7.562) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.047 ms  (min 5.862, max 6.162) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.766 ms  (min 121.661, max 121.935) | exact match 99.750%, strict violations 50/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.210 ms  (min 67.183, max 67.874) | exact match 99.110%, strict violations 178/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.933 ms  (min 43.899, max 44.253) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.208 ms  (min 99.178, max 99.321) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.349 ms  (min 43.331, max 43.429) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
wrote results/bench_main.csv (7 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 16.18x (autotuned 20.14x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.93x (autotuned 11.11x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.84x (autotuned 7.27x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.18x (autotuned 16.41x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.76x (autotuned 7.17x) faster than std_chunk
````

## results/bench_main_rep.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,1,flash,7.479951858520508,1.0,1.226913514643602,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,flash_autotune,6.096560001373291,0.8150533742310951,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,authors_ref,121.68735885620117,16.268468187744492,19.960003482093224,99.72,55,0,20000
NVIDIA H200,1,1048576,8192,128,1,authors_fallback,67.20398712158203,8.984548081687066,11.02326346438711,99.27,146,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_fp16,43.92576026916504,5.872465638816733,7.205007456544423,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_fp32acc,99.25812911987305,13.269888763629789,16.281005861914668,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_chunk,43.35663986206055,5.796379533201467,7.111656385288454,99.715,56,0,20000
````

## results/bench_main_rep.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash            median     7.480 ms  (min 7.470, max 7.534) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.097 ms  (min 6.085, max 6.166) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.687 ms  (min 121.601, max 121.836) | exact match 99.720%, strict violations 55/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.204 ms  (min 67.160, max 67.386) | exact match 99.270%, strict violations 146/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.926 ms  (min 43.900, max 43.999) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.258 ms  (min 99.237, max 99.395) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.357 ms  (min 43.338, max 43.434) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
wrote results/bench_main_rep.csv (7 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 16.27x (autotuned 19.96x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.98x (autotuned 11.02x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.21x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.27x (autotuned 16.28x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.80x (autotuned 7.11x) faster than std_chunk
````

## results/bench_main_s2.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,2,flash,7.48419189453125,1.0,1.217315465812667,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,flash_autotune,6.148112058639526,0.8214797462812242,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,authors_ref,121.69859313964844,16.26075264432683,19.794465679693268,99.705,58,0,20000
NVIDIA H200,1,1048576,8192,128,2,authors_fallback,67.20449829101562,8.979526345405763,10.93091629593473,99.1,179,0,20000
NVIDIA H200,1,1048576,8192,128,2,std_fp16,43.92612838745117,5.869187883804568,7.144653182715619,99.685,62,0,20000
NVIDIA H200,1,1048576,8192,128,2,std_fp32acc,99.24547576904297,13.26068026683847,16.14243117601931,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,2,std_chunk,43.369537353515625,5.794818995115029,7.054122784338543,99.685,62,0,20000
````

## results/bench_main_s2.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash            median     7.484 ms  (min 7.471, max 7.524) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.148 ms  (min 6.095, max 6.652) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.699 ms  (min 121.556, max 121.972) | exact match 99.705%, strict violations 58/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.204 ms  (min 67.173, max 67.423) | exact match 99.100%, strict violations 179/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.926 ms  (min 43.901, max 43.989) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.245 ms  (min 99.190, max 99.372) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.370 ms  (min 43.342, max 43.439) | exact match 99.685%, strict violations 62/20000, violations at 2e-2 tol 0/20000
wrote results/bench_main_s2.csv (7 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 16.26x (autotuned 19.79x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.98x (autotuned 10.93x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.14x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.26x (autotuned 16.14x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.79x (autotuned 7.05x) faster than std_chunk
````

## results/bench_main_s3.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,3,flash,7.478784084320068,1.0,1.222202498291278,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,flash_autotune,6.119103908538818,0.8181950220180926,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,authors_ref,121.68803405761719,16.271098708778997,19.886577491813682,99.675,64,0,20000
NVIDIA H200,1,1048576,8192,128,3,authors_fallback,67.20665740966797,8.986308021724101,10.983088114566149,99.175,163,0,20000
NVIDIA H200,1,1048576,8192,128,3,std_fp16,43.93016052246094,5.8739709593387515,7.179181981394238,99.7,59,0,20000
NVIDIA H200,1,1048576,8192,128,3,std_fp32acc,99.20327758789062,13.264626504712052,16.212059652959773,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,3,std_chunk,43.35121536254883,5.796559290090816,7.084569245842513,99.7,59,0,20000
````

## results/bench_main_s3.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash            median     7.479 ms  (min 7.466, max 7.513) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.119 ms  (min 6.079, max 6.213) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.688 ms  (min 121.626, max 121.859) | exact match 99.675%, strict violations 64/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.207 ms  (min 67.176, max 67.565) | exact match 99.175%, strict violations 163/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.930 ms  (min 43.902, max 44.096) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.203 ms  (min 99.188, max 99.308) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.351 ms  (min 43.320, max 43.490) | exact match 99.700%, strict violations 59/20000, violations at 2e-2 tol 0/20000
wrote results/bench_main_s3.csv (7 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 16.27x (autotuned 19.89x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.99x (autotuned 10.98x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.87x (autotuned 7.18x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.26x (autotuned 16.21x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.80x (autotuned 7.08x) faster than std_chunk
````

## results/bench_main_s4.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,8192,128,4,flash,7.4705281257629395,1.0,1.2218500818344902,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,flash_autotune,6.11411190032959,0.818431012828183,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,authors_ref,121.63748550415039,16.282314109048077,19.894546826595267,99.705,59,0,20000
NVIDIA H200,1,1048576,8192,128,4,authors_fallback,67.19390487670898,8.994532079329625,10.98996975719185,99.11,178,0,20000
NVIDIA H200,1,1048576,8192,128,4,std_fp16,43.932464599609375,5.880770925432089,7.185420436489089,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,4,std_fp32acc,99.20851135253906,13.279986325251569,16.22615237826954,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,4,std_chunk,43.35291290283203,5.80319251504117,7.090631249404354,99.695,61,0,20000
````

## results/bench_main_s4.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=8192 d=128 | free GPU memory 148.1 GB
flash            median     7.471 ms  (min 7.458, max 7.509) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.114 ms  (min 6.089, max 6.176) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.637 ms  (min 121.565, max 121.800) | exact match 99.705%, strict violations 59/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.194 ms  (min 67.156, max 67.421) | exact match 99.110%, strict violations 178/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.932 ms  (min 43.910, max 43.983) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.209 ms  (min 99.193, max 99.324) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.353 ms  (min 43.323, max 43.414) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
wrote results/bench_main_s4.csv (7 rows so far)
B=1 N=1048576 K=8192: FlashAssign is 16.28x (autotuned 19.89x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.99x (autotuned 10.99x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.88x (autotuned 7.19x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.28x (autotuned 16.23x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.80x (autotuned 7.09x) faster than std_chunk
````

## results/bench_paper_shapes.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,1024,128,0,flash,0.9072479903697968,1.0,1.085765134874317,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,flash_autotune,0.8355840146541595,0.921009496326989,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,authors_ref,14.345152378082275,15.811721304816727,17.167815715119442,99.84,32,0,20000
NVIDIA H200,1,1048576,1024,128,0,authors_fallback,7.568288087844849,8.342027944046471,9.057483095792938,99.31,138,0,20000
NVIDIA H200,1,1048576,1024,128,0,std_fp16,4.639296054840088,5.113591988171942,5.552159894729735,99.835,33,0,20000
NVIDIA H200,1,1048576,1024,128,0,std_fp32acc,12.121455669403076,13.360686160861418,14.506567211461117,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,0,std_chunk,4.6725921630859375,5.150292106110234,5.592007603232908,99.835,33,0,20000
NVIDIA H200,1,1048576,4096,128,0,flash,3.7999359369277954,1.0,1.2616324364904739,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,flash_autotune,3.0119199752807617,0.792623882421519,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,authors_ref,58.493072509765625,15.393173327299987,19.420526770241658,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,authors_fallback,29.26262378692627,7.700820296087614,9.71560467312831,99.195,161,0,20000
NVIDIA H200,1,1048576,4096,128,0,std_fp16,17.574992179870605,4.625075914853392,5.835145795409893,99.76,48,0,20000
NVIDIA H200,1,1048576,4096,128,0,std_fp32acc,45.8699836730957,12.07125184067736,15.229482871243897,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,0,std_chunk,17.217904090881348,4.53110378087106,5.716587503051554,99.76,48,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash,7.475792169570923,1.0,1.2162657668595527,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,flash_autotune,6.146512031555176,0.8221887249051171,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,authors_ref,121.66719818115234,16.27482351320308,19.794510700789825,99.75,50,0,20000
NVIDIA H200,1,1048576,8192,128,0,authors_fallback,67.19534301757812,8.988390995015427,10.932272266385937,99.11,178,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp16,43.93707275390625,5.877246418479293,7.148293622194276,99.745,51,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_fp32acc,99.21460723876953,13.27145070225568,16.14161116571775,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,0,std_chunk,43.342111587524414,5.797661385497299,7.0514970710238885,99.745,51,0,20000
NVIDIA H200,1,524288,8192,128,0,flash,3.8172320127487183,1.0,1.267529846043157,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,flash_autotune,3.0115519762039185,0.7889360578937814,1.0,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,authors_ref,60.83827209472656,15.93779783139722,20.20163443149788,99.735,53,0,20000
NVIDIA H200,1,524288,8192,128,0,authors_fallback,33.5022087097168,8.776571242677093,11.124565996017294,99.185,163,0,20000
NVIDIA H200,1,524288,8192,128,0,std_fp16,21.66500759124756,5.675580504116905,7.193967682588845,99.74,52,0,20000
NVIDIA H200,1,524288,8192,128,0,std_fp32acc,49.633169174194336,13.002397812978208,16.48092729807615,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,0,std_chunk,21.69761562347412,5.684122828009626,7.204795333077436,99.74,52,0,20000
NVIDIA H200,32,65536,1024,128,0,flash,1.743391990661621,1.0,1.069681109980248,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,flash_autotune,1.6298240423202515,0.934858053180415,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,authors_ref,28.881328582763672,16.566170280387226,17.720519413646404,99.775,144,0,64000
NVIDIA H200,32,65536,1024,128,0,authors_fallback,16.433712005615234,9.426286281938582,10.083120373055646,99.4,384,0,64000
NVIDIA H200,32,65536,1024,128,0,std_fp16,10.339568138122559,5.9307190772390035,6.343978165522048,99.76875,148,0,64000
NVIDIA H200,32,65536,1024,128,0,std_fp32acc,24.238304138183594,13.902957147913192,14.871730633987605,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,0,std_chunk,10.36348819732666,5.944439490853513,6.358654632786606,99.76875,148,0,64000
NVIDIA H200,32,65536,4096,128,0,flash,7.518496036529541,1.0,1.2526851517509665,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,flash_autotune,6.001904010772705,0.7982851865069441,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,authors_ref,119.87774276733398,15.944377995930726,19.973285569407253,99.7375,168,0,64000
NVIDIA H200,32,65536,4096,128,0,authors_fallback,62.291982650756836,8.285165324036024,10.378703581221913,99.1921875,517,0,64000
NVIDIA H200,32,65536,4096,128,0,std_fp16,38.15750312805176,5.07515105982085,6.35756637553076,99.7296875,173,0,64000
NVIDIA H200,32,65536,4096,128,0,std_fp32acc,91.89750289916992,12.22285713162241,15.311391640756803,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,0,std_chunk,38.19363212585449,5.0799564088730005,6.36358596493737,99.7296875,173,0,64000
````

## results/bench_paper_shapes.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=1024 d=128 | free GPU memory 148.1 GB
flash            median     0.907 ms  (min 0.900, max 0.925) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     0.836 ms  (min 0.826, max 0.847) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    14.345 ms  (min 14.327, max 14.393) | exact match 99.840%, strict violations 32/20000, violations at 2e-2 tol 0/20000
authors_fallback median     7.568 ms  (min 7.558, max 7.595) | exact match 99.310%, strict violations 138/20000, violations at 2e-2 tol 0/20000
std_fp16         median     4.639 ms  (min 4.630, max 4.653) | exact match 99.835%, strict violations 33/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    12.121 ms  (min 12.113, max 12.136) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median     4.673 ms  (min 4.662, max 4.686) | exact match 99.835%, strict violations 33/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes.csv (7 rows so far)

== B=1 N=1048576 K=4096 d=128 | free GPU memory 147.5 GB
flash            median     3.800 ms  (min 3.791, max 3.827) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     3.012 ms  (min 2.986, max 3.078) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    58.493 ms  (min 58.440, max 58.843) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
authors_fallback median    29.263 ms  (min 29.236, max 29.385) | exact match 99.195%, strict violations 161/20000, violations at 2e-2 tol 0/20000
std_fp16         median    17.575 ms  (min 17.558, max 17.634) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    45.870 ms  (min 45.839, max 45.905) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    17.218 ms  (min 17.202, max 17.275) | exact match 99.760%, strict violations 48/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes.csv (14 rows so far)

== B=1 N=1048576 K=8192 d=128 | free GPU memory 147.1 GB
flash            median     7.476 ms  (min 7.461, max 7.503) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.147 ms  (min 6.086, max 6.290) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.667 ms  (min 121.587, max 121.824) | exact match 99.750%, strict violations 50/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.195 ms  (min 67.173, max 67.451) | exact match 99.110%, strict violations 178/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.937 ms  (min 43.899, max 44.026) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.215 ms  (min 99.187, max 99.286) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.342 ms  (min 43.323, max 43.426) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes.csv (21 rows so far)

== B=1 N=524288 K=8192 d=128 | free GPU memory 147.3 GB
flash            median     3.817 ms  (min 3.808, max 4.564) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     3.012 ms  (min 2.958, max 3.090) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    60.838 ms  (min 60.815, max 60.927) | exact match 99.735%, strict violations 53/20000, violations at 2e-2 tol 0/20000
authors_fallback median    33.502 ms  (min 33.487, max 33.597) | exact match 99.185%, strict violations 163/20000, violations at 2e-2 tol 0/20000
std_fp16         median    21.665 ms  (min 21.654, max 21.698) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    49.633 ms  (min 49.623, max 49.736) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    21.698 ms  (min 21.682, max 21.747) | exact match 99.740%, strict violations 52/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes.csv (28 rows so far)

== B=32 N=65536 K=1024 d=128 | free GPU memory 144.9 GB
flash            median     1.743 ms  (min 1.728, max 1.758) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune   median     1.630 ms  (min 1.573, max 1.649) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
authors_ref      median    28.881 ms  (min 28.864, max 29.065) | exact match 99.775%, strict violations 144/64000, violations at 2e-2 tol 0/64000
authors_fallback median    16.434 ms  (min 16.419, max 16.542) | exact match 99.400%, strict violations 384/64000, violations at 2e-2 tol 0/64000
std_fp16         median    10.340 ms  (min 10.331, max 10.370) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
std_fp32acc      median    24.238 ms  (min 24.221, max 24.272) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_chunk        median    10.363 ms  (min 10.347, max 10.417) | exact match 99.769%, strict violations 148/64000, violations at 2e-2 tol 0/64000
wrote results/bench_paper_shapes.csv (35 rows so far)

== B=32 N=65536 K=4096 d=128 | free GPU memory 145.6 GB
flash            median     7.518 ms  (min 7.496, max 7.564) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune   median     6.002 ms  (min 5.790, max 6.043) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
authors_ref      median   119.878 ms  (min 119.840, max 120.235) | exact match 99.737%, strict violations 168/64000, violations at 2e-2 tol 0/64000
authors_fallback median    62.292 ms  (min 62.261, max 62.674) | exact match 99.192%, strict violations 517/64000, violations at 2e-2 tol 0/64000
std_fp16         median    38.158 ms  (min 38.140, max 38.295) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
std_fp32acc      median    91.898 ms  (min 91.829, max 92.564) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_chunk        median    38.194 ms  (min 38.166, max 38.439) | exact match 99.730%, strict violations 173/64000, violations at 2e-2 tol 0/64000
wrote results/bench_paper_shapes.csv (42 rows so far)
B=1 N=1048576 K=1024: FlashAssign is 15.81x (autotuned 17.17x) faster than authors_ref
B=1 N=1048576 K=1024: FlashAssign is 8.34x (autotuned 9.06x) faster than authors_fallback
B=1 N=1048576 K=1024: FlashAssign is 5.11x (autotuned 5.55x) faster than std_fp16
B=1 N=1048576 K=1024: FlashAssign is 13.36x (autotuned 14.51x) faster than std_fp32acc
B=1 N=1048576 K=1024: FlashAssign is 5.15x (autotuned 5.59x) faster than std_chunk
B=1 N=1048576 K=4096: FlashAssign is 15.39x (autotuned 19.42x) faster than authors_ref
B=1 N=1048576 K=4096: FlashAssign is 7.70x (autotuned 9.72x) faster than authors_fallback
B=1 N=1048576 K=4096: FlashAssign is 4.63x (autotuned 5.84x) faster than std_fp16
B=1 N=1048576 K=4096: FlashAssign is 12.07x (autotuned 15.23x) faster than std_fp32acc
B=1 N=1048576 K=4096: FlashAssign is 4.53x (autotuned 5.72x) faster than std_chunk
B=1 N=1048576 K=8192: FlashAssign is 16.27x (autotuned 19.79x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 8.99x (autotuned 10.93x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.88x (autotuned 7.15x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.27x (autotuned 16.14x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.80x (autotuned 7.05x) faster than std_chunk
B=1 N=524288 K=8192: FlashAssign is 15.94x (autotuned 20.20x) faster than authors_ref
B=1 N=524288 K=8192: FlashAssign is 8.78x (autotuned 11.12x) faster than authors_fallback
B=1 N=524288 K=8192: FlashAssign is 5.68x (autotuned 7.19x) faster than std_fp16
B=1 N=524288 K=8192: FlashAssign is 13.00x (autotuned 16.48x) faster than std_fp32acc
B=1 N=524288 K=8192: FlashAssign is 5.68x (autotuned 7.20x) faster than std_chunk
B=32 N=65536 K=1024: FlashAssign is 16.57x (autotuned 17.72x) faster than authors_ref
B=32 N=65536 K=1024: FlashAssign is 9.43x (autotuned 10.08x) faster than authors_fallback
B=32 N=65536 K=1024: FlashAssign is 5.93x (autotuned 6.34x) faster than std_fp16
B=32 N=65536 K=1024: FlashAssign is 13.90x (autotuned 14.87x) faster than std_fp32acc
B=32 N=65536 K=1024: FlashAssign is 5.94x (autotuned 6.36x) faster than std_chunk
B=32 N=65536 K=4096: FlashAssign is 15.94x (autotuned 19.97x) faster than authors_ref
B=32 N=65536 K=4096: FlashAssign is 8.29x (autotuned 10.38x) faster than authors_fallback
B=32 N=65536 K=4096: FlashAssign is 5.08x (autotuned 6.36x) faster than std_fp16
B=32 N=65536 K=4096: FlashAssign is 12.22x (autotuned 15.31x) faster than std_fp32acc
B=32 N=65536 K=4096: FlashAssign is 5.08x (autotuned 6.36x) faster than std_chunk
````

## results/bench_paper_shapes_rep.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,1048576,1024,128,1,flash,0.9114879965782166,1.0,1.1020234385429615,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,1,flash_autotune,0.82710400223732,0.9074217162950259,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,1,authors_ref,14.354655742645264,15.748595479626223,17.35532134267983,99.79,42,0,20000
NVIDIA H200,1,1048576,1024,128,1,authors_fallback,7.57148814201355,8.306733791818866,9.154215336321238,99.37,126,0,20000
NVIDIA H200,1,1048576,1024,128,1,std_fp16,4.639312028884888,5.089822407207947,5.609103590764316,99.77,46,0,20000
NVIDIA H200,1,1048576,1024,128,1,std_fp32acc,12.125775814056396,13.303275369041966,14.660521266075511,100.0,0,0,20000
NVIDIA H200,1,1048576,1024,128,1,std_chunk,4.67473578453064,5.1286860628772875,5.6519322502193905,99.77,46,0,20000
NVIDIA H200,1,1048576,4096,128,1,flash,3.800607919692993,1.0,1.2483602986168303,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,1,flash_autotune,3.0444799661636353,0.8010507872670968,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,1,authors_ref,58.47627258300781,15.386031345146339,19.207310684554795,99.71,58,0,20000
NVIDIA H200,1,1048576,4096,128,1,authors_fallback,29.25811195373535,7.698271584957065,9.610216614630462,99.27,146,0,20000
NVIDIA H200,1,1048576,4096,128,1,std_fp16,17.563055992126465,4.62111755888389,5.7688196957517714,99.695,61,0,20000
NVIDIA H200,1,1048576,4096,128,1,std_fp32acc,45.82734298706055,12.05789809298782,15.052601264053584,100.0,0,0,20000
NVIDIA H200,1,1048576,4096,128,1,std_chunk,17.21723175048828,4.53012573627407,5.655229116906886,99.695,61,0,20000
NVIDIA H200,1,1048576,8192,128,1,flash,7.473871946334839,1.0,1.2151910221354336,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,flash_autotune,6.150367975234985,0.8229158887651407,1.0,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,authors_ref,121.77956771850586,16.294039902332837,19.800371003631383,99.72,55,0,20000
NVIDIA H200,1,1048576,8192,128,1,authors_fallback,67.31401443481445,9.006578506850792,10.944713341683041,99.27,146,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_fp16,43.955631256103516,5.881239546478878,7.146829495909001,99.715,56,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_fp32acc,99.25045013427734,13.279656227311925,16.137319024474355,100.0,0,0,20000
NVIDIA H200,1,1048576,8192,128,1,std_chunk,43.40396690368652,5.807427156277635,7.057133342014093,99.715,56,0,20000
NVIDIA H200,1,524288,8192,128,1,flash,3.823184013366699,1.0,1.2484078525711204,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,1,flash_autotune,3.0624479055404663,0.8010202738956507,1.0,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,1,authors_ref,60.88715171813965,15.925770641764734,19.881857127425707,99.745,51,0,20000
NVIDIA H200,1,524288,8192,128,1,authors_fallback,33.52667236328125,8.769306485396614,10.947671077971988,99.045,191,0,20000
NVIDIA H200,1,524288,8192,128,1,std_fp16,21.676447868347168,5.669737002603458,7.078144196063205,99.75,50,0,20000
NVIDIA H200,1,524288,8192,128,1,std_fp32acc,49.65257453918457,12.987231157482391,16.21336136015734,100.0,0,0,20000
NVIDIA H200,1,524288,8192,128,1,std_chunk,21.712352752685547,5.679128359182908,7.089868439363285,99.75,50,0,20000
NVIDIA H200,32,65536,1024,128,1,flash,1.7712960243225098,1.0,1.0808494003637528,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,1,flash_autotune,1.638800024986267,0.9251982743048722,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,1024,128,1,authors_ref,28.885519981384277,16.307562137973235,17.626018758223008,99.803125,126,0,64000
NVIDIA H200,32,65536,1024,128,1,authors_fallback,16.440671920776367,9.281718975835584,10.032140389376757,99.346875,418,0,64000
NVIDIA H200,32,65536,1024,128,1,std_fp16,10.346863746643066,5.841408553152805,6.313682931954905,99.796875,130,0,64000
NVIDIA H200,32,65536,1024,128,1,std_fp32acc,24.252880096435547,13.692166505997696,14.799169957688267,99.9984375,0,0,64000
NVIDIA H200,32,65536,1024,128,1,std_chunk,10.363632202148438,5.8508753250955605,6.323915086732613,99.796875,130,0,64000
NVIDIA H200,32,65536,4096,128,1,flash,7.520128011703491,1.0,1.2486265157137337,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,1,flash_autotune,6.022720098495483,0.8008799968727116,1.0,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,1,authors_ref,119.90326690673828,15.944311947899578,19.908490672958706,99.7421875,163,0,64000
NVIDIA H200,32,65536,4096,128,1,authors_fallback,62.3286247253418,8.288239858196624,10.34891605553974,99.2734375,463,0,64000
NVIDIA H200,32,65536,4096,128,1,std_fp16,38.16446495056152,5.074975438073207,6.336748898574129,99.759375,152,0,64000
NVIDIA H200,32,65536,4096,128,1,std_fp32acc,92.14318084716797,12.25287398083737,15.299263346172433,100.0,0,0,64000
NVIDIA H200,32,65536,4096,128,1,std_chunk,38.1899528503418,5.078364728752915,6.340980856786273,99.759375,152,0,64000
````

## results/bench_paper_shapes_rep.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=1048576 K=1024 d=128 | free GPU memory 148.1 GB
flash            median     0.911 ms  (min 0.902, max 0.926) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     0.827 ms  (min 0.822, max 0.841) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    14.355 ms  (min 14.333, max 14.516) | exact match 99.790%, strict violations 42/20000, violations at 2e-2 tol 0/20000
authors_fallback median     7.571 ms  (min 7.554, max 7.613) | exact match 99.370%, strict violations 126/20000, violations at 2e-2 tol 0/20000
std_fp16         median     4.639 ms  (min 4.632, max 4.656) | exact match 99.770%, strict violations 46/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    12.126 ms  (min 12.115, max 12.146) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median     4.675 ms  (min 4.656, max 4.695) | exact match 99.770%, strict violations 46/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes_rep.csv (7 rows so far)

== B=1 N=1048576 K=4096 d=128 | free GPU memory 147.5 GB
flash            median     3.801 ms  (min 3.795, max 3.826) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     3.044 ms  (min 2.916, max 3.124) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    58.476 ms  (min 58.441, max 58.605) | exact match 99.710%, strict violations 58/20000, violations at 2e-2 tol 0/20000
authors_fallback median    29.258 ms  (min 29.241, max 29.421) | exact match 99.270%, strict violations 146/20000, violations at 2e-2 tol 0/20000
std_fp16         median    17.563 ms  (min 17.549, max 17.594) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    45.827 ms  (min 45.803, max 46.014) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    17.217 ms  (min 17.193, max 17.426) | exact match 99.695%, strict violations 61/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes_rep.csv (14 rows so far)

== B=1 N=1048576 K=8192 d=128 | free GPU memory 147.1 GB
flash            median     7.474 ms  (min 7.465, max 7.505) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     6.150 ms  (min 6.094, max 6.178) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median   121.780 ms  (min 121.685, max 121.938) | exact match 99.720%, strict violations 55/20000, violations at 2e-2 tol 0/20000
authors_fallback median    67.314 ms  (min 67.199, max 67.598) | exact match 99.270%, strict violations 146/20000, violations at 2e-2 tol 0/20000
std_fp16         median    43.956 ms  (min 43.914, max 43.999) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    99.250 ms  (min 99.200, max 99.362) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    43.404 ms  (min 43.348, max 43.561) | exact match 99.715%, strict violations 56/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes_rep.csv (21 rows so far)

== B=1 N=524288 K=8192 d=128 | free GPU memory 147.3 GB
flash            median     3.823 ms  (min 3.816, max 3.900) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     3.062 ms  (min 3.027, max 3.117) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median    60.887 ms  (min 60.840, max 61.006) | exact match 99.745%, strict violations 51/20000, violations at 2e-2 tol 0/20000
authors_fallback median    33.527 ms  (min 33.501, max 33.597) | exact match 99.045%, strict violations 191/20000, violations at 2e-2 tol 0/20000
std_fp16         median    21.676 ms  (min 21.660, max 21.739) | exact match 99.750%, strict violations 50/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median    49.653 ms  (min 49.632, max 49.703) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median    21.712 ms  (min 21.691, max 21.835) | exact match 99.750%, strict violations 50/20000, violations at 2e-2 tol 0/20000
wrote results/bench_paper_shapes_rep.csv (28 rows so far)

== B=32 N=65536 K=1024 d=128 | free GPU memory 144.9 GB
flash            median     1.771 ms  (min 1.742, max 1.812) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune   median     1.639 ms  (min 1.579, max 1.711) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
authors_ref      median    28.886 ms  (min 28.867, max 29.129) | exact match 99.803%, strict violations 126/64000, violations at 2e-2 tol 0/64000
authors_fallback median    16.441 ms  (min 16.423, max 16.494) | exact match 99.347%, strict violations 418/64000, violations at 2e-2 tol 0/64000
std_fp16         median    10.347 ms  (min 10.328, max 10.449) | exact match 99.797%, strict violations 130/64000, violations at 2e-2 tol 0/64000
std_fp32acc      median    24.253 ms  (min 24.231, max 24.307) | exact match 99.998%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_chunk        median    10.364 ms  (min 10.350, max 10.479) | exact match 99.797%, strict violations 130/64000, violations at 2e-2 tol 0/64000
wrote results/bench_paper_shapes_rep.csv (35 rows so far)

== B=32 N=65536 K=4096 d=128 | free GPU memory 145.6 GB
flash            median     7.520 ms  (min 7.509, max 7.610) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
flash_autotune   median     6.023 ms  (min 6.000, max 6.138) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
authors_ref      median   119.903 ms  (min 119.844, max 120.162) | exact match 99.742%, strict violations 163/64000, violations at 2e-2 tol 0/64000
authors_fallback median    62.329 ms  (min 62.277, max 62.592) | exact match 99.273%, strict violations 463/64000, violations at 2e-2 tol 0/64000
std_fp16         median    38.164 ms  (min 38.151, max 38.274) | exact match 99.759%, strict violations 152/64000, violations at 2e-2 tol 0/64000
std_fp32acc      median    92.143 ms  (min 91.827, max 92.591) | exact match 100.000%, strict violations 0/64000, violations at 2e-2 tol 0/64000
std_chunk        median    38.190 ms  (min 38.174, max 38.334) | exact match 99.759%, strict violations 152/64000, violations at 2e-2 tol 0/64000
wrote results/bench_paper_shapes_rep.csv (42 rows so far)
B=1 N=1048576 K=1024: FlashAssign is 15.75x (autotuned 17.36x) faster than authors_ref
B=1 N=1048576 K=1024: FlashAssign is 8.31x (autotuned 9.15x) faster than authors_fallback
B=1 N=1048576 K=1024: FlashAssign is 5.09x (autotuned 5.61x) faster than std_fp16
B=1 N=1048576 K=1024: FlashAssign is 13.30x (autotuned 14.66x) faster than std_fp32acc
B=1 N=1048576 K=1024: FlashAssign is 5.13x (autotuned 5.65x) faster than std_chunk
B=1 N=1048576 K=4096: FlashAssign is 15.39x (autotuned 19.21x) faster than authors_ref
B=1 N=1048576 K=4096: FlashAssign is 7.70x (autotuned 9.61x) faster than authors_fallback
B=1 N=1048576 K=4096: FlashAssign is 4.62x (autotuned 5.77x) faster than std_fp16
B=1 N=1048576 K=4096: FlashAssign is 12.06x (autotuned 15.05x) faster than std_fp32acc
B=1 N=1048576 K=4096: FlashAssign is 4.53x (autotuned 5.66x) faster than std_chunk
B=1 N=1048576 K=8192: FlashAssign is 16.29x (autotuned 19.80x) faster than authors_ref
B=1 N=1048576 K=8192: FlashAssign is 9.01x (autotuned 10.94x) faster than authors_fallback
B=1 N=1048576 K=8192: FlashAssign is 5.88x (autotuned 7.15x) faster than std_fp16
B=1 N=1048576 K=8192: FlashAssign is 13.28x (autotuned 16.14x) faster than std_fp32acc
B=1 N=1048576 K=8192: FlashAssign is 5.81x (autotuned 7.06x) faster than std_chunk
B=1 N=524288 K=8192: FlashAssign is 15.93x (autotuned 19.88x) faster than authors_ref
B=1 N=524288 K=8192: FlashAssign is 8.77x (autotuned 10.95x) faster than authors_fallback
B=1 N=524288 K=8192: FlashAssign is 5.67x (autotuned 7.08x) faster than std_fp16
B=1 N=524288 K=8192: FlashAssign is 12.99x (autotuned 16.21x) faster than std_fp32acc
B=1 N=524288 K=8192: FlashAssign is 5.68x (autotuned 7.09x) faster than std_chunk
B=32 N=65536 K=1024: FlashAssign is 16.31x (autotuned 17.63x) faster than authors_ref
B=32 N=65536 K=1024: FlashAssign is 9.28x (autotuned 10.03x) faster than authors_fallback
B=32 N=65536 K=1024: FlashAssign is 5.84x (autotuned 6.31x) faster than std_fp16
B=32 N=65536 K=1024: FlashAssign is 13.69x (autotuned 14.80x) faster than std_fp32acc
B=32 N=65536 K=1024: FlashAssign is 5.85x (autotuned 6.32x) faster than std_chunk
B=32 N=65536 K=4096: FlashAssign is 15.94x (autotuned 19.91x) faster than authors_ref
B=32 N=65536 K=4096: FlashAssign is 8.29x (autotuned 10.35x) faster than authors_fallback
B=32 N=65536 K=4096: FlashAssign is 5.07x (autotuned 6.34x) faster than std_fp16
B=32 N=65536 K=4096: FlashAssign is 12.25x (autotuned 15.30x) faster than std_fp32acc
B=32 N=65536 K=4096: FlashAssign is 5.08x (autotuned 6.34x) faster than std_chunk
````

## results/nvidia_smi_end.txt

````text
Sat Dec 12 19:40:28 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.06              KMD Version: 620.70.06     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   0000000C:00:00.0 Off |                    0 |
| N/A   55C    P0            237W /  700W |       4MiB / 143771MiB |      6%      Default |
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
+ echo '=== STEP 2: environment ==='
=== STEP 2: environment ===
+ nvidia-smi
Sat Dec 12 19:28:49 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.06              KMD Version: 620.70.06     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   0000000C:00:00.0 Off |                    0 |
| N/A   38C    P0             80W /  700W |       4MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
+ nvidia-smi -q
+ grep -i -E 'product name|power limit|clocks'
    Product Name                                       : NVIDIA H200
    Clocks Event Reasons
        Applications Clocks Setting                    : Not Active
    Clocks Event Reasons Counters
        GPU Ceiling Power Limit
            Current Power Limit                        : 700.00 W
            Requested Power Limit                      : 700.00 W
            Default Power Limit                        : 700.00 W
        Min Power Limit                                : 200.00 W
        Max Power Limit                                : 700.00 W
        Current Power Limit                            : N/A
        Requested Power Limit                          : N/A
        Default Power Limit                            : N/A
        Min Power Limit                                : N/A
        Max Power Limit                                : N/A
    Clocks
    Applications Clocks
    Default Applications Clocks
    Deferred Clocks
    Max Clocks
    Max Customer Boost Clocks
    DLA Clocks
+ df -h
Filesystem      Size  Used Avail Use% Mounted on
none            512G  309M  512G   1% /
none            911G     0  911G   0% /dev
none            1.8T     0  1.8T   0% /dev/shm
none            911G     0  911G   0% /sys/fs/cgroup
none            512G  311M  512G   1% /__modal/mounts
none             32G   16G   17G  49% /etc/resolv.conf
none             32G   16G   17G  49% /__modal/.debug_shell
none            512G  311M  512G   1% /__modal/.task-startup
none            4.0K     0  4.0K   0% /sys/devices/virtual/dmi
none            512G  311M  512G   1% /__modal/.container-arguments
none             32G   16G   17G  49% /etc/vulkan/icd.d/nvidia_icd.json
none             32G   16G   17G  49% /usr/share/glvnd/egl_vendor.d/10_nvidia.json
none             32G   16G   17G  49% /usr/share/egl/egl_external_platform.d/15_nvidia_gbm.json
+ python --version
Python 3.12.3
+ echo '=== STEP 3: setup ==='
=== STEP 3: setup ===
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
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 88.0/88.0 MB 77.2 MB/s  0:00:01
Collecting nvidia-cuda-runtime-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_runtime_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (954 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 954.8/954.8 kB 90.2 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_cupti_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (10.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 10.2/10.2 MB 82.0 MB/s  0:00:00
Collecting nvidia-cudnn-cu12==9.7.1.26 (from torch==2.7.1)
  Downloading nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl (726.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 726.9/726.9 MB 81.3 MB/s  0:00:09
Collecting nvidia-cublas-cu12==12.8.3.14 (from torch==2.7.1)
  Downloading nvidia_cublas_cu12-12.8.3.14-py3-none-manylinux_2_27_x86_64.whl (609.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 609.6/609.6 MB 81.0 MB/s  0:00:07
Collecting nvidia-cufft-cu12==11.3.3.41 (from torch==2.7.1)
  Downloading nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (193.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 193.1/193.1 MB 81.2 MB/s  0:00:02
Collecting nvidia-curand-cu12==10.3.9.55 (from torch==2.7.1)
  Downloading nvidia_curand_cu12-10.3.9.55-py3-none-manylinux_2_27_x86_64.whl (63.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.6/63.6 MB 81.1 MB/s  0:00:00
Collecting nvidia-cusolver-cu12==11.7.2.55 (from torch==2.7.1)
  Downloading nvidia_cusolver_cu12-11.7.2.55-py3-none-manylinux_2_27_x86_64.whl (260.4 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 260.4/260.4 MB 81.2 MB/s  0:00:03
Collecting nvidia-cusparse-cu12==12.5.7.53 (from torch==2.7.1)
  Downloading nvidia_cusparse_cu12-12.5.7.53-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (292.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 292.1/292.1 MB 75.8 MB/s  0:00:03
Collecting nvidia-cusparselt-cu12==0.6.3 (from torch==2.7.1)
  Downloading nvidia_cusparselt_cu12-0.6.3-py3-none-manylinux2014_x86_64.whl (156.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 156.8/156.8 MB 81.1 MB/s  0:00:01
Collecting nvidia-nccl-cu12==2.26.2 (from torch==2.7.1)
  Downloading nvidia_nccl_cu12-2.26.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (201.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 201.3/201.3 MB 80.6 MB/s  0:00:02
Collecting nvidia-nvtx-cu12==12.8.55 (from torch==2.7.1)
  Downloading nvidia_nvtx_cu12-12.8.55-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (89 kB)
Collecting nvidia-nvjitlink-cu12==12.8.61 (from torch==2.7.1)
  Downloading nvidia_nvjitlink_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.2/39.2 MB 80.7 MB/s  0:00:00
Collecting nvidia-cufile-cu12==1.13.0.11 (from torch==2.7.1)
  Downloading nvidia_cufile_cu12-1.13.0.11-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.2/1.2 MB 83.5 MB/s  0:00:00
Collecting triton==3.3.1 (from torch==2.7.1)
  Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (1.5 kB)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from sympy>=1.13.3->torch==2.7.1) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch==2.7.1) (3.0.4)
Downloading torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl (1039.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.0/1.0 GB 66.8 MB/s  0:00:15
Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (155.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 155.7/155.7 MB 60.5 MB/s  0:00:02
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
  Stored in directory: /tmp/pip-ephem-wheel-cache-rtyft30z/wheels/cf/73/dc/659bc15eea876c675801472adabb093aaa089b67093e3e781a
Successfully built flash-kmeans
Installing collected packages: tqdm, flash-kmeans

Successfully installed flash-kmeans-0.3.1 tqdm-4.70.1

[notice] A new release of pip is available: 26.2.2 -> 26.3.1
[notice] To update, run: python3 -m pip install --upgrade pip
+ mkdir -p falsify results
+ pip freeze
+ grep -i -E 'torch|triton|numpy'
+ tee results/pip_freeze.txt
numpy==2.5.4
torch==2.7.1+cu128
torchelastic==0.2.2
torchvision==0.29.2+cu132
triton==3.3.1
+ python -c 'import torch,triton;print(torch.__version__,torch.version.cuda,triton.__version__,torch.cuda.get_device_name(0),torch.cuda.device_count())'
2.7.1+cu128 12.8 3.3.1 NVIDIA H200 1
+ echo '=== STEP 4: smoke test ==='
=== STEP 4: smoke test ===
+ cp /root/bench_assign.py falsify/bench_assign.py
+ sha256sum /root/bench_assign.py falsify/bench_assign.py
c06e98a9c8e1e66fe9d1ea9c285f907e64da21b7238636444bba560bfd2cf256  /root/bench_assign.py
c06e98a9c8e1e66fe9d1ea9c285f907e64da21b7238636444bba560bfd2cf256  falsify/bench_assign.py
+ python falsify/bench_assign.py --shapes 1,65536,1024 --reps 5 --warmup 2 --out results/smoke.csv
+ tee results/smoke.log
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=65536 K=1024 d=128 | free GPU memory 149.4 GB
flash            median     0.131 ms  (min 0.122, max 0.153) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     0.124 ms  (min 0.121, max 0.138) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median     0.958 ms  (min 0.957, max 0.976) | exact match 99.800%, strict violations 40/20000, violations at 2e-2 tol 0/20000
authors_fallback median     0.548 ms  (min 0.540, max 0.577) | exact match 99.315%, strict violations 136/20000, violations at 2e-2 tol 0/20000
std_fp16         median     0.322 ms  (min 0.319, max 0.335) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median     0.801 ms  (min 0.800, max 0.806) | exact match 99.995%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median     0.333 ms  (min 0.331, max 0.341) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
wrote results/smoke.csv (7 rows so far)
B=1 N=65536 K=1024: FlashAssign is 7.31x (autotuned 7.73x) faster than authors_ref
B=1 N=65536 K=1024: FlashAssign is 4.19x (autotuned 4.42x) faster than authors_fallback
B=1 N=65536 K=1024: FlashAssign is 2.46x (autotuned 2.60x) faster than std_fp16
B=1 N=65536 K=1024: FlashAssign is 6.12x (autotuned 6.46x) faster than std_fp32acc
B=1 N=65536 K=1024: FlashAssign is 2.54x (autotuned 2.69x) faster than std_chunk
+ '[' 0 '!=' 0 ']'
+ echo '=== STEP 4: benchmarks (sequential, GPU 0) ==='
=== STEP 4: benchmarks (sequential, GPU 0) ===
+ python falsify/bench_assign.py --shapes 1,1048576,8192 --out results/bench_main.csv
+ echo 'bench_main exit 0'
bench_main exit 0
+ python falsify/bench_assign.py --shapes '1,1048576,1024;1,1048576,4096;1,1048576,8192;1,524288,8192;32,65536,1024;32,65536,4096' --out results/bench_paper_shapes.csv
+ echo 'bench_paper_shapes exit 0'
bench_paper_shapes exit 0
+ python flash_kmeans/assign_euclid_triton.py
+ echo 'authors_selftest exit 0'
authors_selftest exit 0
+ python falsify/bench_assign.py --shapes 1,1048576,8192 --seed 1 --out results/bench_main_rep.csv
+ echo 'bench_main_rep exit 0'
bench_main_rep exit 0
+ python falsify/bench_assign.py --shapes 1,1048576,8192 --seed 2 --out results/bench_main_s2.csv
+ echo 'bench_main_s2 exit 0'
bench_main_s2 exit 0
+ python falsify/bench_assign.py --shapes 1,1048576,8192 --seed 3 --out results/bench_main_s3.csv
+ echo 'bench_main_s3 exit 0'
bench_main_s3 exit 0
+ python falsify/bench_assign.py --shapes 1,1048576,8192 --seed 4 --out results/bench_main_s4.csv
+ echo 'bench_main_s4 exit 0'
bench_main_s4 exit 0
+ python falsify/bench_assign.py --shapes '1,1048576,1024;1,1048576,4096;1,1048576,8192;1,524288,8192;32,65536,1024;32,65536,4096' --seed 1 --out results/bench_paper_shapes_rep.csv
+ echo 'bench_paper_shapes_rep exit 0'
bench_paper_shapes_rep exit 0
+ nvidia-smi
+ tee results/nvidia_smi_end.txt
Sat Dec 12 19:40:28 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.06              KMD Version: 620.70.06     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   0000000C:00:00.0 Off |                    0 |
| N/A   55C    P0            237W /  700W |       4MiB / 143771MiB |      6%      Default |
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

## results/smoke.csv

````text
gpu,B,N,K,d,seed,method,median_ms,speedup_flash_vs_this,speedup_flash_autotune_vs_this,exact_match_pct,strict_violations,violations_tol2e2,checked_rows
NVIDIA H200,1,65536,1024,128,0,flash,0.13097600638866425,1.0,1.0565307884875401,100.0,0,0,20000
NVIDIA H200,1,65536,1024,128,0,flash_autotune,0.12396799772977829,0.9464939506699412,1.0,100.0,0,0,20000
NVIDIA H200,1,65536,1024,128,0,authors_ref,0.9576640129089355,7.3117515132284545,7.725090591496224,99.8,40,0,20000
NVIDIA H200,1,65536,1024,128,0,authors_fallback,0.548416018486023,4.18714872752058,4.423851546601919,99.315,136,0,20000
NVIDIA H200,1,65536,1024,128,0,std_fp16,0.32185599207878113,2.457366054693184,2.5962828953675054,99.815,37,0,20000
NVIDIA H200,1,65536,1024,128,0,std_fp32acc,0.8014400005340576,6.118983336198445,6.464894288935862,99.995,0,0,20000
NVIDIA H200,1,65536,1024,128,0,std_chunk,0.33289599418640137,2.5416563183225365,2.6853381540616477,99.815,37,0,20000
````

## results/smoke.log

````text
GPU: NVIDIA H200 | torch 2.7.1+cu128 | CUDA 12.8 | python 3.12.3
triton 3.3.1

== B=1 N=65536 K=1024 d=128 | free GPU memory 149.4 GB
flash            median     0.131 ms  (min 0.122, max 0.153) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
flash_autotune   median     0.124 ms  (min 0.121, max 0.138) | exact match 100.000%, strict violations 0/20000, violations at 2e-2 tol 0/20000
authors_ref      median     0.958 ms  (min 0.957, max 0.976) | exact match 99.800%, strict violations 40/20000, violations at 2e-2 tol 0/20000
authors_fallback median     0.548 ms  (min 0.540, max 0.577) | exact match 99.315%, strict violations 136/20000, violations at 2e-2 tol 0/20000
std_fp16         median     0.322 ms  (min 0.319, max 0.335) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
std_fp32acc      median     0.801 ms  (min 0.800, max 0.806) | exact match 99.995%, strict violations 0/20000, violations at 2e-2 tol 0/20000
std_chunk        median     0.333 ms  (min 0.331, max 0.341) | exact match 99.815%, strict violations 37/20000, violations at 2e-2 tol 0/20000
wrote results/smoke.csv (7 rows so far)
B=1 N=65536 K=1024: FlashAssign is 7.31x (autotuned 7.73x) faster than authors_ref
B=1 N=65536 K=1024: FlashAssign is 4.19x (autotuned 4.42x) faster than authors_fallback
B=1 N=65536 K=1024: FlashAssign is 2.46x (autotuned 2.60x) faster than std_fp16
B=1 N=65536 K=1024: FlashAssign is 6.12x (autotuned 6.46x) faster than std_fp32acc
B=1 N=65536 K=1024: FlashAssign is 2.54x (autotuned 2.69x) faster than std_chunk
````

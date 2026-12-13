# Flash-KMeans run 3 (inspect_compile.py) on 1x H200 VM, 2026-12-13

VM 65b66c1c-3a68-40ec-b50d-394e8a30811c, created 2026-12-13T16:02:03Z, deleted 2026-12-13T16:05:50Z (lor vm get state VM_STATE_DELETED). Rate $5.434384/h; estimated cost ~$0.34 (rate x time). Script sha256 ec89223e460ef49b1e4a579190b31aa82a2347da4c518b48176ffe01e469f0aa.

Previous runs: run 1 VM b5e5dc6a (12.77 min, ~$1.16, deleted 2026-12-12T19:41:05Z); run 2 VM 88ecff9a (12.67 min, ~$1.15, deleted 2026-12-13T13:39:59Z).

## inspect.log without the [__output_code] lines (322 generated-code lines removed; full log in the tarball)
````text

######## flash
peak extra GPU memory during one call: 0.00 GB | agreement with flash: 1.00000
total GPU kernel time per call: 7.446 ms
      7.446 ms  x1  _euclid_assign_kernel

######## flash_autotune
peak extra GPU memory during one call: 0.00 GB | agreement with flash: 1.00000
total GPU kernel time per call: 4.739 ms
      4.739 ms  x1  _euclid_assign_kernel

######## std_fp16
peak extra GPU memory during one call: 17.21 GB | agreement with flash: 0.99732
total GPU kernel time per call: 44.730 ms
     17.358 ms  x8  void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::ArgMinOps<float>, unsigned int, long, 4, 4> >(at::native::ReduceOp<c10::Half,
     13.979 ms  x1  nvjet_hsh_256x160_64x4_1x2_h_badd_coopA_TNT
     13.388 ms  x8  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::opera
      0.004 ms  x1  nvjet_hsh_64x32_64x16_2x1_v_badd_TNT
      0.001 ms  x1  Memset (Device)
      0.001 ms  x1  void at::native::vectorized_elementwise_kernel<8, at::native::float16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std::array<char*, 2ul> >(int

######## compile_max_nocg
W1213 16:04:44.019000 550 torch/_inductor/debug.py:454] [0/0] model__0_inference_0 debug trace: /root/flash-kmeans/torch_compile_debug/run_2026_12_13_16_04_41_992737-pid_550/torchinductor/model__0_inference_0.0
peak extra GPU memory during one call: 17.19 GB | agreement with flash: 0.99732
total GPU kernel time per call: 33.800 ms
     13.975 ms  x1  nvjet_hsh_256x160_64x4_1x2_h_badd_coopA_TNT
     13.387 ms  x8  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::opera
      6.432 ms  x1  triton_red_fused_argmin_1
      0.004 ms  x1  nvjet_hsh_64x32_64x16_2x1_v_badd_TNT
      0.001 ms  x1  triton_poi_fused__to_copy_0
      0.001 ms  x1  Memset (Device)

######## compile_unfused_nocg
W1213 16:04:48.991000 550 torch/_inductor/debug.py:454] [1/0] model__1_inference_1 debug trace: /root/flash-kmeans/torch_compile_debug/run_2026_12_13_16_04_41_992737-pid_550/torchinductor/model__1_inference_1.1
peak extra GPU memory during one call: 17.19 GB | agreement with flash: 0.99859
total GPU kernel time per call: 12.406 ms
      7.167 ms  x1  triton_red_fused__to_copy_add_argmin_mul_sub_0
      5.234 ms  x1  nvjet_hsh_256x160_64x4_1x2_h_bz_coopA_TNT
      0.004 ms  x1  nvjet_hsh_64x32_64x16_2x1_v_bz_TNT
      0.001 ms  x1  Memset (Device)

wrote results/inspect/inspect_summary.json
reference sizes: N x K fp16 = 17.2 GB, fp32 = 34.4 GB
````

## inspect_summary.json
````json
{
 "gpu": "NVIDIA H200",
 "torch": "2.7.1+cu128",
 "B": 1,
 "N": 1048576,
 "K": 8192,
 "d": 128,
 "methods": {
  "flash": {
   "peak_extra_gb": 0.0,
   "agreement_with_flash": 1.0,
   "gpu_ms_per_call": 7.445654199999999,
   "kernels": [
    {
     "kernel": "_euclid_assign_kernel",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 7.445654199999999
    }
   ]
  },
  "flash_autotune": {
   "peak_extra_gb": 0.0,
   "agreement_with_flash": 1.0,
   "gpu_ms_per_call": 4.7386344,
   "kernels": [
    {
     "kernel": "_euclid_assign_kernel",
     "calls_per_iter": 0.8,
     "gpu_ms_per_iter": 4.7386344
    }
   ]
  },
  "std_fp16": {
   "peak_extra_gb": 17.205035008,
   "agreement_with_flash": 0.9973211288452148,
   "gpu_ms_per_call": 44.7301402,
   "kernels": [
    {
     "kernel": "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::ArgMinOps<float>, unsigned int, long, 4, 4> >(at::native::ReduceOp<c10::Half, at::native::ArgMinOps<float>, unsigned int, long, 4, 4>)",
     "calls_per_iter": 8.0,
     "gpu_ms_per_iter": 17.357782100000012
    },
    {
     "kernel": "nvjet_hsh_256x160_64x4_1x2_h_badd_coopA_TNT",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 13.978608899999998
    },
    {
     "kernel": "void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1} const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1} const&)::{lambda(int)#1})",
     "calls_per_iter": 7.9,
     "gpu_ms_per_iter": 13.387640099999986
    },
    {
     "kernel": "nvjet_hsh_64x32_64x16_2x1_v_badd_TNT",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 0.0037601000000020575
    },
    {
     "kernel": "Memset (Device)",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 0.001228999999998814
    },
    {
     "kernel": "void at::native::vectorized_elementwise_kernel<8, at::native::float16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std::array<char*, 2ul> >(int, at::native::float16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std::array<char*, 2ul>)",
     "calls_per_iter": 0.9,
     "gpu_ms_per_iter": 0.001120000000004802
    }
   ]
  },
  "compile_max_nocg": {
   "peak_extra_gb": 17.188257792,
   "agreement_with_flash": 0.9973211288452148,
   "gpu_ms_per_call": 33.800165,
   "kernels": [
    {
     "kernel": "nvjet_hsh_256x160_64x4_1x2_h_badd_coopA_TNT",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 13.9754755
    },
    {
     "kernel": "void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1} const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1}>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const::{lambda()#10}::operator()() const::{lambda(c10::Half)#1} const&)::{lambda(int)#1})",
     "calls_per_iter": 7.9,
     "gpu_ms_per_iter": 13.387067999999989
    },
    {
     "kernel": "triton_red_fused_argmin_1",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 6.4316470999999975
    },
    {
     "kernel": "nvjet_hsh_64x32_64x16_2x1_v_badd_TNT",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 0.004009700000007797
    },
    {
     "kernel": "triton_poi_fused__to_copy_0",
     "calls_per_iter": 0.9,
     "gpu_ms_per_iter": 0.0010559000000001106
    },
    {
     "kernel": "Memset (Device)",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 0.0009088000000037937
    }
   ]
  },
  "compile_unfused_nocg": {
   "peak_extra_gb": 17.188257792,
   "agreement_with_flash": 0.9985904693603516,
   "gpu_ms_per_call": 12.405761199999999,
   "kernels": [
    {
     "kernel": "triton_red_fused__to_copy_add_argmin_mul_sub_0",
     "calls_per_iter": 1.0,
     "gpu_ms_per_iter": 7.1673791
    },
    {
     "kernel": "nvjet_hsh_256x160_64x4_1x2_h_bz_coopA_TNT",
     "calls_per_iter": 0.9,
     "gpu_ms_per_iter": 5.2339341
    },
    {
     "kernel": "nvjet_hsh_64x32_64x16_2x1_v_bz_TNT",
     "calls_per_iter": 0.9,
     "gpu_ms_per_iter": 0.0035583999999988006
    },
    {
     "kernel": "Memset (Device)",
     "calls_per_iter": 0.9,
     "gpu_ms_per_iter": 0.0008896000000004279
    }
   ]
  }
 }
}````

## nvidia_smi.txt
````text
Sun Dec 13 16:04:10 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:72:00.0 Off |                    0 |
| N/A   31C    P0             75W /  700W |       4MiB / 143771MiB |      0%      Default |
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

## pip_freeze.txt
````text
numpy==2.5.4
torch==2.7.1+cu128
torchelastic==0.2.2
torchvision==0.29.2+cu132
triton==3.3.1
````

## run_all.log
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
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 88.0/88.0 MB 143.2 MB/s  0:00:00
Collecting nvidia-cuda-runtime-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_runtime_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (954 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 954.8/954.8 kB 228.4 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.8.57 (from torch==2.7.1)
  Downloading nvidia_cuda_cupti_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (10.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 10.2/10.2 MB 179.9 MB/s  0:00:00
Collecting nvidia-cudnn-cu12==9.7.1.26 (from torch==2.7.1)
  Downloading nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl (726.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 726.9/726.9 MB 164.0 MB/s  0:00:04
Collecting nvidia-cublas-cu12==12.8.3.14 (from torch==2.7.1)
  Downloading nvidia_cublas_cu12-12.8.3.14-py3-none-manylinux_2_27_x86_64.whl (609.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 609.6/609.6 MB 157.4 MB/s  0:00:03
Collecting nvidia-cufft-cu12==11.3.3.41 (from torch==2.7.1)
  Downloading nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (193.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 193.1/193.1 MB 147.5 MB/s  0:00:01
Collecting nvidia-curand-cu12==10.3.9.55 (from torch==2.7.1)
  Downloading nvidia_curand_cu12-10.3.9.55-py3-none-manylinux_2_27_x86_64.whl (63.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.6/63.6 MB 163.1 MB/s  0:00:00
Collecting nvidia-cusolver-cu12==11.7.2.55 (from torch==2.7.1)
  Downloading nvidia_cusolver_cu12-11.7.2.55-py3-none-manylinux_2_27_x86_64.whl (260.4 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 260.4/260.4 MB 153.7 MB/s  0:00:01
Collecting nvidia-cusparse-cu12==12.5.7.53 (from torch==2.7.1)
  Downloading nvidia_cusparse_cu12-12.5.7.53-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (292.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 292.1/292.1 MB 163.6 MB/s  0:00:01
Collecting nvidia-cusparselt-cu12==0.6.3 (from torch==2.7.1)
  Downloading nvidia_cusparselt_cu12-0.6.3-py3-none-manylinux2014_x86_64.whl (156.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 156.8/156.8 MB 170.5 MB/s  0:00:00
Collecting nvidia-nccl-cu12==2.26.2 (from torch==2.7.1)
  Downloading nvidia_nccl_cu12-2.26.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (201.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 201.3/201.3 MB 167.6 MB/s  0:00:01
Collecting nvidia-nvtx-cu12==12.8.55 (from torch==2.7.1)
  Downloading nvidia_nvtx_cu12-12.8.55-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (89 kB)
Collecting nvidia-nvjitlink-cu12==12.8.61 (from torch==2.7.1)
  Downloading nvidia_nvjitlink_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.2/39.2 MB 197.3 MB/s  0:00:00
Collecting nvidia-cufile-cu12==1.13.0.11 (from torch==2.7.1)
  Downloading nvidia_cufile_cu12-1.13.0.11-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.2/1.2 MB 204.9 MB/s  0:00:00
Collecting triton==3.3.1 (from torch==2.7.1)
  Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (1.5 kB)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from sympy>=1.13.3->torch==2.7.1) (1.3.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch==2.7.1) (3.0.4)
Downloading torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl (1039.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.0/1.0 GB 251.1 MB/s  0:00:04
Downloading triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (155.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 155.7/155.7 MB 231.3 MB/s  0:00:00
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
  Stored in directory: /tmp/pip-ephem-wheel-cache-kn9y4vf9/wheels/cf/73/dc/659bc15eea876c675801472adabb093aaa089b67093e3e781a
Successfully built flash-kmeans
Installing collected packages: tqdm, flash-kmeans

Successfully installed flash-kmeans-0.3.1 tqdm-4.70.1

[notice] A new release of pip is available: 26.2.2 -> 26.3.1
[notice] To update, run: python3 -m pip install --upgrade pip
+ mkdir -p falsify results/inspect
+ nvidia-smi
+ tee results/inspect/nvidia_smi.txt
Sun Dec 13 16:04:10 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:72:00.0 Off |                    0 |
| N/A   31C    P0             75W /  700W |       4MiB / 143771MiB |      0%      Default |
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
+ tee results/inspect/pip_freeze.txt
numpy==2.5.4
torch==2.7.1+cu128
torchelastic==0.2.2
torchvision==0.29.2+cu132
triton==3.3.1
+ echo '=== STEP 3: script ==='
=== STEP 3: script ===
+ cp /root/inspect_compile.py falsify/inspect_compile.py
+ sha256sum falsify/inspect_compile.py
ec89223e460ef49b1e4a579190b31aa82a2347da4c518b48176ffe01e469f0aa  falsify/inspect_compile.py
+ echo '=== STEP 4: run ==='
=== STEP 4: run ===
+ TORCH_COMPILE_DEBUG=1
+ TORCH_LOGS=output_code
+ python falsify/inspect_compile.py --out results/inspect
+ echo 'inspect exit 0'
inspect exit 0
+ tar czf results/inspect/torch_compile_debug.tgz torch_compile_debug
+ ls -la results/inspect
total 65
drwxr-xr-x 1 root root   140 Dec 13 16:04 .
drwxr-xr-x 1 root root    60 Dec 13 16:04 ..
-rw-r--r-- 1 root root 46559 Dec 13 16:04 inspect.log
-rw-r--r-- 1 root root  5291 Dec 13 16:04 inspect_summary.json
-rw-r--r-- 1 root root  1689 Dec 13 16:04 nvidia_smi.txt
-rw-r--r-- 1 root root    92 Dec 13 16:04 pip_freeze.txt
-rw-r--r-- 1 root root 10804 Dec 13 16:04 torch_compile_debug.tgz
+ touch /root/DONE
````

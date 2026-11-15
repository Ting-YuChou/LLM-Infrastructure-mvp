# Phase 1 results: run g4-final-20261115-050554-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| kbench | ok | 207 |
| e2e | ok | 859 |
| quality | ok | 342 |
| environment | ok | 2 |

## Environment

```
run_id: g4-final-20261115-050554-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA RTX PRO 6000 Blackwell Server Edition, 580.82.07, 97887 MiB, 2430 MHz, 12481 MHz, 600.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
sm_120, 188 SMs, 101376 B shared memory per block, L2 128 MiB, launch tables: sm120
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## Kernels (kbench)

Peak - GB/s and - TFLOPs bf16; measured copy 1,461 GB/s. Time per call from CUDA-graph replay, inputs rotated past L2. x base: speed relative to the first impl.

### w4a16_linear

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| qkv_proj M=1 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.5 | 910 | - | 62 | 1.00 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 12.7 | 1,035 | - | 71 | 1.14 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 12.7 | 1,035 | - | 71 | 1.14 |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 36.9 | 358 | - | 24 | 0.39 |
| qkv_proj M=1 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 39.5 | 334 | - | 23 | 0.37 |
| qkv_proj M=4 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.5 | 913 | - | 63 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 12.9 | 1,027 | - | 70 | 1.12 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 12.9 | 1,027 | - | 70 | 1.13 |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 39.9 | 332 | - | 23 | 0.36 |
| qkv_proj M=4 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.2 | 366 | - | 25 | 0.40 |
| qkv_proj M=8 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 916 | - | 63 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 12.9 | 1,031 | - | 71 | 1.12 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 12.9 | 1,031 | - | 71 | 1.12 |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 40.6 | 329 | - | 22 | 0.36 |
| qkv_proj M=8 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.5 | 366 | - | 25 | 0.40 |
| qkv_proj M=16 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 15.2 | 889 | - | 61 | 1.00 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 13.0 | 1,038 | - | 71 | 1.17 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 13.0 | 1,040 | - | 71 | 1.17 |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 41.6 | 324 | - | 22 | 0.36 |
| qkv_proj M=16 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 38.6 | 349 | - | 24 | 0.39 |
| qkv_proj M=32 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.2 | 975 | - | 67 | 1.00 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 16.2 | 854 | - | 58 | 0.88 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 15.7 | 881 | - | 60 | 0.90 |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 43.1 | 321 | - | 22 | 0.33 |
| qkv_proj M=32 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 47.7 | 290 | - | 20 | 0.30 |
| qkv_proj M=64 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 20.6 | 702 | - | 48 | 1.00 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 22.3 | 651 | - | 45 | 0.93 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 22.2 | 651 | - | 45 | 0.93 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_128x256 | ok (7.8e-03) | 37.2 | 389 | - | 27 | 0.55 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_256x128 | ok (7.8e-03) | 53.6 | 270 | - | 19 | 0.39 |
| qkv_proj M=64 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 63.1 | 230 | - | 16 | 0.33 |
| qkv_proj M=64 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 55.0 | 263 | - | 18 | 0.38 |
| qkv_proj M=128 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 34.1 | 463 | - | 32 | 1.00 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 28.7 | 549 | - | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 28.7 | 549 | - | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 46.2 | 342 | - | 23 | 0.74 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 58.3 | 271 | - | 19 | 0.59 |
| qkv_proj M=128 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 42.3 | 373 | - | 26 | 0.81 |
| qkv_proj M=128 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 42.1 | 375 | - | 26 | 0.81 |
| qkv_proj M=256 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 47.7 | 386 | - | 26 | 1.00 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 46.4 | 397 | - | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 46.4 | 397 | - | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 62.6 | 294 | - | 20 | 0.76 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 72.1 | 255 | - | 17 | 0.66 |
| qkv_proj M=256 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 154.1 | 119 | - | 8 | 0.31 |
| qkv_proj M=256 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 142.9 | 129 | - | 9 | 0.33 |
| qkv_proj M=384 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 65.4 | 322 | - | 22 | 1.00 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 67.0 | 314 | - | 21 | 0.98 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 67.1 | 313 | - | 21 | 0.97 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 77.5 | 271 | - | 19 | 0.84 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 106.0 | 198 | - | 14 | 0.62 |
| qkv_proj M=384 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 139.7 | 151 | - | 10 | 0.47 |
| qkv_proj M=384 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 123.5 | 170 | - | 12 | 0.53 |
| qkv_proj M=512 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 81.9 | 289 | - | 20 | 1.00 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 88.1 | 269 | - | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 88.1 | 269 | - | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 94.5 | 250 | - | 17 | 0.87 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 112.8 | 210 | - | 14 | 0.73 |
| qkv_proj M=512 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 139.2 | 170 | - | 12 | 0.59 |
| qkv_proj M=512 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.8 | 188 | - | 13 | 0.65 |
| qkv_proj M=768 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 115.9 | 249 | - | 17 | 1.00 |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 130.9 | 221 | - | 15 | 0.89 |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 153.9 | 188 | - | 13 | 0.75 |
| qkv_proj M=768 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 142.7 | 203 | - | 14 | 0.81 |
| qkv_proj M=768 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 128.9 | 224 | - | 15 | 0.90 |
| qkv_proj M=1024 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 149.8 | 228 | - | 16 | 1.00 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 166.0 | 206 | - | 14 | 0.90 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 194.7 | 175 | - | 12 | 0.77 |
| qkv_proj M=1024 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 203.7 | 168 | - | 11 | 0.74 |
| qkv_proj M=1024 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 189.5 | 180 | - | 12 | 0.79 |
| qkv_proj M=2048 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 298.1 | 185 | - | 13 | 1.00 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 317.3 | 174 | - | 12 | 0.94 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 365.7 | 151 | - | 10 | 0.82 |
| qkv_proj M=2048 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 374.5 | 147 | - | 10 | 0.80 |
| qkv_proj M=2048 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 357.4 | 154 | - | 11 | 0.83 |
| o_proj M=1 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 865 | - | 59 | 1.00 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 9.5 | 926 | - | 63 | 1.07 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 9.5 | 926 | - | 63 | 1.07 |
| o_proj M=1 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 27.7 | 318 | - | 22 | 0.37 |
| o_proj M=1 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.6 | 331 | - | 23 | 0.38 |
| o_proj M=4 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 870 | - | 60 | 1.00 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 9.7 | 908 | - | 62 | 1.04 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 9.7 | 908 | - | 62 | 1.04 |
| o_proj M=4 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 33.6 | 263 | - | 18 | 0.30 |
| o_proj M=4 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.5 | 334 | - | 23 | 0.38 |
| o_proj M=8 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 876 | - | 60 | 1.00 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 10.0 | 896 | - | 61 | 1.02 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 10.0 | 895 | - | 61 | 1.02 |
| o_proj M=8 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 34.5 | 258 | - | 18 | 0.30 |
| o_proj M=8 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.6 | 335 | - | 23 | 0.38 |
| o_proj M=16 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.5 | 863 | - | 59 | 1.00 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 10.3 | 878 | - | 60 | 1.02 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 10.3 | 878 | - | 60 | 1.02 |
| o_proj M=16 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 35.1 | 258 | - | 18 | 0.30 |
| o_proj M=16 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.9 | 337 | - | 23 | 0.39 |
| o_proj M=32 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 11.5 | 808 | - | 55 | 1.00 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 12.2 | 765 | - | 52 | 0.95 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 12.2 | 765 | - | 52 | 0.95 |
| o_proj M=32 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 35.3 | 264 | - | 18 | 0.33 |
| o_proj M=32 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.6 | 304 | - | 21 | 0.38 |
| o_proj M=64 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 16.9 | 581 | - | 40 | 1.00 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 17.7 | 554 | - | 38 | 0.95 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 17.7 | 555 | - | 38 | 0.95 |
| o_proj M=64 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 36.4 | 270 | - | 18 | 0.46 |
| o_proj M=64 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 41.1 | 239 | - | 16 | 0.41 |
| o_proj M=64 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 38.7 | 254 | - | 17 | 0.44 |
| o_proj M=64 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.9 | 318 | - | 22 | 0.55 |
| o_proj M=128 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 23.8 | 456 | - | 31 | 1.00 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 23.6 | 462 | - | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 23.6 | 462 | - | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 51.3 | 212 | - | 15 | 0.47 |
| o_proj M=128 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 47.1 | 231 | - | 16 | 0.51 |
| o_proj M=128 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 30.0 | 363 | - | 25 | 0.79 |
| o_proj M=128 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.6 | 356 | - | 24 | 0.78 |
| o_proj M=256 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 36.6 | 355 | - | 24 | 1.00 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 34.2 | 379 | - | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 34.2 | 379 | - | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 55.9 | 232 | - | 16 | 0.65 |
| o_proj M=256 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 61.3 | 212 | - | 14 | 0.60 |
| o_proj M=256 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 47.5 | 273 | - | 19 | 0.77 |
| o_proj M=256 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 37.8 | 344 | - | 24 | 0.97 |
| o_proj M=384 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 48.0 | 314 | - | 22 | 1.00 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 48.8 | 309 | - | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 48.8 | 309 | - | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 62.9 | 240 | - | 16 | 0.76 |
| o_proj M=384 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 78.3 | 192 | - | 13 | 0.61 |
| o_proj M=384 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 150.0 | 100 | - | 7 | 0.32 |
| o_proj M=384 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 142.5 | 106 | - | 7 | 0.34 |
| o_proj M=512 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 59.0 | 291 | - | 20 | 1.00 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 62.3 | 276 | - | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 62.3 | 276 | - | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 71.3 | 241 | - | 16 | 0.83 |
| o_proj M=512 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 81.2 | 211 | - | 14 | 0.73 |
| o_proj M=512 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 70.5 | 244 | - | 17 | 0.84 |
| o_proj M=512 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 60.3 | 285 | - | 19 | 0.98 |
| o_proj M=768 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 81.5 | 262 | - | 18 | 1.00 |
| o_proj M=768 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 97.2 | 220 | - | 15 | 0.84 |
| o_proj M=768 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 112.5 | 190 | - | 13 | 0.72 |
| o_proj M=768 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 133.9 | 160 | - | 11 | 0.61 |
| o_proj M=768 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.3 | 171 | - | 12 | 0.65 |
| o_proj M=1024 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 106.1 | 241 | - | 16 | 1.00 |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 120.4 | 212 | - | 15 | 0.88 |
| o_proj M=1024 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 136.4 | 187 | - | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 136.7 | 187 | - | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 127.1 | 201 | - | 14 | 0.83 |
| o_proj M=2048 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 197.7 | 214 | - | 15 | 1.00 |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 220.4 | 192 | - | 13 | 0.90 |
| o_proj M=2048 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 254.6 | 166 | - | 11 | 0.78 |
| o_proj M=2048 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 244.5 | 173 | - | 12 | 0.81 |
| o_proj M=2048 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 235.1 | 180 | - | 12 | 0.84 |
| gate_up_proj M=1 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 45.0 | 1,368 | - | 94 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 43.5 | 1,413 | - | 97 | 1.03 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 43.5 | 1,413 | - | 97 | 1.03 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 321.8 | 191 | - | 13 | 0.14 |
| gate_up_proj M=1 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 155.2 | 396 | - | 27 | 0.29 |
| gate_up_proj M=4 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 44.8 | 1,378 | - | 94 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 43.7 | 1,413 | - | 97 | 1.03 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 43.7 | 1,413 | - | 97 | 1.03 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 345.1 | 179 | - | 12 | 0.13 |
| gate_up_proj M=4 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 155.9 | 396 | - | 27 | 0.29 |
| gate_up_proj M=8 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 44.9 | 1,381 | - | 95 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 43.7 | 1,420 | - | 97 | 1.03 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 43.7 | 1,420 | - | 97 | 1.03 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 346.0 | 179 | - | 12 | 0.13 |
| gate_up_proj M=8 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 156.4 | 396 | - | 27 | 0.29 |
| gate_up_proj M=16 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 45.5 | 1,373 | - | 94 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 43.6 | 1,433 | - | 98 | 1.04 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 43.6 | 1,433 | - | 98 | 1.04 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 346.6 | 180 | - | 12 | 0.13 |
| gate_up_proj M=16 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 158.2 | 395 | - | 27 | 0.29 |
| gate_up_proj M=32 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 47.8 | 1,330 | - | 91 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 46.0 | 1,381 | - | 95 | 1.04 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 46.0 | 1,381 | - | 95 | 1.04 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 375.2 | 169 | - | 12 | 0.13 |
| gate_up_proj M=32 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 192.3 | 331 | - | 23 | 0.25 |
| gate_up_proj M=64 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 54.9 | 1,196 | - | 82 | 1.00 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 55.5 | 1,183 | - | 81 | 0.99 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 55.5 | 1,182 | - | 81 | 0.99 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 98.7 | 665 | - | 46 | 0.56 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 197.2 | 333 | - | 23 | 0.28 |
| gate_up_proj M=64 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 404.7 | 162 | - | 11 | 0.14 |
| gate_up_proj M=64 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 198.8 | 330 | - | 23 | 0.28 |
| gate_up_proj M=128 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 96.5 | 724 | - | 50 | 1.00 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 99.2 | 704 | - | 48 | 0.97 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 101.5 | 688 | - | 47 | 0.95 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 107.9 | 647 | - | 44 | 0.89 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 202.2 | 346 | - | 24 | 0.48 |
| gate_up_proj M=128 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 406.3 | 172 | - | 12 | 0.24 |
| gate_up_proj M=128 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 202.2 | 346 | - | 24 | 0.48 |
| gate_up_proj M=256 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 178.3 | 439 | - | 30 | 1.00 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 192.4 | 407 | - | 28 | 0.93 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 194.1 | 403 | - | 28 | 0.92 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 189.3 | 413 | - | 28 | 0.94 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 242.8 | 322 | - | 22 | 0.73 |
| gate_up_proj M=256 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 453.7 | 172 | - | 12 | 0.39 |
| gate_up_proj M=256 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 263.2 | 297 | - | 20 | 0.68 |
| gate_up_proj M=384 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 258.3 | 335 | - | 23 | 1.00 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 288.4 | 300 | - | 21 | 0.90 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 288.7 | 300 | - | 21 | 0.89 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 270.8 | 320 | - | 22 | 0.95 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 407.4 | 213 | - | 15 | 0.63 |
| gate_up_proj M=384 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 433.7 | 200 | - | 14 | 0.60 |
| gate_up_proj M=384 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 260.0 | 333 | - | 23 | 0.99 |
| gate_up_proj M=512 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 341.9 | 278 | - | 19 | 1.00 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 382.7 | 248 | - | 17 | 0.89 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 383.0 | 248 | - | 17 | 0.89 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 362.8 | 262 | - | 18 | 0.94 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 445.0 | 214 | - | 15 | 0.77 |
| gate_up_proj M=512 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 542.8 | 175 | - | 12 | 0.63 |
| gate_up_proj M=512 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 363.5 | 261 | - | 18 | 0.94 |
| gate_up_proj M=768 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 513.6 | 218 | - | 15 | 1.00 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 526.2 | 212 | - | 15 | 0.98 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 634.9 | 176 | - | 12 | 0.81 |
| gate_up_proj M=768 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 657.9 | 170 | - | 12 | 0.78 |
| gate_up_proj M=768 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 502.8 | 222 | - | 15 | 1.02 |
| gate_up_proj M=1024 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 682.7 | 188 | - | 13 | 1.00 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 699.7 | 184 | - | 13 | 0.98 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 825.7 | 156 | - | 11 | 0.83 |
| gate_up_proj M=1024 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 793.0 | 162 | - | 11 | 0.86 |
| gate_up_proj M=1024 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 639.9 | 201 | - | 14 | 1.07 |
| gate_up_proj M=2048 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 1362.3 | 144 | - | 10 | 1.00 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 1405.8 | 139 | - | 10 | 0.97 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 1619.4 | 121 | - | 8 | 0.84 |
| gate_up_proj M=2048 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 1419.3 | 138 | - | 9 | 0.96 |
| gate_up_proj M=2048 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 1258.6 | 155 | - | 11 | 1.08 |
| down_proj M=1 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,262 | - | 86 | 1.00 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 24.2 | 1,273 | - | 87 | 1.01 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 24.2 | 1,272 | - | 87 | 1.01 |
| down_proj M=1 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 131.8 | 234 | - | 16 | 0.19 |
| down_proj M=1 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 80.6 | 382 | - | 26 | 0.30 |
| down_proj M=4 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,264 | - | 87 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 24.4 | 1,266 | - | 87 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 24.4 | 1,266 | - | 87 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 120.0 | 257 | - | 18 | 0.20 |
| down_proj M=4 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 83.3 | 371 | - | 25 | 0.29 |
| down_proj M=8 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.5 | 1,266 | - | 87 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 24.6 | 1,262 | - | 86 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 24.6 | 1,262 | - | 86 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 171.9 | 180 | - | 12 | 0.14 |
| down_proj M=8 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 97.7 | 318 | - | 22 | 0.25 |
| down_proj M=16 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.9 | 1,260 | - | 86 | 1.00 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 25.0 | 1,251 | - | 86 | 0.99 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 25.0 | 1,251 | - | 86 | 0.99 |
| down_proj M=16 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 173.4 | 181 | - | 12 | 0.14 |
| down_proj M=16 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 98.4 | 318 | - | 22 | 0.25 |
| down_proj M=32 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 26.1 | 1,223 | - | 84 | 1.00 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.1 | 1,178 | - | 81 | 0.96 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.1 | 1,178 | - | 81 | 0.96 |
| down_proj M=32 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 144.7 | 221 | - | 15 | 0.18 |
| down_proj M=32 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 87.9 | 363 | - | 25 | 0.30 |
| down_proj M=64 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 34.5 | 958 | - | 66 | 1.00 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 37.1 | 892 | - | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 37.1 | 892 | - | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_large_128x256 | ok (7.8e-03) | 65.5 | 506 | - | 35 | 0.53 |
| down_proj M=64 N=4096 K=14336 | cuda_large_256x128 | ok (7.8e-03) | 107.4 | 308 | - | 21 | 0.32 |
| down_proj M=64 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 191.6 | 173 | - | 12 | 0.18 |
| down_proj M=64 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 116.5 | 284 | - | 19 | 0.30 |
| down_proj M=128 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 59.7 | 594 | - | 41 | 1.00 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 55.7 | 637 | - | 44 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 55.7 | 637 | - | 44 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 79.1 | 448 | - | 31 | 0.76 |
| down_proj M=128 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 115.6 | 307 | - | 21 | 0.52 |
| down_proj M=128 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 147.2 | 241 | - | 16 | 0.41 |
| down_proj M=128 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 102.2 | 347 | - | 24 | 0.58 |
| down_proj M=256 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 97.9 | 410 | - | 28 | 1.00 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 99.6 | 403 | - | 28 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 99.7 | 403 | - | 28 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 117.0 | 343 | - | 24 | 0.84 |
| down_proj M=256 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 141.7 | 283 | - | 19 | 0.69 |
| down_proj M=256 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 184.9 | 217 | - | 15 | 0.53 |
| down_proj M=256 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 111.3 | 361 | - | 25 | 0.88 |
| down_proj M=384 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 140.1 | 320 | - | 22 | 1.00 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 144.2 | 311 | - | 21 | 0.97 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 145.3 | 309 | - | 21 | 0.96 |
| down_proj M=384 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 150.0 | 299 | - | 20 | 0.93 |
| down_proj M=384 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 213.2 | 211 | - | 14 | 0.66 |
| down_proj M=384 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 259.4 | 173 | - | 12 | 0.54 |
| down_proj M=384 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 178.2 | 252 | - | 17 | 0.79 |
| down_proj M=512 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 180.5 | 275 | - | 19 | 1.00 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 192.0 | 258 | - | 18 | 0.94 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 193.0 | 257 | - | 18 | 0.94 |
| down_proj M=512 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 185.4 | 268 | - | 18 | 0.97 |
| down_proj M=512 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 221.9 | 224 | - | 15 | 0.81 |
| down_proj M=512 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 260.9 | 190 | - | 13 | 0.69 |
| down_proj M=512 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 183.5 | 270 | - | 19 | 0.98 |
| down_proj M=768 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 260.8 | 226 | - | 16 | 1.00 |
| down_proj M=768 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 266.7 | 221 | - | 15 | 0.98 |
| down_proj M=768 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 322.2 | 183 | - | 13 | 0.81 |
| down_proj M=768 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 357.9 | 165 | - | 11 | 0.73 |
| down_proj M=768 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 280.9 | 210 | - | 14 | 0.93 |
| down_proj M=1024 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 335.7 | 204 | - | 14 | 1.00 |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 349.2 | 196 | - | 13 | 0.96 |
| down_proj M=1024 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 414.5 | 165 | - | 11 | 0.81 |
| down_proj M=1024 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 477.3 | 143 | - | 10 | 0.70 |
| down_proj M=1024 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 409.4 | 167 | - | 11 | 0.82 |
| down_proj M=2048 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 669.8 | 159 | - | 11 | 1.00 |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 707.8 | 150 | - | 10 | 0.95 |
| down_proj M=2048 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 826.0 | 129 | - | 9 | 0.81 |
| down_proj M=2048 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 717.6 | 148 | - | 10 | 0.93 |
| down_proj M=2048 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 656.6 | 162 | - | 11 | 1.02 |


## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_a100tab | paged | 1 | 128 | 256 | 4.20 | 238 | awq_marlin | 4.69 | 213 | 0.90x |
| awq_a100tab | paged | 16 | 1024 | 256 | 6.11 | 2,618 | awq_marlin | 6.31 | 2,535 | 0.97x |
| awq_a100tab | paged | 32 | 1024 | 256 | 8.38 | 3,818 | awq_marlin | 8.08 | 3,963 | 1.04x |
| awq_a100tab | paged | 64 | 1024 | 256 | 12.53 | 5,107 | awq_marlin | 12.58 | 5,086 | 1.00x |
| awq_a100tab | paged | 128 | 1024 | 256 | 21.33 | 6,002 | awq_marlin | 21.77 | 5,878 | 0.98x |
| awq_a100tab | paged | 256 | 512 | 256 | 28.52 | 8,977 | awq_marlin | 28.03 | 9,134 | 1.02x |
| awq_full | paged | 1 | 128 | 256 | 3.98 | 251 | awq_marlin | 4.69 | 213 | 0.85x |
| awq_full | paged | 16 | 1024 | 256 | 5.75 | 2,785 | awq_marlin | 6.31 | 2,535 | 0.91x |
| awq_full | paged | 32 | 1024 | 256 | 7.80 | 4,103 | awq_marlin | 8.08 | 3,963 | 0.97x |
| awq_full | paged | 64 | 1024 | 256 | 12.30 | 5,203 | awq_marlin | 12.58 | 5,086 | 0.98x |
| awq_full | paged | 128 | 1024 | 256 | 21.33 | 6,000 | awq_marlin | 21.77 | 5,878 | 0.98x |
| awq_full | paged | 256 | 512 | 256 | 28.53 | 8,972 | awq_marlin | 28.03 | 9,134 | 1.02x |
| awq_int8 | paged | 1 | 128 | 256 | 3.66 | 273 | awq_marlin | 4.69 | 213 | 0.78x |
| awq_int8 | paged | 16 | 1024 | 256 | 5.41 | 2,960 | awq_marlin | 6.31 | 2,535 | 0.86x |
| awq_int8 | paged | 32 | 1024 | 256 | 7.45 | 4,297 | awq_marlin | 8.08 | 3,963 | 0.92x |
| awq_int8 | paged | 64 | 1024 | 256 | 11.95 | 5,354 | awq_marlin | 12.58 | 5,086 | 0.95x |
| awq_int8 | paged | 128 | 1024 | 256 | 21.33 | 6,000 | awq_marlin | 21.77 | 5,878 | 0.98x |
| awq_int8 | paged | 256 | 512 | 256 | 28.53 | 8,973 | awq_marlin | 28.03 | 9,134 | 1.02x |
| bf16_full | paged | 1 | 128 | 256 | 10.63 | 94 | bf16 | 11.22 | 89 | 0.95x |
| bf16_full | paged | 16 | 1024 | 256 | 12.67 | 1,263 | bf16 | 13.42 | 1,192 | 0.94x |
| bf16_full | paged | 32 | 1024 | 256 | 15.62 | 2,048 | bf16 | 16.01 | 1,999 | 0.98x |
| bf16_full | paged | 64 | 1024 | 256 | 20.43 | 3,133 | bf16 | 20.62 | 3,103 | 0.99x |
| bf16_full | paged | 128 | 1024 | 256 | 26.50 | 4,831 | bf16 | 26.55 | 4,821 | 1.00x |
| bf16_full | paged | 256 | 512 | 256 | 34.13 | 7,500 | bf16 | 33.90 | 7,552 | 1.01x |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_full_b1 | 4.13 | 3.95 | 0.18 | 330 | 2 | gemm 89%, attention 6%, norm 3%, rope 1% |
| nano_awq_full_b64 | 11.77 | 11.61 | 0.16 | 300 | 2 | attention 55%, gemm 42%, norm 1%, rope 1% |
| vllmw4_b1 | 4.71 | 4.46 | 0.26 | 399 | 15 | other 67%, gemm 16%, attention 11%, norm 3% |
| vllmw4_b64 | 12.14 | 11.87 | 0.28 | 463 | 15 | attention 54%, other 35%, gemm 7%, elementwise/copy 3% |

## Teacher-forced quality (288627 tokens, chunks of 2048)

| config | attention | linear | weights | KV cache | weight GiB | perplexity | top-1 agreement |
|---|---|---|---|---|---:|---:|---:|
| bf16_triton | triton | triton | none | auto | 15.0 | 7.233 | - |
| awq_triton | triton | triton | awq | auto | 5.4 | 7.563 | 90.06% vs bf16_triton |
| vllm_bf16 | vllm | vllm | none | auto | - | 7.232 | 98.82% vs bf16_triton |
| vllm_awq | vllm | vllm | awq_marlin | auto | - | 7.560 | 90.10% vs bf16_triton |


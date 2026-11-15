# Phase 1 results: run g4-n1-20261114-212626-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| install_nsys | ok | 0 |
| install_vllm | ok | 66 |
| download_model | ok | 72 |
| cuda129 | ok | 24 |
| tests | **1** | 484 |
| kbench | ok | 144 |
| e2e | **1** | 634 |
| environment | ok | 1 |

## Environment

```
run_id: g4-n1-20261114-212626-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA RTX PRO 6000 Blackwell Server Edition, 580.82.07, 97887 MiB, 2430 MHz, 12481 MHz, 600.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## Tests

```
21 failed, 1388 passed, 1 warning in 482.30s (0:08:02)
```

## Kernels (kbench)

Peak 1,555 GB/s HBM and 312 TFLOPs bf16; measured copy 1,461 GB/s. Time per call from CUDA-graph replay, inputs rotated past L2. x base: speed relative to the first impl.

### w4a16_linear

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| qkv_proj M=1 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 906 | 58 | 62 | 1.00 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 13.8 | 958 | 62 | 66 | 1.06 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 13.8 | 957 | 62 | 66 | 1.06 |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 37.2 | 354 | 23 | 24 | 0.39 |
| qkv_proj M=1 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 39.2 | 337 | 22 | 23 | 0.37 |
| qkv_proj M=4 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 908 | 58 | 62 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.0 | 949 | 61 | 65 | 1.04 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.0 | 949 | 61 | 65 | 1.04 |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 40.3 | 329 | 21 | 22 | 0.36 |
| qkv_proj M=4 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.3 | 365 | 23 | 25 | 0.40 |
| qkv_proj M=8 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 914 | 59 | 63 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.2 | 940 | 60 | 64 | 1.03 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.1 | 949 | 61 | 65 | 1.04 |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 41.2 | 324 | 21 | 22 | 0.35 |
| qkv_proj M=8 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.8 | 362 | 23 | 25 | 0.40 |
| qkv_proj M=16 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 15.2 | 886 | 57 | 61 | 1.00 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.4 | 940 | 60 | 64 | 1.06 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.3 | 942 | 61 | 64 | 1.06 |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 41.3 | 327 | 21 | 22 | 0.37 |
| qkv_proj M=16 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 39.3 | 344 | 22 | 24 | 0.39 |
| qkv_proj M=32 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.2 | 973 | 63 | 67 | 1.00 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 17.3 | 797 | 51 | 55 | 0.82 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 17.3 | 797 | 51 | 55 | 0.82 |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 42.2 | 328 | 21 | 22 | 0.34 |
| qkv_proj M=32 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 44.4 | 312 | 20 | 21 | 0.32 |
| qkv_proj M=64 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 20.7 | 701 | 45 | 48 | 1.00 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 22.3 | 650 | 42 | 44 | 0.93 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 22.3 | 650 | 42 | 45 | 0.93 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_128x256 | ok (7.8e-03) | 37.3 | 389 | 25 | 27 | 0.55 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_256x128 | ok (7.8e-03) | 53.6 | 270 | 17 | 18 | 0.39 |
| qkv_proj M=64 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 61.9 | 234 | 15 | 16 | 0.33 |
| qkv_proj M=64 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 55.4 | 262 | 17 | 18 | 0.37 |
| qkv_proj M=128 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 34.2 | 462 | 30 | 32 | 1.00 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 28.7 | 550 | 35 | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 28.7 | 549 | 35 | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 46.3 | 341 | 22 | 23 | 0.74 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 58.4 | 270 | 17 | 18 | 0.59 |
| qkv_proj M=128 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 43.1 | 366 | 24 | 25 | 0.79 |
| qkv_proj M=128 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 42.1 | 375 | 24 | 26 | 0.81 |
| qkv_proj M=256 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 47.8 | 385 | 25 | 26 | 1.00 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 46.5 | 396 | 25 | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 46.5 | 396 | 25 | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 62.9 | 293 | 19 | 20 | 0.76 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 72.5 | 254 | 16 | 17 | 0.66 |
| qkv_proj M=256 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 154.3 | 119 | 8 | 8 | 0.31 |
| qkv_proj M=256 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 143.1 | 129 | 8 | 9 | 0.33 |
| qkv_proj M=384 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 65.7 | 320 | 21 | 22 | 1.00 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 67.4 | 312 | 20 | 21 | 0.97 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 67.4 | 312 | 20 | 21 | 0.97 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 77.9 | 270 | 17 | 18 | 0.84 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 106.3 | 198 | 13 | 14 | 0.62 |
| qkv_proj M=384 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 138.6 | 152 | 10 | 10 | 0.47 |
| qkv_proj M=384 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 122.9 | 171 | 11 | 12 | 0.53 |
| qkv_proj M=512 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 82.2 | 288 | 19 | 20 | 1.00 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 88.2 | 268 | 17 | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 88.2 | 268 | 17 | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 94.7 | 250 | 16 | 17 | 0.87 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 113.2 | 209 | 13 | 14 | 0.73 |
| qkv_proj M=512 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 138.8 | 170 | 11 | 12 | 0.59 |
| qkv_proj M=512 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.7 | 188 | 12 | 13 | 0.65 |
| qkv_proj M=768 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 116.2 | 249 | 16 | 17 | 1.00 |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 130.8 | 221 | 14 | 15 | 0.89 |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 153.7 | 188 | 12 | 13 | 0.76 |
| qkv_proj M=768 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 143.2 | 202 | 13 | 14 | 0.81 |
| qkv_proj M=768 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 128.2 | 225 | 14 | 15 | 0.91 |
| qkv_proj M=1024 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 150.0 | 228 | 15 | 16 | 1.00 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 166.3 | 205 | 13 | 14 | 0.90 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 194.9 | 175 | 11 | 12 | 0.77 |
| qkv_proj M=1024 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 203.9 | 167 | 11 | 11 | 0.74 |
| qkv_proj M=1024 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 189.7 | 180 | 12 | 12 | 0.79 |
| qkv_proj M=2048 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 299.3 | 184 | 12 | 13 | 1.00 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 318.7 | 173 | 11 | 12 | 0.94 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 365.8 | 151 | 10 | 10 | 0.82 |
| qkv_proj M=2048 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 375.7 | 147 | 9 | 10 | 0.80 |
| qkv_proj M=2048 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 358.9 | 154 | 10 | 11 | 0.83 |
| o_proj M=1 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 862 | 55 | 59 | 1.00 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 10.9 | 804 | 52 | 55 | 0.93 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 10.9 | 804 | 52 | 55 | 0.93 |
| o_proj M=1 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 27.8 | 316 | 20 | 22 | 0.37 |
| o_proj M=1 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.5 | 333 | 21 | 23 | 0.39 |
| o_proj M=4 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 867 | 56 | 59 | 1.00 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.2 | 790 | 51 | 54 | 0.91 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.2 | 791 | 51 | 54 | 0.91 |
| o_proj M=4 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 34.1 | 260 | 17 | 18 | 0.30 |
| o_proj M=4 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.6 | 333 | 21 | 23 | 0.38 |
| o_proj M=8 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 872 | 56 | 60 | 1.00 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.4 | 779 | 50 | 53 | 0.89 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.4 | 779 | 50 | 53 | 0.89 |
| o_proj M=8 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 34.6 | 257 | 17 | 18 | 0.30 |
| o_proj M=8 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.7 | 334 | 21 | 23 | 0.38 |
| o_proj M=16 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.5 | 861 | 55 | 59 | 1.00 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.8 | 764 | 49 | 52 | 0.89 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.8 | 765 | 49 | 52 | 0.89 |
| o_proj M=16 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 35.4 | 256 | 16 | 17 | 0.30 |
| o_proj M=16 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 27.0 | 335 | 22 | 23 | 0.39 |
| o_proj M=32 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 11.6 | 806 | 52 | 55 | 1.00 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 14.9 | 626 | 40 | 43 | 0.78 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 14.8 | 627 | 40 | 43 | 0.78 |
| o_proj M=32 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 35.5 | 262 | 17 | 18 | 0.33 |
| o_proj M=32 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 29.9 | 311 | 20 | 21 | 0.39 |
| o_proj M=64 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 16.9 | 582 | 37 | 40 | 1.00 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 20.4 | 482 | 31 | 33 | 0.83 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 20.4 | 483 | 31 | 33 | 0.83 |
| o_proj M=64 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 36.7 | 268 | 17 | 18 | 0.46 |
| o_proj M=64 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 41.1 | 239 | 15 | 16 | 0.41 |
| o_proj M=64 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 39.1 | 251 | 16 | 17 | 0.43 |
| o_proj M=64 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 31.1 | 316 | 20 | 22 | 0.54 |
| o_proj M=128 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 23.8 | 457 | 29 | 31 | 1.00 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 23.6 | 461 | 30 | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 23.6 | 461 | 30 | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 51.5 | 211 | 14 | 14 | 0.46 |
| o_proj M=128 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 47.2 | 231 | 15 | 16 | 0.50 |
| o_proj M=128 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 30.1 | 362 | 23 | 25 | 0.79 |
| o_proj M=128 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.5 | 356 | 23 | 24 | 0.78 |
| o_proj M=256 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 36.6 | 354 | 23 | 24 | 1.00 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 34.3 | 379 | 24 | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 34.3 | 379 | 24 | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 56.0 | 232 | 15 | 16 | 0.65 |
| o_proj M=256 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 61.5 | 211 | 14 | 14 | 0.59 |
| o_proj M=256 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 47.6 | 273 | 18 | 19 | 0.77 |
| o_proj M=256 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 37.8 | 344 | 22 | 24 | 0.97 |
| o_proj M=384 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 48.0 | 314 | 20 | 21 | 1.00 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 48.9 | 309 | 20 | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 48.9 | 308 | 20 | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 63.2 | 239 | 15 | 16 | 0.76 |
| o_proj M=384 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 78.6 | 192 | 12 | 13 | 0.61 |
| o_proj M=384 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 150.3 | 100 | 6 | 7 | 0.32 |
| o_proj M=384 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 142.8 | 106 | 7 | 7 | 0.34 |
| o_proj M=512 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 59.2 | 290 | 19 | 20 | 1.00 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 62.7 | 274 | 18 | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 62.7 | 274 | 18 | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 71.9 | 239 | 15 | 16 | 0.82 |
| o_proj M=512 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 81.5 | 211 | 14 | 14 | 0.73 |
| o_proj M=512 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 70.8 | 242 | 16 | 17 | 0.84 |
| o_proj M=512 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 60.7 | 283 | 18 | 19 | 0.98 |
| o_proj M=768 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 81.9 | 261 | 17 | 18 | 1.00 |
| o_proj M=768 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 97.0 | 220 | 14 | 15 | 0.84 |
| o_proj M=768 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 112.6 | 190 | 12 | 13 | 0.73 |
| o_proj M=768 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 133.9 | 160 | 10 | 11 | 0.61 |
| o_proj M=768 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.1 | 171 | 11 | 12 | 0.65 |
| o_proj M=1024 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 106.4 | 240 | 15 | 16 | 1.00 |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 121.4 | 211 | 14 | 14 | 0.88 |
| o_proj M=1024 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 136.7 | 187 | 12 | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 137.2 | 186 | 12 | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 127.6 | 200 | 13 | 14 | 0.83 |
| o_proj M=2048 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 197.7 | 214 | 14 | 15 | 1.00 |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 221.4 | 191 | 12 | 13 | 0.89 |
| o_proj M=2048 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 254.8 | 166 | 11 | 11 | 0.78 |
| o_proj M=2048 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 245.6 | 172 | 11 | 12 | 0.80 |
| o_proj M=2048 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 235.7 | 180 | 12 | 12 | 0.84 |
| gate_up_proj M=1 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 45.1 | 1,364 | 88 | 93 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 45.3 | 1,360 | 87 | 93 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 45.3 | 1,360 | 87 | 93 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 321.9 | 191 | 12 | 13 | 0.14 |
| gate_up_proj M=1 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 155.1 | 397 | 26 | 27 | 0.29 |
| gate_up_proj M=4 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 45.0 | 1,373 | 88 | 94 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.5 | 1,358 | 87 | 93 | 0.99 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.4 | 1,359 | 87 | 93 | 0.99 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 344.5 | 179 | 12 | 12 | 0.13 |
| gate_up_proj M=4 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 155.9 | 396 | 25 | 27 | 0.29 |
| gate_up_proj M=8 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 45.1 | 1,375 | 88 | 94 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.4 | 1,364 | 88 | 93 | 0.99 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.4 | 1,364 | 88 | 93 | 0.99 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 345.1 | 180 | 12 | 12 | 0.13 |
| gate_up_proj M=8 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 156.4 | 396 | 25 | 27 | 0.29 |
| gate_up_proj M=16 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 45.7 | 1,369 | 88 | 94 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.5 | 1,375 | 88 | 94 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.4 | 1,376 | 88 | 94 | 1.01 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 345.9 | 181 | 12 | 12 | 0.13 |
| gate_up_proj M=16 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 158.2 | 395 | 25 | 27 | 0.29 |
| gate_up_proj M=32 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 47.8 | 1,330 | 86 | 91 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 48.4 | 1,313 | 84 | 90 | 0.99 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 48.4 | 1,312 | 84 | 90 | 0.99 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 376.9 | 169 | 11 | 12 | 0.13 |
| gate_up_proj M=32 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 192.3 | 330 | 21 | 23 | 0.25 |
| gate_up_proj M=64 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 55.0 | 1,193 | 77 | 82 | 1.00 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 55.9 | 1,175 | 76 | 80 | 0.99 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 55.9 | 1,174 | 75 | 80 | 0.98 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 98.7 | 665 | 43 | 46 | 0.56 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 197.2 | 333 | 21 | 23 | 0.28 |
| gate_up_proj M=64 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 403.6 | 163 | 10 | 11 | 0.14 |
| gate_up_proj M=64 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 198.7 | 331 | 21 | 23 | 0.28 |
| gate_up_proj M=128 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 96.4 | 724 | 47 | 50 | 1.00 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 99.4 | 703 | 45 | 48 | 0.97 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 102.2 | 683 | 44 | 47 | 0.94 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 108.0 | 647 | 42 | 44 | 0.89 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 202.3 | 345 | 22 | 24 | 0.48 |
| gate_up_proj M=128 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 406.2 | 172 | 11 | 12 | 0.24 |
| gate_up_proj M=128 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 201.2 | 347 | 22 | 24 | 0.48 |
| gate_up_proj M=256 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 178.7 | 438 | 28 | 30 | 1.00 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 193.1 | 405 | 26 | 28 | 0.93 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 194.9 | 401 | 26 | 27 | 0.92 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 190.3 | 411 | 26 | 28 | 0.94 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 243.3 | 322 | 21 | 22 | 0.73 |
| gate_up_proj M=256 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 454.0 | 172 | 11 | 12 | 0.39 |
| gate_up_proj M=256 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 263.3 | 297 | 19 | 20 | 0.68 |
| gate_up_proj M=384 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 258.4 | 335 | 22 | 23 | 1.00 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 289.4 | 299 | 19 | 20 | 0.89 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 289.6 | 299 | 19 | 20 | 0.89 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 273.3 | 317 | 20 | 22 | 0.95 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 408.7 | 212 | 14 | 15 | 0.63 |
| gate_up_proj M=384 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 436.7 | 198 | 13 | 14 | 0.59 |
| gate_up_proj M=384 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 261.0 | 332 | 21 | 23 | 0.99 |
| gate_up_proj M=512 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 343.4 | 277 | 18 | 19 | 1.00 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 383.8 | 248 | 16 | 17 | 0.89 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 384.1 | 247 | 16 | 17 | 0.89 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 364.3 | 261 | 17 | 18 | 0.94 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 445.5 | 213 | 14 | 15 | 0.77 |
| gate_up_proj M=512 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 543.3 | 175 | 11 | 12 | 0.63 |
| gate_up_proj M=512 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 365.2 | 260 | 17 | 18 | 0.94 |
| gate_up_proj M=768 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 516.0 | 217 | 14 | 15 | 1.00 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 530.1 | 211 | 14 | 14 | 0.97 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 635.0 | 176 | 11 | 12 | 0.81 |
| gate_up_proj M=768 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 662.2 | 169 | 11 | 12 | 0.78 |
| gate_up_proj M=768 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 505.0 | 221 | 14 | 15 | 1.02 |
| gate_up_proj M=1024 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 686.6 | 187 | 12 | 13 | 1.00 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 702.6 | 183 | 12 | 13 | 0.98 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 826.0 | 156 | 10 | 11 | 0.83 |
| gate_up_proj M=1024 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 797.0 | 161 | 10 | 11 | 0.86 |
| gate_up_proj M=1024 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 643.6 | 200 | 13 | 14 | 1.07 |
| gate_up_proj M=2048 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 1370.8 | 143 | 9 | 10 | 1.00 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 1415.2 | 138 | 9 | 9 | 0.97 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 1619.4 | 121 | 8 | 8 | 0.85 |
| gate_up_proj M=2048 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 1425.9 | 137 | 9 | 9 | 0.96 |
| gate_up_proj M=2048 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 1264.5 | 155 | 10 | 11 | 1.08 |
| down_proj M=1 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,262 | 81 | 86 | 1.00 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.0 | 1,138 | 73 | 78 | 0.90 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.0 | 1,138 | 73 | 78 | 0.90 |
| down_proj M=1 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 131.8 | 234 | 15 | 16 | 0.19 |
| down_proj M=1 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 80.7 | 381 | 25 | 26 | 0.30 |
| down_proj M=4 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,265 | 81 | 87 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.4 | 1,126 | 72 | 77 | 0.89 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.4 | 1,128 | 73 | 77 | 0.89 |
| down_proj M=4 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 120.1 | 257 | 17 | 18 | 0.20 |
| down_proj M=4 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 83.2 | 371 | 24 | 25 | 0.29 |
| down_proj M=8 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.5 | 1,266 | 81 | 87 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.7 | 1,120 | 72 | 77 | 0.88 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.8 | 1,118 | 72 | 77 | 0.88 |
| down_proj M=8 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 171.3 | 181 | 12 | 12 | 0.14 |
| down_proj M=8 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 97.5 | 318 | 20 | 22 | 0.25 |
| down_proj M=16 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.9 | 1,260 | 81 | 86 | 1.00 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 28.2 | 1,112 | 72 | 76 | 0.88 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 28.2 | 1,113 | 72 | 76 | 0.88 |
| down_proj M=16 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 172.8 | 181 | 12 | 12 | 0.14 |
| down_proj M=16 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 98.3 | 319 | 20 | 22 | 0.25 |
| down_proj M=32 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 26.1 | 1,223 | 79 | 84 | 1.00 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 31.9 | 1,001 | 64 | 69 | 0.82 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 31.9 | 1,001 | 64 | 69 | 0.82 |
| down_proj M=32 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 144.7 | 221 | 14 | 15 | 0.18 |
| down_proj M=32 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 88.3 | 361 | 23 | 25 | 0.30 |
| down_proj M=64 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 34.7 | 954 | 61 | 65 | 1.00 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 37.3 | 888 | 57 | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 37.3 | 888 | 57 | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_large_128x256 | ok (7.8e-03) | 65.9 | 502 | 32 | 34 | 0.53 |
| down_proj M=64 N=4096 K=14336 | cuda_large_256x128 | ok (7.8e-03) | 107.3 | 308 | 20 | 21 | 0.32 |
| down_proj M=64 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 191.7 | 173 | 11 | 12 | 0.18 |
| down_proj M=64 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 116.3 | 285 | 18 | 19 | 0.30 |
| down_proj M=128 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 60.1 | 590 | 38 | 40 | 1.00 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 56.0 | 633 | 41 | 43 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 56.0 | 633 | 41 | 43 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 79.5 | 446 | 29 | 31 | 0.76 |
| down_proj M=128 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 115.7 | 306 | 20 | 21 | 0.52 |
| down_proj M=128 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 147.2 | 241 | 15 | 16 | 0.41 |
| down_proj M=128 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 102.0 | 348 | 22 | 24 | 0.59 |
| down_proj M=256 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 98.2 | 409 | 26 | 28 | 1.00 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 99.9 | 402 | 26 | 28 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 100.3 | 400 | 26 | 27 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 117.2 | 343 | 22 | 23 | 0.84 |
| down_proj M=256 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 142.2 | 283 | 18 | 19 | 0.69 |
| down_proj M=256 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 187.3 | 214 | 14 | 15 | 0.52 |
| down_proj M=256 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 111.5 | 360 | 23 | 25 | 0.88 |
| down_proj M=384 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 140.7 | 319 | 21 | 22 | 1.00 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 145.0 | 310 | 20 | 21 | 0.97 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 147.5 | 304 | 20 | 21 | 0.95 |
| down_proj M=384 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 150.6 | 298 | 19 | 20 | 0.93 |
| down_proj M=384 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 213.9 | 210 | 13 | 14 | 0.66 |
| down_proj M=384 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 259.9 | 173 | 11 | 12 | 0.54 |
| down_proj M=384 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 179.7 | 250 | 16 | 17 | 0.78 |
| down_proj M=512 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 181.0 | 274 | 18 | 19 | 1.00 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 194.2 | 255 | 16 | 17 | 0.93 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 195.4 | 254 | 16 | 17 | 0.93 |
| down_proj M=512 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 186.6 | 266 | 17 | 18 | 0.97 |
| down_proj M=512 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 222.8 | 223 | 14 | 15 | 0.81 |
| down_proj M=512 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 262.4 | 189 | 12 | 13 | 0.69 |
| down_proj M=512 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 184.8 | 268 | 17 | 18 | 0.98 |
| down_proj M=768 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 262.5 | 225 | 14 | 15 | 1.00 |
| down_proj M=768 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 267.9 | 220 | 14 | 15 | 0.98 |
| down_proj M=768 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 322.8 | 183 | 12 | 13 | 0.81 |
| down_proj M=768 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 358.5 | 165 | 11 | 11 | 0.73 |
| down_proj M=768 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 282.4 | 209 | 13 | 14 | 0.93 |
| down_proj M=1024 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 340.4 | 201 | 13 | 14 | 1.00 |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 351.8 | 195 | 13 | 13 | 0.97 |
| down_proj M=1024 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 414.9 | 165 | 11 | 11 | 0.82 |
| down_proj M=1024 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 478.0 | 143 | 9 | 10 | 0.71 |
| down_proj M=1024 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 410.0 | 167 | 11 | 11 | 0.83 |
| down_proj M=2048 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 673.9 | 158 | 10 | 11 | 1.00 |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 710.1 | 150 | 10 | 10 | 0.95 |
| down_proj M=2048 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 825.4 | 129 | 8 | 9 | 0.82 |
| down_proj M=2048 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 721.9 | 147 | 9 | 10 | 0.93 |
| down_proj M=2048 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 660.3 | 161 | 10 | 11 | 1.02 |


## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| vllmw4_b1 | 4.71 | 4.46 | 0.25 | 399 | 15 | other 67%, gemm 16%, attention 11%, norm 3% |
| vllmw4_b16 | 6.25 | 5.99 | 0.27 | 463 | 15 | other 52%, attention 29%, gemm 12%, elementwise/copy 4% |
| vllmw4_b64 | 12.15 | 11.89 | 0.27 | 461 | 15 | attention 54%, other 35%, gemm 7%, elementwise/copy 2% |


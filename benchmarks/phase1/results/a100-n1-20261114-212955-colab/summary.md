# Phase 1 results: run a100-n1-20261114-212955-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| install_nsys | ok | 0 |
| download_model | ok | 72 |
| install_vllm | ok | 84 |
| cuda129 | ok | 44 |
| tests | ok | 1023 |
| kbench | ok | 216 |
| e2e | **1** | 973 |
| environment | ok | 3 |

## Environment

```
run_id: a100-n1-20261114-212955-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA A100-SXM4-40GB, 580.82.07, 40960 MiB, 1410 MHz, 1215 MHz, 400.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## Tests

```
1409 passed, 1 warning in 1020.51s (0:17:00)
```

## Kernels (kbench)

Peak 1,555 GB/s HBM and 312 TFLOPs bf16; measured copy 1,381 GB/s. Time per call from CUDA-graph replay, inputs rotated past L2. x base: speed relative to the first impl.

### w4a16_linear

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| qkv_proj M=1 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 19.2 | 687 | 44 | 50 | 1.00 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 16.2 | 815 | 52 | 59 | 1.19 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 16.2 | 816 | 52 | 59 | 1.19 |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 85.4 | 155 | 10 | 11 | 0.22 |
| qkv_proj M=1 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 41.0 | 322 | 21 | 23 | 0.47 |
| qkv_proj M=4 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 16.3 | 815 | 52 | 59 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 16.3 | 816 | 52 | 59 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 16.3 | 816 | 52 | 59 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 86.8 | 153 | 10 | 11 | 0.19 |
| qkv_proj M=4 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 41.0 | 323 | 21 | 23 | 0.40 |
| qkv_proj M=8 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 16.3 | 818 | 53 | 59 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 16.2 | 822 | 53 | 60 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 16.3 | 818 | 53 | 59 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 86.8 | 154 | 10 | 11 | 0.19 |
| qkv_proj M=8 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 41.2 | 323 | 21 | 23 | 0.40 |
| qkv_proj M=16 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 17.8 | 760 | 49 | 55 | 1.00 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 16.2 | 835 | 54 | 60 | 1.10 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 16.2 | 833 | 54 | 60 | 1.10 |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 87.8 | 154 | 10 | 11 | 0.20 |
| qkv_proj M=16 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 41.5 | 325 | 21 | 24 | 0.43 |
| qkv_proj M=32 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 21.3 | 650 | 42 | 47 | 1.00 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 19.9 | 695 | 45 | 50 | 1.07 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 19.9 | 697 | 45 | 50 | 1.07 |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 88.0 | 157 | 10 | 11 | 0.24 |
| qkv_proj M=32 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 42.3 | 327 | 21 | 24 | 0.50 |
| qkv_proj M=64 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 35.9 | 404 | 26 | 29 | 1.00 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 32.8 | 442 | 28 | 32 | 1.09 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 32.7 | 443 | 29 | 32 | 1.10 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 66.1 | 219 | 14 | 16 | 0.54 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 80.3 | 180 | 12 | 13 | 0.45 |
| qkv_proj M=64 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 89.2 | 162 | 10 | 12 | 0.40 |
| qkv_proj M=64 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 42.9 | 337 | 22 | 24 | 0.84 |
| qkv_proj M=128 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 50.2 | 315 | 20 | 23 | 1.00 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 47.6 | 332 | 21 | 24 | 1.05 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 47.6 | 332 | 21 | 24 | 1.05 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 86.4 | 183 | 12 | 13 | 0.58 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 89.9 | 176 | 11 | 13 | 0.56 |
| qkv_proj M=128 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 103.1 | 153 | 10 | 11 | 0.49 |
| qkv_proj M=128 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 56.3 | 280 | 18 | 20 | 0.89 |
| qkv_proj M=256 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 78.9 | 234 | 15 | 17 | 1.00 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 76.2 | 242 | 16 | 18 | 1.04 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 76.2 | 242 | 16 | 18 | 1.04 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 112.3 | 164 | 11 | 12 | 0.70 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 108.5 | 170 | 11 | 12 | 0.73 |
| qkv_proj M=256 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 107.6 | 171 | 11 | 12 | 0.73 |
| qkv_proj M=256 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 61.7 | 299 | 19 | 22 | 1.28 |
| qkv_proj M=384 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 113.1 | 186 | 12 | 13 | 1.00 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 107.4 | 196 | 13 | 14 | 1.05 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 107.5 | 196 | 13 | 14 | 1.05 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 147.1 | 143 | 9 | 10 | 0.77 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 172.6 | 122 | 8 | 9 | 0.65 |
| qkv_proj M=384 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 139.2 | 151 | 10 | 11 | 0.81 |
| qkv_proj M=384 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 98.5 | 214 | 14 | 15 | 1.15 |
| qkv_proj M=512 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 142.4 | 166 | 11 | 12 | 1.00 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 143.2 | 165 | 11 | 12 | 0.99 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 143.2 | 165 | 11 | 12 | 0.99 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 181.4 | 130 | 8 | 9 | 0.79 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 176.7 | 134 | 9 | 10 | 0.81 |
| qkv_proj M=512 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 151.2 | 156 | 10 | 11 | 0.94 |
| qkv_proj M=512 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 111.4 | 212 | 14 | 15 | 1.28 |
| qkv_proj M=768 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 207.4 | 139 | 9 | 10 | 1.00 |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 249.1 | 116 | 7 | 8 | 0.83 |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 240.9 | 120 | 8 | 9 | 0.86 |
| qkv_proj M=768 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 244.8 | 118 | 8 | 9 | 0.85 |
| qkv_proj M=768 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 206.1 | 140 | 9 | 10 | 1.01 |
| qkv_proj M=1024 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 272.7 | 125 | 8 | 9 | 1.00 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 323.5 | 106 | 7 | 8 | 0.84 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 305.8 | 112 | 7 | 8 | 0.89 |
| qkv_proj M=1024 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 259.3 | 132 | 8 | 10 | 1.05 |
| qkv_proj M=1024 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 218.4 | 156 | 10 | 11 | 1.25 |
| qkv_proj M=2048 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 546.9 | 101 | 6 | 7 | 1.00 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 610.3 | 90 | 6 | 7 | 0.90 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 579.9 | 95 | 6 | 7 | 0.94 |
| qkv_proj M=2048 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 474.7 | 116 | 7 | 8 | 1.15 |
| qkv_proj M=2048 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 438.2 | 126 | 8 | 9 | 1.25 |
| o_proj M=1 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.5 | 607 | 39 | 44 | 1.00 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 14.8 | 595 | 38 | 43 | 0.98 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.8 | 595 | 38 | 43 | 0.98 |
| o_proj M=1 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 52.8 | 167 | 11 | 12 | 0.27 |
| o_proj M=1 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 28.6 | 307 | 20 | 22 | 0.51 |
| o_proj M=4 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 604 | 39 | 44 | 1.00 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 14.8 | 597 | 38 | 43 | 0.99 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.8 | 596 | 38 | 43 | 0.99 |
| o_proj M=4 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 52.9 | 167 | 11 | 12 | 0.28 |
| o_proj M=4 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 28.8 | 307 | 20 | 22 | 0.51 |
| o_proj M=8 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.6 | 608 | 39 | 44 | 1.00 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 14.9 | 599 | 39 | 43 | 0.98 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.9 | 597 | 38 | 43 | 0.98 |
| o_proj M=8 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 53.3 | 167 | 11 | 12 | 0.27 |
| o_proj M=8 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 28.9 | 309 | 20 | 22 | 0.51 |
| o_proj M=16 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 16.0 | 564 | 36 | 41 | 1.00 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 15.2 | 597 | 38 | 43 | 1.06 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 15.1 | 598 | 38 | 43 | 1.06 |
| o_proj M=16 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 53.0 | 171 | 11 | 12 | 0.30 |
| o_proj M=16 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 29.0 | 312 | 20 | 23 | 0.55 |
| o_proj M=32 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 17.1 | 545 | 35 | 39 | 1.00 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 18.7 | 498 | 32 | 36 | 0.91 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 18.7 | 498 | 32 | 36 | 0.91 |
| o_proj M=32 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 53.2 | 175 | 11 | 13 | 0.32 |
| o_proj M=32 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 29.4 | 316 | 20 | 23 | 0.58 |
| o_proj M=64 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 28.3 | 348 | 22 | 25 | 1.00 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 27.8 | 353 | 23 | 26 | 1.01 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 27.9 | 353 | 23 | 26 | 1.01 |
| o_proj M=64 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 53.4 | 184 | 12 | 13 | 0.53 |
| o_proj M=64 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 61.3 | 160 | 10 | 12 | 0.46 |
| o_proj M=64 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 54.8 | 179 | 12 | 13 | 0.52 |
| o_proj M=64 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.0 | 327 | 21 | 24 | 0.94 |
| o_proj M=128 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 41.8 | 261 | 17 | 19 | 1.00 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 37.0 | 294 | 19 | 21 | 1.13 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 37.0 | 294 | 19 | 21 | 1.13 |
| o_proj M=128 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 71.3 | 152 | 10 | 11 | 0.59 |
| o_proj M=128 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 69.9 | 156 | 10 | 11 | 0.60 |
| o_proj M=128 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 65.1 | 167 | 11 | 12 | 0.64 |
| o_proj M=128 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 41.4 | 263 | 17 | 19 | 1.01 |
| o_proj M=256 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 56.6 | 229 | 15 | 17 | 1.00 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 56.9 | 228 | 15 | 17 | 0.99 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 56.8 | 228 | 15 | 17 | 1.00 |
| o_proj M=256 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 90.1 | 144 | 9 | 10 | 0.63 |
| o_proj M=256 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 87.7 | 148 | 10 | 11 | 0.65 |
| o_proj M=256 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 78.4 | 165 | 11 | 12 | 0.72 |
| o_proj M=256 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 54.3 | 239 | 15 | 17 | 1.04 |
| o_proj M=384 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 79.0 | 191 | 12 | 14 | 1.00 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 76.2 | 198 | 13 | 14 | 1.04 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 75.7 | 199 | 13 | 14 | 1.04 |
| o_proj M=384 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 111.7 | 135 | 9 | 10 | 0.71 |
| o_proj M=384 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 128.0 | 118 | 8 | 9 | 0.62 |
| o_proj M=384 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 81.7 | 185 | 12 | 13 | 0.97 |
| o_proj M=384 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 59.7 | 253 | 16 | 18 | 1.32 |
| o_proj M=512 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 102.2 | 168 | 11 | 12 | 1.00 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 98.9 | 174 | 11 | 13 | 1.03 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 99.0 | 173 | 11 | 13 | 1.03 |
| o_proj M=512 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 135.5 | 127 | 8 | 9 | 0.75 |
| o_proj M=512 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 131.0 | 131 | 8 | 9 | 0.78 |
| o_proj M=512 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 116.7 | 147 | 9 | 11 | 0.88 |
| o_proj M=512 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 92.9 | 185 | 12 | 13 | 1.10 |
| o_proj M=768 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 142.2 | 150 | 10 | 11 | 1.00 |
| o_proj M=768 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 181.1 | 118 | 8 | 9 | 0.79 |
| o_proj M=768 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 176.0 | 121 | 8 | 9 | 0.81 |
| o_proj M=768 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 134.4 | 159 | 10 | 12 | 1.06 |
| o_proj M=768 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 111.3 | 192 | 12 | 14 | 1.28 |
| o_proj M=1024 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 188.0 | 136 | 9 | 10 | 1.00 |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 232.4 | 110 | 7 | 8 | 0.81 |
| o_proj M=1024 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 218.5 | 117 | 8 | 8 | 0.86 |
| o_proj M=1024 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 226.9 | 113 | 7 | 8 | 0.83 |
| o_proj M=1024 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 203.5 | 126 | 8 | 9 | 0.92 |
| o_proj M=2048 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 359.2 | 118 | 8 | 9 | 1.00 |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 440.7 | 96 | 6 | 7 | 0.82 |
| o_proj M=2048 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 405.2 | 104 | 7 | 8 | 0.89 |
| o_proj M=2048 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 341.7 | 124 | 8 | 9 | 1.05 |
| o_proj M=2048 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 318.1 | 133 | 9 | 10 | 1.13 |
| gate_up_proj M=1 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 55.0 | 1,120 | 72 | 81 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 52.6 | 1,170 | 75 | 85 | 1.04 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 52.4 | 1,174 | 75 | 85 | 1.05 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 423.5 | 145 | 9 | 11 | 0.13 |
| gate_up_proj M=1 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 177.8 | 346 | 22 | 25 | 0.31 |
| gate_up_proj M=4 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 55.1 | 1,120 | 72 | 81 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 53.5 | 1,154 | 74 | 84 | 1.03 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 53.6 | 1,152 | 74 | 83 | 1.03 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 423.5 | 146 | 9 | 11 | 0.13 |
| gate_up_proj M=4 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 180.2 | 343 | 22 | 25 | 0.31 |
| gate_up_proj M=8 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 55.5 | 1,117 | 72 | 81 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 54.4 | 1,140 | 73 | 83 | 1.02 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 54.5 | 1,138 | 73 | 82 | 1.02 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 424.6 | 146 | 9 | 11 | 0.13 |
| gate_up_proj M=8 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 181.2 | 342 | 22 | 25 | 0.31 |
| gate_up_proj M=16 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 59.3 | 1,054 | 68 | 76 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 55.6 | 1,125 | 72 | 81 | 1.07 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 55.7 | 1,123 | 72 | 81 | 1.07 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 426.5 | 147 | 9 | 11 | 0.14 |
| gate_up_proj M=16 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 183.0 | 342 | 22 | 25 | 0.32 |
| gate_up_proj M=32 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 61.6 | 1,032 | 66 | 75 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 62.1 | 1,024 | 66 | 74 | 0.99 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 62.5 | 1,017 | 65 | 74 | 0.99 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 458.1 | 139 | 9 | 10 | 0.13 |
| gate_up_proj M=32 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 213.6 | 298 | 19 | 22 | 0.29 |
| gate_up_proj M=64 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 92.4 | 711 | 46 | 52 | 1.00 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 90.6 | 725 | 47 | 52 | 1.02 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 90.7 | 724 | 47 | 52 | 1.02 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 182.6 | 360 | 23 | 26 | 0.51 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 296.0 | 222 | 14 | 16 | 0.31 |
| gate_up_proj M=64 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 506.1 | 130 | 8 | 9 | 0.18 |
| gate_up_proj M=64 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 265.2 | 248 | 16 | 18 | 0.35 |
| gate_up_proj M=128 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 174.3 | 401 | 26 | 29 | 1.00 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 166.1 | 421 | 27 | 30 | 1.05 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 166.1 | 421 | 27 | 30 | 1.05 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 203.3 | 344 | 22 | 25 | 0.86 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 310.6 | 225 | 14 | 16 | 0.56 |
| gate_up_proj M=128 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 512.5 | 136 | 9 | 10 | 0.34 |
| gate_up_proj M=128 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 270.6 | 258 | 17 | 19 | 0.64 |
| gate_up_proj M=256 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 334.2 | 234 | 15 | 17 | 1.00 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 313.0 | 250 | 16 | 18 | 1.07 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 313.2 | 250 | 16 | 18 | 1.07 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 362.7 | 216 | 14 | 16 | 0.92 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 349.8 | 224 | 14 | 16 | 0.96 |
| gate_up_proj M=256 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 556.7 | 141 | 9 | 10 | 0.60 |
| gate_up_proj M=256 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 326.0 | 240 | 15 | 17 | 1.03 |
| gate_up_proj M=384 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 495.6 | 175 | 11 | 13 | 1.00 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 460.2 | 188 | 12 | 14 | 1.08 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 460.3 | 188 | 12 | 14 | 1.08 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 513.5 | 169 | 11 | 12 | 0.97 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 636.4 | 136 | 9 | 10 | 0.78 |
| gate_up_proj M=384 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 650.2 | 133 | 9 | 10 | 0.76 |
| gate_up_proj M=384 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 433.4 | 200 | 13 | 14 | 1.14 |
| gate_up_proj M=512 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 658.0 | 144 | 9 | 10 | 1.00 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 622.0 | 153 | 10 | 11 | 1.06 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 622.0 | 153 | 10 | 11 | 1.06 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 671.6 | 142 | 9 | 10 | 0.98 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 655.6 | 145 | 9 | 10 | 1.00 |
| gate_up_proj M=512 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 760.5 | 125 | 8 | 9 | 0.87 |
| gate_up_proj M=512 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 545.8 | 174 | 11 | 13 | 1.21 |
| gate_up_proj M=768 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 979.1 | 114 | 7 | 8 | 1.00 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 980.7 | 114 | 7 | 8 | 1.00 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 962.8 | 116 | 7 | 8 | 1.02 |
| gate_up_proj M=768 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 996.8 | 112 | 7 | 8 | 0.98 |
| gate_up_proj M=768 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 794.0 | 141 | 9 | 10 | 1.23 |
| gate_up_proj M=1024 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 1293.9 | 99 | 6 | 7 | 1.00 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 1335.2 | 96 | 6 | 7 | 0.97 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 1269.3 | 101 | 7 | 7 | 1.02 |
| gate_up_proj M=1024 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 1206.3 | 107 | 7 | 8 | 1.07 |
| gate_up_proj M=1024 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 1003.1 | 128 | 8 | 9 | 1.29 |
| gate_up_proj M=2048 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 2613.2 | 75 | 5 | 5 | 1.00 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 2804.8 | 70 | 4 | 5 | 0.93 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 2567.9 | 76 | 5 | 6 | 1.02 |
| gate_up_proj M=2048 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 2124.9 | 92 | 6 | 7 | 1.23 |
| gate_up_proj M=2048 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 1915.4 | 102 | 7 | 7 | 1.36 |
| down_proj M=1 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 30.1 | 1,022 | 66 | 74 | 1.00 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 30.6 | 1,005 | 65 | 73 | 0.98 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 30.6 | 1,005 | 65 | 73 | 0.98 |
| down_proj M=1 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 213.4 | 144 | 9 | 10 | 0.14 |
| down_proj M=1 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 91.8 | 335 | 22 | 24 | 0.33 |
| down_proj M=4 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 30.2 | 1,024 | 66 | 74 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 31.0 | 996 | 64 | 72 | 0.97 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 31.0 | 996 | 64 | 72 | 0.97 |
| down_proj M=4 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 213.9 | 144 | 9 | 10 | 0.14 |
| down_proj M=4 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 92.0 | 336 | 22 | 24 | 0.33 |
| down_proj M=8 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 30.3 | 1,025 | 66 | 74 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 31.4 | 988 | 64 | 72 | 0.96 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 31.4 | 987 | 63 | 72 | 0.96 |
| down_proj M=8 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 214.1 | 145 | 9 | 11 | 0.14 |
| down_proj M=8 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 92.2 | 336 | 22 | 24 | 0.33 |
| down_proj M=16 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 32.5 | 965 | 62 | 70 | 1.00 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 32.1 | 975 | 63 | 71 | 1.01 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 32.3 | 971 | 62 | 70 | 1.01 |
| down_proj M=16 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 214.9 | 146 | 9 | 11 | 0.15 |
| down_proj M=16 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 92.8 | 337 | 22 | 24 | 0.35 |
| down_proj M=32 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 37.5 | 851 | 55 | 62 | 1.00 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 37.3 | 855 | 55 | 62 | 1.00 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 37.1 | 860 | 55 | 62 | 1.01 |
| down_proj M=32 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 220.9 | 145 | 9 | 10 | 0.17 |
| down_proj M=32 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 100.6 | 317 | 20 | 23 | 0.37 |
| down_proj M=64 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 65.3 | 507 | 33 | 37 | 1.00 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 56.6 | 584 | 38 | 42 | 1.15 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 56.6 | 584 | 38 | 42 | 1.15 |
| down_proj M=64 N=4096 K=14336 | cuda_large_128x256 | ok (7.8e-03) | 108.3 | 306 | 20 | 22 | 0.60 |
| down_proj M=64 N=4096 K=14336 | cuda_large_256x128 | ok (7.8e-03) | 161.0 | 206 | 13 | 15 | 0.41 |
| down_proj M=64 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 219.6 | 151 | 10 | 11 | 0.30 |
| down_proj M=64 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 99.4 | 333 | 21 | 24 | 0.66 |
| down_proj M=128 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 97.1 | 365 | 23 | 26 | 1.00 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 92.3 | 384 | 25 | 28 | 1.05 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 92.3 | 384 | 25 | 28 | 1.05 |
| down_proj M=128 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 130.3 | 272 | 17 | 20 | 0.75 |
| down_proj M=128 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 171.8 | 206 | 13 | 15 | 0.57 |
| down_proj M=128 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 230.6 | 154 | 10 | 11 | 0.42 |
| down_proj M=128 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 111.2 | 319 | 21 | 23 | 0.87 |
| down_proj M=256 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 171.3 | 234 | 15 | 17 | 1.00 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 160.0 | 251 | 16 | 18 | 1.07 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 160.1 | 251 | 16 | 18 | 1.07 |
| down_proj M=256 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 199.6 | 201 | 13 | 15 | 0.86 |
| down_proj M=256 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 193.6 | 208 | 13 | 15 | 0.89 |
| down_proj M=256 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 260.0 | 155 | 10 | 11 | 0.66 |
| down_proj M=256 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 149.2 | 269 | 17 | 20 | 1.15 |
| down_proj M=384 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 244.8 | 183 | 12 | 13 | 1.00 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 230.9 | 194 | 13 | 14 | 1.06 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 230.4 | 195 | 13 | 14 | 1.06 |
| down_proj M=384 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 271.5 | 165 | 11 | 12 | 0.90 |
| down_proj M=384 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 327.8 | 137 | 9 | 10 | 0.75 |
| down_proj M=384 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 306.5 | 146 | 9 | 11 | 0.80 |
| down_proj M=384 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 203.0 | 221 | 14 | 16 | 1.21 |
| down_proj M=512 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 326.3 | 152 | 10 | 11 | 1.00 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 312.9 | 159 | 10 | 11 | 1.04 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 312.9 | 159 | 10 | 11 | 1.04 |
| down_proj M=512 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 350.0 | 142 | 9 | 10 | 0.93 |
| down_proj M=512 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 339.2 | 146 | 9 | 11 | 0.96 |
| down_proj M=512 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 374.8 | 132 | 9 | 10 | 0.87 |
| down_proj M=512 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 272.5 | 182 | 12 | 13 | 1.20 |
| down_proj M=768 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 467.7 | 126 | 8 | 9 | 1.00 |
| down_proj M=768 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 508.0 | 116 | 7 | 8 | 0.92 |
| down_proj M=768 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 500.7 | 118 | 8 | 9 | 0.93 |
| down_proj M=768 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 474.4 | 124 | 8 | 9 | 0.99 |
| down_proj M=768 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 374.8 | 158 | 10 | 11 | 1.25 |
| down_proj M=1024 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 612.6 | 112 | 7 | 8 | 1.00 |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 690.6 | 99 | 6 | 7 | 0.89 |
| down_proj M=1024 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 675.1 | 101 | 7 | 7 | 0.91 |
| down_proj M=1024 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 618.0 | 111 | 7 | 8 | 0.99 |
| down_proj M=1024 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 519.7 | 132 | 8 | 10 | 1.18 |
| down_proj M=2048 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 1215.8 | 87 | 6 | 6 | 1.00 |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 1406.3 | 76 | 5 | 5 | 0.86 |
| down_proj M=2048 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 1430.7 | 74 | 5 | 5 | 0.85 |
| down_proj M=2048 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 1075.8 | 99 | 6 | 7 | 1.13 |
| down_proj M=2048 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 979.0 | 109 | 7 | 8 | 1.24 |


## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_graph | paged | 1 | 128 | 256 | 5.42 | 184 | awq_marlin | 5.54 | 180 | 0.98x |
| awq_graph | paged | 16 | 1024 | 256 | 7.60 | 2,104 | awq_marlin | 7.86 | 2,037 | 0.97x |
| awq_graph | paged | 64 | 1024 | 256 | 16.37 | 3,910 | awq_marlin | 16.23 | 3,943 | 1.01x |
| awq_graph | paged | 128 | 1024 | 256 | 29.72 | 4,307 | awq_marlin | 27.48 | 4,658 | 1.08x |
| awq_graph | paged | 256 | 512 | 256 | 42.08 | 6,083 | awq_marlin | 39.13 | 6,543 | 1.08x |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_graph_b1 | 5.94 | 5.16 | 0.77 | 332 | 2 | gemm 84%, attention 8%, norm 4%, rope 2% |
| nano_awq_graph_b16 | 7.93 | 7.00 | 0.93 | 332 | 2 | gemm 65%, attention 29%, norm 3%, rope 1% |
| nano_awq_graph_b64 | 16.22 | 14.70 | 1.53 | 300 | 2 | gemm 50%, attention 47%, norm 1%, activation 1% |
| vllmw4_b1 | 5.67 | 5.59 | 0.08 | 365 | 15 | other 68%, gemm 13%, attention 11%, norm 4% |
| vllmw4_b16 | 7.81 | 7.74 | 0.07 | 428 | 15 | other 52%, attention 29%, gemm 10%, elementwise/copy 4% |
| vllmw4_b64 | 15.82 | 15.74 | 0.08 | 429 | 15 | other 45%, attention 44%, gemm 5%, elementwise/copy 3% |


# Phase 1 results: run g4-s1b-20261115-040316-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| kbench | ok | 411 |
| tune | ok | 490 |
| trace | ok | 10 |
| golden | ok | 2 |
| e2e | ok | 875 |
| environment | ok | 2 |

## Environment

```
run_id: g4-s1b-20261115-040316-colab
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
| qkv_proj M=1 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.7 | 900 | - | 62 | 1.00 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 13.8 | 956 | - | 65 | 1.06 |
| qkv_proj M=1 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 13.8 | 955 | - | 65 | 1.06 |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=1 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 37.6 | 351 | - | 24 | 0.39 |
| qkv_proj M=1 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 39.6 | 333 | - | 23 | 0.37 |
| qkv_proj M=4 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.7 | 904 | - | 62 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.1 | 943 | - | 65 | 1.04 |
| qkv_proj M=4 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.1 | 942 | - | 65 | 1.04 |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=4 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 40.7 | 326 | - | 22 | 0.36 |
| qkv_proj M=4 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.6 | 362 | - | 25 | 0.40 |
| qkv_proj M=8 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.7 | 907 | - | 62 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.2 | 938 | - | 64 | 1.03 |
| qkv_proj M=8 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.2 | 938 | - | 64 | 1.03 |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=8 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 41.4 | 323 | - | 22 | 0.36 |
| qkv_proj M=8 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 36.9 | 362 | - | 25 | 0.40 |
| qkv_proj M=16 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 15.4 | 879 | - | 60 | 1.00 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 14.6 | 923 | - | 63 | 1.05 |
| qkv_proj M=16 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 14.6 | 922 | - | 63 | 1.05 |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=16 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 42.5 | 318 | - | 22 | 0.36 |
| qkv_proj M=16 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 39.5 | 342 | - | 23 | 0.39 |
| qkv_proj M=32 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 14.4 | 961 | - | 66 | 1.00 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 17.8 | 778 | - | 53 | 0.81 |
| qkv_proj M=32 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 17.9 | 774 | - | 53 | 0.81 |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| qkv_proj M=32 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 42.9 | 323 | - | 22 | 0.34 |
| qkv_proj M=32 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 48.6 | 284 | - | 19 | 0.30 |
| qkv_proj M=64 N=6144 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 20.9 | 694 | - | 48 | 1.00 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled | ok (7.8e-03) | 22.5 | 644 | - | 44 | 0.93 |
| qkv_proj M=64 N=6144 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 22.3 | 650 | - | 45 | 0.94 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_128x256 | ok (7.8e-03) | 37.5 | 386 | - | 26 | 0.56 |
| qkv_proj M=64 N=6144 K=4096 | cuda_large_256x128 | ok (7.8e-03) | 53.6 | 270 | - | 18 | 0.39 |
| qkv_proj M=64 N=6144 K=4096 | dequant_cublas | ok (7.8e-03) | 64.1 | 226 | - | 15 | 0.33 |
| qkv_proj M=64 N=6144 K=4096 | cublas_bf16 | ok (7.8e-03) | 56.9 | 255 | - | 17 | 0.37 |
| qkv_proj M=128 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 34.3 | 460 | - | 32 | 1.00 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 28.8 | 549 | - | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 28.8 | 549 | - | 38 | 1.19 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 46.6 | 339 | - | 23 | 0.74 |
| qkv_proj M=128 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 58.6 | 270 | - | 18 | 0.59 |
| qkv_proj M=128 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 42.4 | 372 | - | 25 | 0.81 |
| qkv_proj M=128 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 42.2 | 374 | - | 26 | 0.81 |
| qkv_proj M=256 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 48.0 | 383 | - | 26 | 1.00 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 46.5 | 396 | - | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 46.5 | 396 | - | 27 | 1.03 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 63.0 | 292 | - | 20 | 0.76 |
| qkv_proj M=256 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 72.7 | 253 | - | 17 | 0.66 |
| qkv_proj M=256 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 154.9 | 119 | - | 8 | 0.31 |
| qkv_proj M=256 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 143.5 | 128 | - | 9 | 0.33 |
| qkv_proj M=384 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 65.7 | 320 | - | 22 | 1.00 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 67.6 | 311 | - | 21 | 0.97 |
| qkv_proj M=384 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 67.6 | 311 | - | 21 | 0.97 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 78.0 | 270 | - | 18 | 0.84 |
| qkv_proj M=384 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 106.6 | 197 | - | 14 | 0.62 |
| qkv_proj M=384 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 139.7 | 151 | - | 10 | 0.47 |
| qkv_proj M=384 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 123.3 | 171 | - | 12 | 0.53 |
| qkv_proj M=512 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 82.2 | 288 | - | 20 | 1.00 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled | ok (1.6e-02) | 88.5 | 267 | - | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 88.5 | 267 | - | 18 | 0.93 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 94.7 | 250 | - | 17 | 0.87 |
| qkv_proj M=512 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 113.3 | 209 | - | 14 | 0.73 |
| qkv_proj M=512 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 139.4 | 170 | - | 12 | 0.59 |
| qkv_proj M=512 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.9 | 188 | - | 13 | 0.65 |
| qkv_proj M=768 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 116.3 | 249 | - | 17 | 1.00 |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 131.5 | 220 | - | 15 | 0.88 |
| qkv_proj M=768 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 154.0 | 188 | - | 13 | 0.76 |
| qkv_proj M=768 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 142.9 | 202 | - | 14 | 0.81 |
| qkv_proj M=768 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 131.2 | 220 | - | 15 | 0.89 |
| qkv_proj M=1024 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 149.6 | 228 | - | 16 | 1.00 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 166.3 | 205 | - | 14 | 0.90 |
| qkv_proj M=1024 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 194.9 | 175 | - | 12 | 0.77 |
| qkv_proj M=1024 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 204.2 | 167 | - | 11 | 0.73 |
| qkv_proj M=1024 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 190.1 | 180 | - | 12 | 0.79 |
| qkv_proj M=2048 N=6144 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 299.0 | 184 | - | 13 | 1.00 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 318.0 | 173 | - | 12 | 0.94 |
| qkv_proj M=2048 N=6144 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 365.9 | 151 | - | 10 | 0.82 |
| qkv_proj M=2048 N=6144 K=4096 | dequant_cublas | ok (1.6e-02) | 376.2 | 147 | - | 10 | 0.79 |
| qkv_proj M=2048 N=6144 K=4096 | cublas_bf16 | ok (1.6e-02) | 359.4 | 153 | - | 10 | 0.83 |
| o_proj M=1 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 861 | - | 59 | 1.00 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 10.9 | 805 | - | 55 | 0.93 |
| o_proj M=1 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 10.9 | 805 | - | 55 | 0.94 |
| o_proj M=1 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 27.6 | 318 | - | 22 | 0.37 |
| o_proj M=1 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.6 | 331 | - | 23 | 0.38 |
| o_proj M=4 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 866 | - | 59 | 1.00 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.2 | 791 | - | 54 | 0.91 |
| o_proj M=4 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.2 | 790 | - | 54 | 0.91 |
| o_proj M=4 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=4 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 33.8 | 262 | - | 18 | 0.30 |
| o_proj M=4 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.6 | 333 | - | 23 | 0.38 |
| o_proj M=8 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.2 | 870 | - | 60 | 1.00 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.4 | 781 | - | 53 | 0.90 |
| o_proj M=8 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.4 | 781 | - | 53 | 0.90 |
| o_proj M=8 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=8 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 34.4 | 259 | - | 18 | 0.30 |
| o_proj M=8 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.7 | 334 | - | 23 | 0.38 |
| o_proj M=16 N=4096 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 10.5 | 860 | - | 59 | 1.00 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled | ok (7.8e-03) | 11.9 | 762 | - | 52 | 0.89 |
| o_proj M=16 N=4096 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 11.9 | 763 | - | 52 | 0.89 |
| o_proj M=16 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=16 N=4096 K=4096 | dequant_cublas | ok (7.8e-03) | 35.1 | 258 | - | 18 | 0.30 |
| o_proj M=16 N=4096 K=4096 | cublas_bf16 | ok (7.8e-03) | 26.9 | 336 | - | 23 | 0.39 |
| o_proj M=32 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 11.6 | 804 | - | 55 | 1.00 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 14.9 | 626 | - | 43 | 0.78 |
| o_proj M=32 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 14.9 | 626 | - | 43 | 0.78 |
| o_proj M=32 N=4096 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| o_proj M=32 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 35.4 | 263 | - | 18 | 0.33 |
| o_proj M=32 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.6 | 304 | - | 21 | 0.38 |
| o_proj M=64 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 16.9 | 582 | - | 40 | 1.00 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 20.4 | 482 | - | 33 | 0.83 |
| o_proj M=64 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 20.4 | 482 | - | 33 | 0.83 |
| o_proj M=64 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 36.8 | 267 | - | 18 | 0.46 |
| o_proj M=64 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 41.1 | 239 | - | 16 | 0.41 |
| o_proj M=64 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 38.8 | 253 | - | 17 | 0.44 |
| o_proj M=64 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 31.0 | 318 | - | 22 | 0.55 |
| o_proj M=128 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 23.8 | 456 | - | 31 | 1.00 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 23.6 | 461 | - | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 23.6 | 461 | - | 32 | 1.01 |
| o_proj M=128 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 51.9 | 210 | - | 14 | 0.46 |
| o_proj M=128 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 47.2 | 230 | - | 16 | 0.50 |
| o_proj M=128 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 30.0 | 363 | - | 25 | 0.80 |
| o_proj M=128 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 30.6 | 356 | - | 24 | 0.78 |
| o_proj M=256 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 36.7 | 354 | - | 24 | 1.00 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 34.3 | 378 | - | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 34.3 | 378 | - | 26 | 1.07 |
| o_proj M=256 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 56.2 | 231 | - | 16 | 0.65 |
| o_proj M=256 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 61.7 | 210 | - | 14 | 0.59 |
| o_proj M=256 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 47.6 | 273 | - | 19 | 0.77 |
| o_proj M=256 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 37.8 | 343 | - | 23 | 0.97 |
| o_proj M=384 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 48.2 | 313 | - | 21 | 1.00 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 49.2 | 306 | - | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 49.2 | 306 | - | 21 | 0.98 |
| o_proj M=384 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 63.2 | 239 | - | 16 | 0.76 |
| o_proj M=384 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 78.8 | 191 | - | 13 | 0.61 |
| o_proj M=384 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 150.7 | 100 | - | 7 | 0.32 |
| o_proj M=384 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 143.1 | 105 | - | 7 | 0.34 |
| o_proj M=512 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 59.4 | 289 | - | 20 | 1.00 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled | ok (1.6e-02) | 62.6 | 274 | - | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 62.6 | 274 | - | 19 | 0.95 |
| o_proj M=512 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 71.7 | 239 | - | 16 | 0.83 |
| o_proj M=512 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 81.6 | 211 | - | 14 | 0.73 |
| o_proj M=512 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 70.8 | 242 | - | 17 | 0.84 |
| o_proj M=512 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 60.8 | 282 | - | 19 | 0.98 |
| o_proj M=768 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 81.9 | 261 | - | 18 | 1.00 |
| o_proj M=768 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=768 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 97.5 | 219 | - | 15 | 0.84 |
| o_proj M=768 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 112.8 | 189 | - | 13 | 0.73 |
| o_proj M=768 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 134.1 | 159 | - | 11 | 0.61 |
| o_proj M=768 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 125.3 | 170 | - | 12 | 0.65 |
| o_proj M=1024 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 106.4 | 240 | - | 16 | 1.00 |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=1024 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 120.7 | 212 | - | 14 | 0.88 |
| o_proj M=1024 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 136.7 | 187 | - | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 136.8 | 187 | - | 13 | 0.78 |
| o_proj M=1024 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 127.2 | 201 | - | 14 | 0.84 |
| o_proj M=2048 N=4096 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 198.8 | 213 | - | 15 | 1.00 |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| o_proj M=2048 N=4096 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 221.1 | 191 | - | 13 | 0.90 |
| o_proj M=2048 N=4096 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 254.9 | 166 | - | 11 | 0.78 |
| o_proj M=2048 N=4096 K=4096 | dequant_cublas | ok (1.6e-02) | 245.2 | 173 | - | 12 | 0.81 |
| o_proj M=2048 N=4096 K=4096 | cublas_bf16 | ok (1.6e-02) | 236.0 | 179 | - | 12 | 0.84 |
| gate_up_proj M=1 N=28672 K=4096 | vllm_awq_marlin | ok (7.8e-03) | 45.0 | 1,369 | - | 94 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled | ok (7.8e-03) | 44.8 | 1,372 | - | 94 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_tiled_512 | ok (7.8e-03) | 44.8 | 1,373 | - | 94 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | dequant_cublas | ok (7.8e-03) | 321.9 | 191 | - | 13 | 0.14 |
| gate_up_proj M=1 N=28672 K=4096 | cublas_bf16 | ok (7.8e-03) | 155.2 | 396 | - | 27 | 0.29 |
| gate_up_proj M=4 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 44.8 | 1,378 | - | 94 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.0 | 1,373 | - | 94 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.0 | 1,373 | - | 94 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=4 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 345.0 | 179 | - | 12 | 0.13 |
| gate_up_proj M=4 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 155.9 | 396 | - | 27 | 0.29 |
| gate_up_proj M=8 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 44.9 | 1,381 | - | 95 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.0 | 1,377 | - | 94 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.0 | 1,378 | - | 94 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=8 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 345.9 | 179 | - | 12 | 0.13 |
| gate_up_proj M=8 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 156.4 | 396 | - | 27 | 0.29 |
| gate_up_proj M=16 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 45.5 | 1,373 | - | 94 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 45.1 | 1,387 | - | 95 | 1.01 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 45.1 | 1,387 | - | 95 | 1.01 |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=16 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 346.6 | 180 | - | 12 | 0.13 |
| gate_up_proj M=16 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 158.2 | 395 | - | 27 | 0.29 |
| gate_up_proj M=32 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 47.8 | 1,329 | - | 91 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 47.9 | 1,327 | - | 91 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 47.9 | 1,326 | - | 91 | 1.00 |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| gate_up_proj M=32 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 375.0 | 170 | - | 12 | 0.13 |
| gate_up_proj M=32 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 192.3 | 331 | - | 23 | 0.25 |
| gate_up_proj M=64 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 55.2 | 1,190 | - | 81 | 1.00 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 55.9 | 1,176 | - | 80 | 0.99 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 56.0 | 1,172 | - | 80 | 0.99 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 99.2 | 662 | - | 45 | 0.56 |
| gate_up_proj M=64 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 197.2 | 333 | - | 23 | 0.28 |
| gate_up_proj M=64 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 404.6 | 162 | - | 11 | 0.14 |
| gate_up_proj M=64 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 198.8 | 330 | - | 23 | 0.28 |
| gate_up_proj M=128 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 97.0 | 720 | - | 49 | 1.00 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 100.0 | 698 | - | 48 | 0.97 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 103.5 | 675 | - | 46 | 0.94 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 108.7 | 643 | - | 44 | 0.89 |
| gate_up_proj M=128 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 202.5 | 345 | - | 24 | 0.48 |
| gate_up_proj M=128 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 406.2 | 172 | - | 12 | 0.24 |
| gate_up_proj M=128 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 202.6 | 345 | - | 24 | 0.48 |
| gate_up_proj M=256 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 179.3 | 436 | - | 30 | 1.00 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 196.4 | 398 | - | 27 | 0.91 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 196.9 | 397 | - | 27 | 0.91 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 190.9 | 410 | - | 28 | 0.94 |
| gate_up_proj M=256 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 243.3 | 322 | - | 22 | 0.74 |
| gate_up_proj M=256 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 453.7 | 172 | - | 12 | 0.40 |
| gate_up_proj M=256 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 263.4 | 297 | - | 20 | 0.68 |
| gate_up_proj M=384 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 261.1 | 332 | - | 23 | 1.00 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 292.3 | 296 | - | 20 | 0.89 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 292.4 | 296 | - | 20 | 0.89 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 273.8 | 316 | - | 22 | 0.95 |
| gate_up_proj M=384 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 407.8 | 212 | - | 15 | 0.64 |
| gate_up_proj M=384 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 434.9 | 199 | - | 14 | 0.60 |
| gate_up_proj M=384 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 264.0 | 328 | - | 22 | 0.99 |
| gate_up_proj M=512 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 344.0 | 276 | - | 19 | 1.00 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled | ok (1.6e-02) | 389.3 | 244 | - | 17 | 0.88 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_tiled_512 | ok (1.6e-02) | 389.5 | 244 | - | 17 | 0.88 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 367.3 | 259 | - | 18 | 0.94 |
| gate_up_proj M=512 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 446.0 | 213 | - | 15 | 0.77 |
| gate_up_proj M=512 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 544.5 | 175 | - | 12 | 0.63 |
| gate_up_proj M=512 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 368.2 | 258 | - | 18 | 0.93 |
| gate_up_proj M=768 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 519.9 | 215 | - | 15 | 1.00 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 533.7 | 209 | - | 14 | 0.97 |
| gate_up_proj M=768 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 635.1 | 176 | - | 12 | 0.82 |
| gate_up_proj M=768 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 666.3 | 168 | - | 11 | 0.78 |
| gate_up_proj M=768 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 510.1 | 219 | - | 15 | 1.02 |
| gate_up_proj M=1024 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 690.6 | 186 | - | 13 | 1.00 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 707.8 | 182 | - | 12 | 0.98 |
| gate_up_proj M=1024 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 826.2 | 156 | - | 11 | 0.84 |
| gate_up_proj M=1024 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 803.8 | 160 | - | 11 | 0.86 |
| gate_up_proj M=1024 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 650.2 | 198 | - | 14 | 1.06 |
| gate_up_proj M=2048 N=28672 K=4096 | vllm_awq_marlin | ok (1.6e-02) | 1380.0 | 142 | - | 10 | 1.00 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_128x256 | ok (1.6e-02) | 1423.2 | 137 | - | 9 | 0.97 |
| gate_up_proj M=2048 N=28672 K=4096 | cuda_large_256x128 | ok (1.6e-02) | 1619.8 | 121 | - | 8 | 0.85 |
| gate_up_proj M=2048 N=28672 K=4096 | dequant_cublas | ok (1.6e-02) | 1437.8 | 136 | - | 9 | 0.96 |
| gate_up_proj M=2048 N=28672 K=4096 | cublas_bf16 | ok (1.6e-02) | 1278.3 | 153 | - | 10 | 1.08 |
| down_proj M=1 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,262 | - | 86 | 1.00 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.0 | 1,139 | - | 78 | 0.90 |
| down_proj M=1 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.0 | 1,138 | - | 78 | 0.90 |
| down_proj M=1 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 131.8 | 233 | - | 16 | 0.19 |
| down_proj M=1 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 80.6 | 382 | - | 26 | 0.30 |
| down_proj M=4 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.4 | 1,263 | - | 86 | 1.00 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.3 | 1,132 | - | 77 | 0.90 |
| down_proj M=4 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.3 | 1,132 | - | 78 | 0.90 |
| down_proj M=4 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=4 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 120.1 | 257 | - | 18 | 0.20 |
| down_proj M=4 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 83.3 | 371 | - | 25 | 0.29 |
| down_proj M=8 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.5 | 1,265 | - | 87 | 1.00 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 27.6 | 1,124 | - | 77 | 0.89 |
| down_proj M=8 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 27.6 | 1,123 | - | 77 | 0.89 |
| down_proj M=8 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=8 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 171.3 | 181 | - | 12 | 0.14 |
| down_proj M=8 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 97.7 | 318 | - | 22 | 0.25 |
| down_proj M=16 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 24.9 | 1,260 | - | 86 | 1.00 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 28.2 | 1,110 | - | 76 | 0.88 |
| down_proj M=16 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 28.3 | 1,108 | - | 76 | 0.88 |
| down_proj M=16 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=16 N=4096 K=14336 | dequant_cublas | ok (7.8e-03) | 172.8 | 181 | - | 12 | 0.14 |
| down_proj M=16 N=4096 K=14336 | cublas_bf16 | ok (7.8e-03) | 98.4 | 318 | - | 22 | 0.25 |
| down_proj M=32 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 26.1 | 1,222 | - | 84 | 1.00 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 32.0 | 996 | - | 68 | 0.82 |
| down_proj M=32 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 32.0 | 996 | - | 68 | 0.82 |
| down_proj M=32 N=4096 K=14336 | cuda_large_128x256 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | cuda_large_256x128 | skipped: gemm_w4a16_large is timed from 64 rows | - | - | - | - | - |
| down_proj M=32 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 144.8 | 220 | - | 15 | 0.18 |
| down_proj M=32 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 87.9 | 363 | - | 25 | 0.30 |
| down_proj M=64 N=4096 K=14336 | vllm_awq_marlin | ok (7.8e-03) | 34.7 | 953 | - | 65 | 1.00 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled | ok (7.8e-03) | 37.4 | 884 | - | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_tiled_512 | ok (7.8e-03) | 37.4 | 884 | - | 61 | 0.93 |
| down_proj M=64 N=4096 K=14336 | cuda_large_128x256 | ok (7.8e-03) | 65.9 | 502 | - | 34 | 0.53 |
| down_proj M=64 N=4096 K=14336 | cuda_large_256x128 | ok (7.8e-03) | 107.5 | 308 | - | 21 | 0.32 |
| down_proj M=64 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 191.8 | 173 | - | 12 | 0.18 |
| down_proj M=64 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 116.6 | 284 | - | 19 | 0.30 |
| down_proj M=128 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 60.2 | 589 | - | 40 | 1.00 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 56.3 | 630 | - | 43 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 56.2 | 630 | - | 43 | 1.07 |
| down_proj M=128 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 79.4 | 447 | - | 31 | 0.76 |
| down_proj M=128 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 115.9 | 306 | - | 21 | 0.52 |
| down_proj M=128 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 147.2 | 241 | - | 16 | 0.41 |
| down_proj M=128 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 102.2 | 347 | - | 24 | 0.59 |
| down_proj M=256 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 98.3 | 409 | - | 28 | 1.00 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 100.0 | 402 | - | 27 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 100.8 | 398 | - | 27 | 0.98 |
| down_proj M=256 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 117.6 | 342 | - | 23 | 0.84 |
| down_proj M=256 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 142.6 | 282 | - | 19 | 0.69 |
| down_proj M=256 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 185.4 | 217 | - | 15 | 0.53 |
| down_proj M=256 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 111.8 | 359 | - | 25 | 0.88 |
| down_proj M=384 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 140.8 | 319 | - | 22 | 1.00 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 145.2 | 309 | - | 21 | 0.97 |
| down_proj M=384 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 148.5 | 302 | - | 21 | 0.95 |
| down_proj M=384 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 151.2 | 297 | - | 20 | 0.93 |
| down_proj M=384 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 213.3 | 210 | - | 14 | 0.66 |
| down_proj M=384 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 260.6 | 172 | - | 12 | 0.54 |
| down_proj M=384 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 180.3 | 249 | - | 17 | 0.78 |
| down_proj M=512 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 181.1 | 274 | - | 19 | 1.00 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled | ok (1.6e-02) | 194.0 | 256 | - | 18 | 0.93 |
| down_proj M=512 N=4096 K=14336 | cuda_tiled_512 | ok (1.6e-02) | 196.9 | 252 | - | 17 | 0.92 |
| down_proj M=512 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 186.9 | 265 | - | 18 | 0.97 |
| down_proj M=512 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 222.7 | 223 | - | 15 | 0.81 |
| down_proj M=512 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 262.2 | 189 | - | 13 | 0.69 |
| down_proj M=512 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 185.3 | 268 | - | 18 | 0.98 |
| down_proj M=768 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 262.9 | 225 | - | 15 | 1.00 |
| down_proj M=768 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=768 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 268.2 | 220 | - | 15 | 0.98 |
| down_proj M=768 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 323.0 | 183 | - | 13 | 0.81 |
| down_proj M=768 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 359.1 | 164 | - | 11 | 0.73 |
| down_proj M=768 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 283.5 | 208 | - | 14 | 0.93 |
| down_proj M=1024 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 340.5 | 201 | - | 14 | 1.00 |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=1024 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 351.4 | 195 | - | 13 | 0.97 |
| down_proj M=1024 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 415.0 | 165 | - | 11 | 0.82 |
| down_proj M=1024 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 479.4 | 143 | - | 10 | 0.71 |
| down_proj M=1024 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 411.7 | 166 | - | 11 | 0.83 |
| down_proj M=2048 N=4096 K=14336 | vllm_awq_marlin | ok (1.6e-02) | 678.5 | 157 | - | 11 | 1.00 |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_tiled_512 | skipped: gemm_w4a16_tiled takes up to 512 rows | - | - | - | - | - |
| down_proj M=2048 N=4096 K=14336 | cuda_large_128x256 | ok (1.6e-02) | 714.9 | 149 | - | 10 | 0.95 |
| down_proj M=2048 N=4096 K=14336 | cuda_large_256x128 | ok (1.6e-02) | 826.5 | 129 | - | 9 | 0.82 |
| down_proj M=2048 N=4096 K=14336 | dequant_cublas | ok (1.6e-02) | 728.0 | 146 | - | 10 | 0.93 |
| down_proj M=2048 N=4096 K=14336 | cublas_bf16 | ok (1.6e-02) | 666.7 | 159 | - | 11 | 1.02 |

### paged_decode_attention

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| B=1 ctx=128 | vllm_fa2 | ok (2.0e-03) | 6.0 | 87 | - | 6 | 1.00 |
| B=1 ctx=128 | torch | ok (0.0e+00) | 37.2 | 14 | - | 1 | 0.16 |
| B=1 ctx=128 | triton | ok (2.0e-03) | 8.0 | 65 | - | 4 | 0.75 |
| B=1 ctx=1024 | vllm_fa2 | ok (9.8e-04) | 12.2 | 343 | - | 23 | 1.00 |
| B=1 ctx=1024 | torch | ok (0.0e+00) | 56.1 | 75 | - | 5 | 0.22 |
| B=1 ctx=1024 | triton | ok (9.8e-04) | 9.1 | 462 | - | 32 | 1.35 |
| B=1 ctx=4096 | vllm_fa2 | ok (4.9e-04) | 24.7 | 678 | - | 46 | 1.00 |
| B=1 ctx=4096 | torch | ok (0.0e+00) | 120.8 | 139 | - | 10 | 0.20 |
| B=1 ctx=4096 | triton | ok (4.9e-04) | 16.0 | 1,049 | - | 72 | 1.55 |
| B=16 ctx=128 | vllm_fa2 | ok (3.9e-03) | 17.0 | 493 | - | 34 | 1.00 |
| B=16 ctx=128 | torch | ok (0.0e+00) | 80.0 | 105 | - | 7 | 0.21 |
| B=16 ctx=128 | triton | ok (3.9e-03) | 11.3 | 741 | - | 51 | 1.50 |
| B=16 ctx=1024 | vllm_fa2 | ok (9.8e-04) | 59.4 | 1,130 | - | 77 | 1.00 |
| B=16 ctx=1024 | torch | ok (0.0e+00) | 499.6 | 134 | - | 9 | 0.12 |
| B=16 ctx=1024 | triton | ok (9.8e-04) | 49.3 | 1,360 | - | 93 | 1.20 |
| B=16 ctx=4096 | vllm_fa2 | ok (4.9e-04) | 198.3 | 1,354 | - | 93 | 1.00 |
| B=16 ctx=4096 | torch | ok (0.0e+00) | 2974.9 | 90 | - | 6 | 0.07 |
| B=16 ctx=4096 | triton | ok (4.9e-04) | 183.7 | 1,461 | - | 100 | 1.08 |
| B=64 ctx=128 | vllm_fa2 | ok (3.9e-03) | 33.6 | 999 | - | 68 | 1.00 |
| B=64 ctx=128 | torch | ok (0.0e+00) | 228.6 | 147 | - | 10 | 0.15 |
| B=64 ctx=128 | triton | ok (3.9e-03) | 30.5 | 1,100 | - | 75 | 1.10 |
| B=64 ctx=1024 | vllm_fa2 | ok (9.8e-04) | 190.1 | 1,412 | - | 97 | 1.00 |
| B=64 ctx=1024 | torch | ok (0.0e+00) | 2905.4 | 92 | - | 6 | 0.07 |
| B=64 ctx=1024 | triton | ok (9.8e-04) | 186.5 | 1,439 | - | 99 | 1.02 |
| B=64 ctx=4096 | vllm_fa2 | ok (4.9e-04) | 723.6 | 1,484 | - | 102 | 1.00 |
| B=64 ctx=4096 | torch | skipped: reference too slow to time at this size | - | - | - | - | - |
| B=64 ctx=4096 | triton | ok (4.9e-04) | 714.1 | 1,504 | - | 103 | 1.01 |
| B=128 ctx=128 | vllm_fa2 | ok (3.9e-03) | 55.6 | 1,207 | - | 83 | 1.00 |
| B=128 ctx=128 | torch | ok (0.0e+00) | 482.4 | 139 | - | 10 | 0.12 |
| B=128 ctx=128 | triton | ok (3.9e-03) | 49.4 | 1,360 | - | 93 | 1.13 |
| B=128 ctx=1024 | vllm_fa2 | ok (2.0e-03) | 369.1 | 1,455 | - | 100 | 1.00 |
| B=128 ctx=1024 | torch | skipped: reference too slow to time at this size | - | - | - | - | - |
| B=128 ctx=1024 | triton | ok (9.8e-04) | 357.1 | 1,503 | - | 103 | 1.03 |
| B=128 ctx=4096 | vllm_fa2 | ok (4.9e-04) | 1423.0 | 1,509 | - | 103 | 1.00 |
| B=128 ctx=4096 | torch | skipped: reference too slow to time at this size | - | - | - | - | - |
| B=128 ctx=4096 | triton | ok (4.9e-04) | 1404.0 | 1,530 | - | 105 | 1.01 |

### lm_head

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| M=1 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 684.6 | 769 | - | 53 | 1.00 |
| M=1 N=128256 K=4096 | int8 | ok (1.6e-02) | 347.0 | 1,516 | - | 104 | 1.97 |
| M=1 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 493.9 | 1,065 | - | 73 | 1.39 |
| M=1 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 502.9 | 1,046 | - | 72 | 1.36 |
| M=1 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 453.1 | 1,161 | - | 79 | 1.51 |
| M=1 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 364.6 | 1,443 | - | 99 | 1.88 |
| M=1 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 692.7 | 759 | - | 52 | 0.99 |
| M=4 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 687.0 | 767 | - | 53 | 1.00 |
| M=4 N=128256 K=4096 | int8 | ok (1.6e-02) | 349.2 | 1,509 | - | 103 | 1.97 |
| M=4 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 496.9 | 1,060 | - | 73 | 1.38 |
| M=4 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 543.7 | 969 | - | 66 | 1.26 |
| M=4 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 453.4 | 1,162 | - | 80 | 1.52 |
| M=4 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 367.2 | 1,435 | - | 98 | 1.87 |
| M=4 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 687.6 | 766 | - | 52 | 1.00 |
| M=16 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 692.4 | 766 | - | 52 | 1.00 |
| M=16 N=128256 K=4096 | int8 | ok (1.6e-02) | 356.1 | 1,489 | - | 102 | 1.94 |
| M=16 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 503.8 | 1,052 | - | 72 | 1.37 |
| M=16 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 548.2 | 967 | - | 66 | 1.26 |
| M=16 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 455.4 | 1,164 | - | 80 | 1.52 |
| M=16 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 370.7 | 1,430 | - | 98 | 1.87 |
| M=16 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 695.3 | 762 | - | 52 | 1.00 |
| M=32 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 734.4 | 728 | - | 50 | 1.00 |
| M=32 N=128256 K=4096 | int8 | ok (1.6e-02) | 377.8 | 1,414 | - | 97 | 1.94 |
| M=32 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 512.0 | 1,044 | - | 71 | 1.43 |
| M=32 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 555.3 | 962 | - | 66 | 1.32 |
| M=32 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 459.0 | 1,164 | - | 80 | 1.60 |
| M=32 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 377.8 | 1,414 | - | 97 | 1.94 |
| M=32 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 734.5 | 727 | - | 50 | 1.00 |
| M=64 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 719.5 | 754 | - | 52 | 1.00 |
| M=64 N=128256 K=4096 | int8 | ok (1.6e-02) | 387.3 | 1,401 | - | 96 | 1.86 |
| M=64 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 524.5 | 1,035 | - | 71 | 1.37 |
| M=64 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 560.0 | 969 | - | 66 | 1.28 |
| M=64 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 476.5 | 1,139 | - | 78 | 1.51 |
| M=64 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 387.3 | 1,401 | - | 96 | 1.86 |
| M=64 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 712.4 | 762 | - | 52 | 1.01 |
| M=128 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 734.8 | 762 | - | 52 | 1.00 |
| M=128 N=128256 K=4096 | int8 | ok (1.6e-02) | 579.7 | 966 | - | 66 | 1.27 |
| M=128 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 568.6 | 984 | - | 67 | 1.29 |
| M=128 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 575.8 | 972 | - | 67 | 1.28 |
| M=128 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 532.4 | 1,051 | - | 72 | 1.38 |
| M=128 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 517.7 | 1,081 | - | 74 | 1.42 |
| M=128 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 727.9 | 769 | - | 53 | 1.01 |
| M=256 N=128256 K=4096 | bf16_nano | ok (3.1e-02) | 873.2 | 680 | - | 47 | 1.00 |
| M=256 N=128256 K=4096 | int8 | ok (1.6e-02) | 986.5 | 602 | - | 41 | 0.89 |
| M=256 N=128256 K=4096 | int8_m64_n256_w8 | ok (1.6e-02) | 939.2 | 632 | - | 43 | 0.93 |
| M=256 N=128256 K=4096 | int8_m128_n256_w8 | ok (1.6e-02) | 992.4 | 598 | - | 41 | 0.88 |
| M=256 N=128256 K=4096 | int8_m128_k128_w8 | ok (1.6e-02) | 989.5 | 600 | - | 41 | 0.88 |
| M=256 N=128256 K=4096 | int8_m64_k128 | ok (1.6e-02) | 1010.6 | 587 | - | 40 | 0.86 |
| M=256 N=128256 K=4096 | cublas_bf16 | ok (3.1e-02) | 871.7 | 681 | - | 47 | 1.00 |

### linear

| shape | impl | check | us | GB/s | % peak | % copy | x base |
|---|---|---|---:|---:|---:|---:|---:|
| qkv_proj M=1 N=6144 K=4096 | cublas | ok (7.8e-03) | 39.1 | 1,287 | - | 88 | 1.00 |
| qkv_proj M=1 N=6144 K=4096 | triton | ok (7.8e-03) | 36.3 | 1,388 | - | 95 | 1.08 |
| qkv_proj M=1 N=6144 K=4096 | cuda | ok (7.8e-03) | 35.4 | 1,422 | - | 97 | 1.10 |
| qkv_proj M=2 N=6144 K=4096 | cublas | ok (7.8e-03) | 35.9 | 1,404 | - | 96 | 1.00 |
| qkv_proj M=2 N=6144 K=4096 | triton | ok (7.8e-03) | 36.2 | 1,392 | - | 95 | 0.99 |
| qkv_proj M=2 N=6144 K=4096 | cuda | ok (7.8e-03) | 36.6 | 1,377 | - | 94 | 0.98 |
| qkv_proj M=4 N=6144 K=4096 | cublas | ok (7.8e-03) | 36.0 | 1,398 | - | 96 | 1.00 |
| qkv_proj M=4 N=6144 K=4096 | triton | ok (7.8e-03) | 36.4 | 1,386 | - | 95 | 0.99 |
| qkv_proj M=4 N=6144 K=4096 | cuda | ok (7.8e-03) | 38.9 | 1,295 | - | 89 | 0.93 |
| qkv_proj M=8 N=6144 K=4096 | cublas | ok (1.2e-02) | 36.3 | 1,391 | - | 95 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | triton | ok (1.2e-02) | 36.4 | 1,386 | - | 95 | 1.00 |
| qkv_proj M=8 N=6144 K=4096 | cuda | ok (1.2e-02) | 46.7 | 1,082 | - | 74 | 0.78 |
| qkv_proj M=16 N=6144 K=4096 | cublas | ok (1.2e-02) | 37.6 | 1,348 | - | 92 | 1.00 |
| qkv_proj M=16 N=6144 K=4096 | triton | ok (1.2e-02) | 36.5 | 1,387 | - | 95 | 1.03 |
| qkv_proj M=16 N=6144 K=4096 | cuda | skipped: the CUDA GEMV takes up to 8 rows | - | - | - | - | - |
| o_proj M=1 N=4096 K=4096 | cublas | ok (7.8e-03) | 26.3 | 1,277 | - | 87 | 1.00 |
| o_proj M=1 N=4096 K=4096 | triton | ok (7.8e-03) | 25.1 | 1,336 | - | 92 | 1.05 |
| o_proj M=1 N=4096 K=4096 | cuda | ok (7.8e-03) | 24.5 | 1,369 | - | 94 | 1.07 |
| o_proj M=2 N=4096 K=4096 | cublas | ok (7.8e-03) | 26.6 | 1,265 | - | 87 | 1.00 |
| o_proj M=2 N=4096 K=4096 | triton | ok (7.8e-03) | 25.1 | 1,336 | - | 91 | 1.06 |
| o_proj M=2 N=4096 K=4096 | cuda | ok (7.8e-03) | 25.5 | 1,318 | - | 90 | 1.04 |
| o_proj M=4 N=4096 K=4096 | cublas | ok (7.8e-03) | 26.7 | 1,261 | - | 86 | 1.00 |
| o_proj M=4 N=4096 K=4096 | triton | ok (7.8e-03) | 25.3 | 1,327 | - | 91 | 1.05 |
| o_proj M=4 N=4096 K=4096 | cuda | ok (7.8e-03) | 27.7 | 1,215 | - | 83 | 0.96 |
| o_proj M=8 N=4096 K=4096 | cublas | ok (1.2e-02) | 26.7 | 1,262 | - | 86 | 1.00 |
| o_proj M=8 N=4096 K=4096 | triton | ok (1.2e-02) | 25.4 | 1,326 | - | 91 | 1.05 |
| o_proj M=8 N=4096 K=4096 | cuda | ok (1.2e-02) | 29.1 | 1,159 | - | 79 | 0.92 |
| o_proj M=16 N=4096 K=4096 | cublas | ok (1.2e-02) | 27.2 | 1,242 | - | 85 | 1.00 |
| o_proj M=16 N=4096 K=4096 | triton | ok (1.2e-02) | 25.4 | 1,330 | - | 91 | 1.07 |
| o_proj M=16 N=4096 K=4096 | cuda | skipped: the CUDA GEMV takes up to 8 rows | - | - | - | - | - |
| gate_up_proj M=1 N=28672 K=4096 | cublas | ok (7.8e-03) | 155.2 | 1,514 | - | 104 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | triton | ok (7.8e-03) | 155.2 | 1,514 | - | 104 | 1.00 |
| gate_up_proj M=1 N=28672 K=4096 | cuda | ok (7.8e-03) | 156.7 | 1,499 | - | 103 | 0.99 |
| gate_up_proj M=2 N=28672 K=4096 | cublas | ok (8.9e-03) | 155.7 | 1,509 | - | 103 | 1.00 |
| gate_up_proj M=2 N=28672 K=4096 | triton | ok (8.9e-03) | 155.5 | 1,511 | - | 103 | 1.00 |
| gate_up_proj M=2 N=28672 K=4096 | cuda | ok (8.9e-03) | 157.0 | 1,497 | - | 102 | 0.99 |
| gate_up_proj M=4 N=28672 K=4096 | cublas | ok (1.2e-02) | 155.9 | 1,508 | - | 103 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | triton | ok (1.2e-02) | 156.3 | 1,504 | - | 103 | 1.00 |
| gate_up_proj M=4 N=28672 K=4096 | cuda | ok (1.2e-02) | 159.4 | 1,475 | - | 101 | 0.98 |
| gate_up_proj M=8 N=28672 K=4096 | cublas | ok (1.2e-02) | 156.4 | 1,505 | - | 103 | 1.00 |
| gate_up_proj M=8 N=28672 K=4096 | triton | ok (1.2e-02) | 157.9 | 1,491 | - | 102 | 0.99 |
| gate_up_proj M=8 N=28672 K=4096 | cuda | ok (1.2e-02) | 168.5 | 1,397 | - | 96 | 0.93 |
| gate_up_proj M=16 N=28672 K=4096 | cublas | ok (1.5e-02) | 158.1 | 1,492 | - | 102 | 1.00 |
| gate_up_proj M=16 N=28672 K=4096 | triton | ok (1.5e-02) | 161.9 | 1,457 | - | 100 | 0.98 |
| gate_up_proj M=16 N=28672 K=4096 | cuda | skipped: the CUDA GEMV takes up to 8 rows | - | - | - | - | - |
| down_proj M=1 N=4096 K=14336 | cublas | ok (1.3e-02) | 80.6 | 1,458 | - | 100 | 1.00 |
| down_proj M=1 N=4096 K=14336 | triton | ok (1.3e-02) | 80.0 | 1,468 | - | 101 | 1.01 |
| down_proj M=1 N=4096 K=14336 | cuda | ok (1.3e-02) | 82.2 | 1,429 | - | 98 | 0.98 |
| down_proj M=2 N=4096 K=14336 | cublas | ok (1.3e-02) | 83.1 | 1,414 | - | 97 | 1.00 |
| down_proj M=2 N=4096 K=14336 | triton | ok (1.3e-02) | 80.1 | 1,466 | - | 100 | 1.04 |
| down_proj M=2 N=4096 K=14336 | cuda | ok (1.3e-02) | 85.1 | 1,380 | - | 94 | 0.98 |
| down_proj M=4 N=4096 K=14336 | cublas | ok (1.3e-02) | 83.3 | 1,412 | - | 97 | 1.00 |
| down_proj M=4 N=4096 K=14336 | triton | ok (1.3e-02) | 80.3 | 1,465 | - | 100 | 1.04 |
| down_proj M=4 N=4096 K=14336 | cuda | ok (1.3e-02) | 92.1 | 1,276 | - | 87 | 0.90 |
| down_proj M=8 N=4096 K=14336 | cublas | ok (1.3e-02) | 97.2 | 1,211 | - | 83 | 1.00 |
| down_proj M=8 N=4096 K=14336 | triton | ok (1.3e-02) | 80.4 | 1,465 | - | 100 | 1.21 |
| down_proj M=8 N=4096 K=14336 | cuda | ok (1.3e-02) | 94.4 | 1,247 | - | 85 | 1.03 |
| down_proj M=16 N=4096 K=14336 | cublas | ok (1.3e-02) | 98.2 | 1,202 | - | 82 | 1.00 |
| down_proj M=16 N=4096 K=14336 | triton | ok (1.3e-02) | 80.6 | 1,464 | - | 100 | 1.22 |
| down_proj M=16 N=4096 K=14336 | cuda | skipped: the CUDA GEMV takes up to 8 rows | - | - | - | - | - |
| lm_head M=1 N=128256 K=4096 | cublas | ok (7.8e-03) | 692.9 | 1,517 | - | 104 | 1.00 |
| lm_head M=1 N=128256 K=4096 | triton | ok (7.8e-03) | 684.5 | 1,535 | - | 105 | 1.01 |
| lm_head M=1 N=128256 K=4096 | cuda | ok (7.8e-03) | 685.4 | 1,533 | - | 105 | 1.01 |
| lm_head M=2 N=128256 K=4096 | cublas | ok (1.4e-02) | 686.0 | 1,532 | - | 105 | 1.00 |
| lm_head M=2 N=128256 K=4096 | triton | ok (1.4e-02) | 685.4 | 1,534 | - | 105 | 1.00 |
| lm_head M=2 N=128256 K=4096 | cuda | ok (1.4e-02) | 686.7 | 1,531 | - | 105 | 1.00 |
| lm_head M=4 N=128256 K=4096 | cublas | ok (1.5e-02) | 687.5 | 1,530 | - | 105 | 1.00 |
| lm_head M=4 N=128256 K=4096 | triton | ok (1.5e-02) | 686.8 | 1,531 | - | 105 | 1.00 |
| lm_head M=4 N=128256 K=4096 | cuda | ok (1.5e-02) | 691.4 | 1,521 | - | 104 | 0.99 |
| lm_head M=8 N=128256 K=4096 | cublas | ok (1.5e-02) | 689.8 | 1,526 | - | 104 | 1.00 |
| lm_head M=8 N=128256 K=4096 | triton | ok (1.5e-02) | 689.2 | 1,528 | - | 105 | 1.00 |
| lm_head M=8 N=128256 K=4096 | cuda | ok (1.5e-02) | 697.1 | 1,510 | - | 103 | 0.99 |
| lm_head M=16 N=128256 K=4096 | cublas | ok (1.6e-02) | 695.0 | 1,518 | - | 104 | 1.00 |
| lm_head M=16 N=128256 K=4096 | triton | ok (1.6e-02) | 692.2 | 1,524 | - | 104 | 1.00 |
| lm_head M=16 N=128256 K=4096 | cuda | skipped: the CUDA GEMV takes up to 8 rows | - | - | - | - | - |


## gemm_w4a16_tiled trace

| shape | tile, blocks × tiles | kernel | launch skew | prologue | per tile / DRAM share | slice end mid / final (last block) | end skew (full stripes) | critical block: start + prologue + tiles + ends + exit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| o_proj M=1 | 128x128, 171 × 6 | 10.54 | 0.10 | 1.89 | 0.76 / 1.47 | 2.27 / 1.23 (1.38) | 3.57 | 0.10 + 2.42 + 3.60 + 4.41 + 0.04 |
| o_proj M=1, first 3 tiles in L2 | 128x128, 171 × 6 | 8.40 | 0.13 | 0.83 | 0.63 / 1.47 | 2.39 / 1.24 (1.37) | 3.01 | 0.10 + 0.85 + 2.73 + 4.77 + 0.04 |
| o_proj M=16 | 128x128, 171 × 6 | 11.22 | 0.10 | 2.06 | 0.70 / 1.47 | 2.29 / 1.33 (2.13) | 4.22 | 0.10 + 2.75 + 3.05 + 5.14 + 0.04 |
| o_proj M=16, first 3 tiles in L2 | 128x128, 171 × 6 | 9.07 | 0.13 | 0.77 | 0.61 / 1.47 | 2.39 / 1.36 (2.16) | 3.81 | 0.10 + 0.89 + 2.69 + 5.47 + 0.04 |
| o_proj M=32 | 128x128, 171 × 6 | 14.53 | 0.13 | 2.19 | 0.72 / 1.95 | 3.19 / 1.91 (3.57) | 6.72 | 0.13 + 3.11 + 3.74 + 7.49 + 0.04 |
| o_proj M=32, first 3 tiles in L2 | 128x128, 171 × 6 | 12.34 | 0.13 | 0.92 | 0.66 / 1.95 | 3.26 / 1.99 (3.59) | 5.98 | 0.10 + 1.16 + 3.75 + 7.40 + 0.04 |
| o_proj M=64 | 64x128, 187 × 11 | 19.15 | 0.10 | 1.46 | 0.59 / 1.57 | 2.81 / 3.17 (7.67) | 8.91 | 0.03 + 1.50 + 6.57 + 11.02 + 0.05 |
| o_proj M=64, first 3 tiles in L2 | 64x128, 187 × 11 | 18.62 | 0.10 | 0.85 | 0.59 / 1.57 | 2.81 / 3.38 (8.08) | 8.18 | 0.06 + 0.92 + 6.50 + 11.16 + 0.05 |
| down_proj M=1 | 128x128, 180 × 20 | 26.69 | 0.06 | 2.06 | 0.99 / 1.55 | 3.69 / 1.22 (1.40) | 5.14 | 0.06 + 2.91 + 18.88 + 4.39 + 0.04 |
| down_proj M=1, first 3 tiles in L2 | 128x128, 180 × 20 | 23.62 | 0.06 | 0.82 | 0.92 / 1.55 | 3.68 / 1.22 (1.86) | 4.96 | 0.05 + 0.82 + 18.20 + 4.55 + 0.04 |
| down_proj M=16 | 128x128, 180 × 20 | 27.55 | 0.06 | 2.49 | 0.97 / 1.55 | 3.78 / 1.31 (2.67) | 5.81 | 0.06 + 3.68 + 18.13 + 5.74 + 0.04 |
| down_proj M=16, first 3 tiles in L2 | 128x128, 180 × 20 | 24.58 | 0.06 | 0.81 | 0.91 / 1.55 | 3.87 / 1.31 (2.72) | 5.70 | 0.06 + 0.86 + 17.18 + 6.10 + 0.04 |
| down_proj M=32 | 128x128, 180 × 20 | 31.01 | 0.03 | 2.51 | 0.99 / 2.05 | 4.56 / 1.82 (4.10) | 8.56 | 0.03 + 2.80 + 19.10 + 8.16 + 0.04 |
| down_proj M=32, first 3 tiles in L2 | 128x128, 180 × 20 | 28.27 | 0.06 | 0.96 | 0.94 / 2.05 | 4.68 / 1.83 (4.04) | 8.13 | 0.03 + 1.03 + 18.73 + 8.39 + 0.04 |
| down_proj M=64 | 64x128, 184 × 39 | 35.87 | 0.06 | 1.46 | 0.59 / 1.55 | 2.83 / 3.15 (7.55) | 9.31 | 0.03 + 1.41 + 22.93 + 11.14 + 0.04 |
| down_proj M=64, first 3 tiles in L2 | 64x128, 184 × 39 | 35.26 | 0.06 | 0.87 | 0.58 / 1.55 | 2.82 / 3.24 (7.89) | 9.25 | 0.03 + 0.87 + 22.75 + 11.21 + 0.05 |

Slice ends split (median µs): warps summed / counter bumped (slot stored, fenced) / last block's slot sum.

| shape | sum warps | handoff | last block's sum | last, saw it early | SM GHz (runs) | globaltimer tick |
|---|---:|---:|---:|---:|---:|---:|
| o_proj M=1 | 0.37 | 0.78 | 0.76 | 56% | 2.39–2.40 | 32 ns |
| o_proj M=1, first 3 tiles in L2 | 0.37 | 0.78 | 0.76 | 59% | 2.38–2.39 | 32 ns |
| o_proj M=16 | 0.37 | 0.87 | 1.50 | 59% | 2.38–2.39 | 32 ns |
| o_proj M=16, first 3 tiles in L2 | 0.38 | 0.88 | 1.51 | 56% | 2.37–2.38 | 32 ns |
| o_proj M=32 | 0.74 | 1.02 | 2.57 | 66% | 2.39–2.40 | 32 ns |
| o_proj M=32, first 3 tiles in L2 | 0.75 | 1.08 | 2.59 | 66% | 2.37–2.38 | 32 ns |
| o_proj M=64 | 1.08 | 1.85 | 5.58 | 44% | 2.38–2.40 | 32 ns |
| o_proj M=64, first 3 tiles in L2 | 1.09 | 2.09 | 5.60 | 30% | 2.38–2.39 | 32 ns |
| down_proj M=1 | 0.37 | 0.77 | 0.76 | 56% | 2.41–2.42 | 32 ns |
| down_proj M=1, first 3 tiles in L2 | 0.37 | 0.78 | 0.77 | 44% | 2.40–2.41 | 32 ns |
| down_proj M=16 | 0.37 | 0.86 | 1.55 | 47% | 2.40–2.41 | 32 ns |
| down_proj M=16, first 3 tiles in L2 | 0.37 | 0.86 | 1.56 | 36% | 2.40–2.41 | 32 ns |
| down_proj M=32 | 0.74 | 0.99 | 2.73 | 52% | 2.40–2.41 | 32 ns |
| down_proj M=32, first 3 tiles in L2 | 0.74 | 0.99 | 2.74 | 59% | 2.39–2.40 | 32 ns |
| down_proj M=64 | 1.09 | 1.80 | 5.60 | 47% | 2.36–2.38 | 32 ns |
| down_proj M=64, first 3 tiles in L2 | 1.08 | 1.95 | 5.58 | 36% | 2.37–2.39 | 32 ns |

## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_full | paged | 1 | 128 | 256 | 4.22 | 237 | awq_marlin | 4.73 | 211 | 0.89x |
| awq_full | paged | 16 | 1024 | 256 | 6.12 | 2,614 | awq_marlin | 6.32 | 2,533 | 0.97x |
| awq_full | paged | 32 | 1024 | 256 | 8.38 | 3,817 | awq_marlin | 8.09 | 3,956 | 1.04x |
| awq_full | paged | 64 | 1024 | 256 | 12.55 | 5,098 | awq_marlin | 12.59 | 5,084 | 1.00x |
| awq_full | paged | 128 | 1024 | 256 | 21.36 | 5,992 | awq_marlin | 21.83 | 5,864 | 0.98x |
| awq_full | paged | 256 | 512 | 256 | 28.58 | 8,957 | awq_marlin | 28.13 | 9,101 | 1.02x |
| bf16_full | paged | 1 | 128 | 256 | 10.63 | 94 | bf16 | 11.21 | 89 | 0.95x |
| bf16_full | paged | 16 | 1024 | 256 | 12.67 | 1,263 | bf16 | 13.41 | 1,193 | 0.95x |
| bf16_full | paged | 32 | 1024 | 256 | 15.75 | 2,032 | bf16 | 16.00 | 2,000 | 0.98x |
| bf16_full | paged | 64 | 1024 | 256 | 20.63 | 3,102 | bf16 | 20.62 | 3,103 | 1.00x |
| bf16_full | paged | 128 | 1024 | 256 | 26.50 | 4,830 | bf16 | 26.55 | 4,821 | 1.00x |
| bf16_full | paged | 256 | 512 | 256 | 34.17 | 7,493 | bf16 | 33.93 | 7,544 | 1.01x |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_full_b1 | 4.34 | 4.16 | 0.18 | 330 | 2 | gemm 90%, attention 5%, norm 3%, rope 1% |
| nano_awq_full_b128 | 20.27 | 20.12 | 0.16 | 300 | 2 | attention 62%, gemm 36%, norm 1%, activation 0% |
| nano_awq_full_b16 | 6.01 | 5.83 | 0.18 | 329 | 2 | gemm 67%, attention 29%, norm 2%, rope 1% |
| nano_awq_full_b256 | 26.39 | 26.24 | 0.15 | 300 | 2 | attention 50%, gemm 48%, norm 1%, activation 0% |
| nano_awq_full_b64 | 11.95 | 11.78 | 0.17 | 332 | 2 | attention 55%, gemm 42%, norm 1%, rope 1% |
| vllmw4_b1 | 4.71 | 4.46 | 0.25 | 399 | 15 | other 67%, gemm 16%, attention 11%, norm 3% |
| vllmw4_b128 | 20.84 | 20.57 | 0.27 | 463 | 15 | attention 60%, other 34%, gemm 4%, elementwise/copy 2% |
| vllmw4_b16 | 6.24 | 5.98 | 0.27 | 463 | 15 | other 52%, attention 29%, gemm 12%, elementwise/copy 4% |
| vllmw4_b256 | 25.98 | 25.71 | 0.27 | 463 | 15 | attention 49%, other 45%, gemm 3%, elementwise/copy 2% |
| vllmw4_b64 | 12.17 | 11.90 | 0.27 | 461 | 15 | attention 54%, other 35%, gemm 7%, elementwise/copy 3% |


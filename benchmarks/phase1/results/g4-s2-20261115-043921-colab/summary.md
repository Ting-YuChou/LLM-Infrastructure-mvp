# Phase 1 results: run g4-s2-20261115-043921-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| install_nsys | ok | 0 |
| download_model | ok | 50 |
| install_vllm | ok | 778 |
| cuda129 | ok | 19 |
| tests | ok | 436 |
| e2e | ok | 224 |
| environment | ok | 2 |

## Environment

```
run_id: g4-s2-20261115-043921-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA RTX PRO 6000 Blackwell Server Edition, 580.82.07, 97887 MiB, 2430 MHz, 12481 MHz, 600.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
sm_120, 188 SMs, 101376 B shared memory per block, L2 128 MiB, launch tables: sm120
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## Tests

```
1449 passed, 1 warning in 433.74s (0:07:13)
```

## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_a100tab | paged | 1 | 128 | 256 | 4.25 | 235 | - | - | - | - |
| awq_a100tab | paged | 16 | 1024 | 256 | 6.02 | 2,658 | - | - | - | - |
| awq_a100tab | paged | 32 | 1024 | 256 | 8.38 | 3,818 | - | - | - | - |
| awq_a100tab | paged | 64 | 1024 | 256 | 12.53 | 5,108 | - | - | - | - |
| awq_a100tab | paged | 128 | 1024 | 256 | 21.32 | 6,003 | - | - | - | - |
| awq_a100tab | paged | 256 | 512 | 256 | 28.50 | 8,983 | - | - | - | - |
| awq_full | paged | 1 | 128 | 256 | 3.98 | 251 | - | - | - | - |
| awq_full | paged | 16 | 1024 | 256 | 5.75 | 2,783 | - | - | - | - |
| awq_full | paged | 32 | 1024 | 256 | 7.78 | 4,113 | - | - | - | - |
| awq_full | paged | 64 | 1024 | 256 | 12.27 | 5,214 | - | - | - | - |
| awq_full | paged | 128 | 1024 | 256 | 21.33 | 6,001 | - | - | - | - |
| awq_full | paged | 256 | 512 | 256 | 28.84 | 8,878 | - | - | - | - |
| bf16_full | paged | 1 | 128 | 256 | 10.63 | 94 | - | - | - | - |
| bf16_full | paged | 16 | 1024 | 256 | 12.67 | 1,263 | - | - | - | - |
| bf16_full | paged | 32 | 1024 | 256 | 15.62 | 2,049 | - | - | - | - |
| bf16_full | paged | 64 | 1024 | 256 | 20.43 | 3,133 | - | - | - | - |
| bf16_full | paged | 128 | 1024 | 256 | 26.50 | 4,831 | - | - | - | - |
| bf16_full | paged | 256 | 512 | 256 | 34.13 | 7,500 | - | - | - | - |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_full_b1 | 4.13 | 3.95 | 0.18 | 330 | 2 | gemm 89%, attention 6%, norm 3%, rope 1% |
| nano_awq_full_b256 | 26.71 | 26.52 | 0.19 | 300 | 2 | attention 51%, gemm 47%, norm 1%, activation 0% |
| nano_awq_full_b32 | 7.54 | 7.37 | 0.17 | 330 | 2 | gemm 53%, attention 44%, norm 2%, rope 1% |
| nano_awq_full_b64 | 11.77 | 11.61 | 0.16 | 300 | 2 | attention 55%, gemm 42%, norm 1%, rope 1% |


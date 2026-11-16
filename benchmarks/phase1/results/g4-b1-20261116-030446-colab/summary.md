# Phase 1 results: run g4-b1-20261116-030446-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| install_nsys | ok | 0 |
| download_model | ok | 71 |
| install_vllm | ok | 76 |
| cuda129 | ok | 18 |
| tests | ok | 81 |
| tune | ok | 111 |
| environment | ok | 3 |

## Environment

```
run_id: g4-b1-20261116-030446-colab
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
488 passed in 79.62s (0:01:19)
```


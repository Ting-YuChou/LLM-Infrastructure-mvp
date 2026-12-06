# Phase 1 results: run a100-ctl-20261115-054113-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| tests | ok | 1016 |
| golden | ok | 4 |
| e2e | ok | 175 |
| environment | ok | 4 |

## Environment

```
run_id: a100-ctl-20261115-054113-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA A100-SXM4-40GB, 580.82.07, 40960 MiB, 1410 MHz, 1215 MHz, 400.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
sm_80, 108 SMs, 166912 B shared memory per block, L2 40 MiB, launch tables: a100
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## Tests

```
1449 passed, 1 warning in 1014.13s (0:16:54)
```

## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_full | paged | 1 | 128 | 256 | 5.14 | 194 | - | - | - | - |
| awq_full | paged | 16 | 1024 | 256 | 7.12 | 2,248 | - | - | - | - |
| awq_full | paged | 64 | 1024 | 256 | 15.18 | 4,217 | - | - | - | - |
| awq_full | paged | 128 | 1024 | 256 | 26.20 | 4,886 | - | - | - | - |
| awq_full | paged | 256 | 512 | 256 | 36.53 | 7,009 | - | - | - | - |
| awq_graph | paged | 1 | 128 | 256 | 5.37 | 186 | - | - | - | - |
| awq_graph | paged | 16 | 1024 | 256 | 7.54 | 2,123 | - | - | - | - |
| awq_graph | paged | 64 | 1024 | 256 | 16.19 | 3,953 | - | - | - | - |
| awq_graph | paged | 128 | 1024 | 256 | 29.41 | 4,352 | - | - | - | - |
| awq_graph | paged | 256 | 512 | 256 | 41.33 | 6,194 | - | - | - | - |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_full_b1 | 5.21 | 5.16 | 0.05 | 330 | 2 | gemm 84%, attention 8%, norm 4%, rope 2% |


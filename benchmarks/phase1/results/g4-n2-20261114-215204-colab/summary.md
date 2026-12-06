# Phase 1 results: run g4-n2-20261114-215204-colab

## Steps

| step | rc | seconds |
|---|---:|---:|
| install_nsys | ok | 0 |
| install_vllm | ok | 69 |
| download_model | ok | 72 |
| cuda129 | ok | 29 |
| e2e | ok | 811 |
| environment | ok | 1 |

## Environment

```
run_id: g4-n2-20261114-215204-colab
name, driver_version, memory.total [MiB], clocks.max.sm [MHz], clocks.max.memory [MHz], power.limit [W]
NVIDIA RTX PRO 6000 Blackwell Server Edition, 580.82.07, 97887 MiB, 2430 MHz, 12481 MHz, 600.00 W
RmProfilingAdminOnly: 1
vllm 0.19.1 | torch 2.10.0+cu128 cuda 12.8 | triton 3.6.0
CUDA_HOME=/usr/local/cuda-12.8; nvcc: Build cuda_12.8.r12.8/compiler.35583870_0
NVIDIA Nsight Systems version 2025.3.1.0
Version 2025.3.1.0 (build 36398880) (public-release)
```

## End to end decode (nano_vllm vs vLLM CUDA graph)

| nano config | path | batch | in | out | nano ms/step | nano tok/s | vLLM | vLLM ms/step | vLLM tok/s | nano / vLLM time |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| awq_graph | paged | 1 | 128 | 256 | 4.43 | 226 | awq_marlin | 4.73 | 211 | 0.93x |
| awq_graph | paged | 16 | 1024 | 256 | 6.20 | 2,581 | awq_marlin | 6.33 | 2,529 | 0.98x |
| awq_graph | paged | 64 | 1024 | 256 | 12.83 | 4,987 | awq_marlin | 12.58 | 5,087 | 1.02x |
| awq_graph | paged | 128 | 1024 | 256 | 22.61 | 5,661 | awq_marlin | 21.76 | 5,882 | 1.04x |
| awq_graph | paged | 256 | 512 | 256 | 30.43 | 8,413 | awq_marlin | 28.01 | 9,139 | 1.09x |
| bf16_graph | paged | 1 | 128 | 256 | 10.89 | 92 | bf16 | 11.25 | 89 | 0.97x |
| bf16_graph | paged | 16 | 1024 | 256 | 13.00 | 1,231 | bf16 | 13.42 | 1,192 | 0.97x |
| bf16_graph | paged | 64 | 1024 | 256 | 20.98 | 3,051 | bf16 | 20.61 | 3,105 | 1.02x |
| bf16_graph | paged | 128 | 1024 | 256 | 27.88 | 4,592 | bf16 | 26.54 | 4,822 | 1.05x |
| bf16_graph | paged | 256 | 512 | 256 | 36.12 | 7,087 | bf16 | 33.88 | 7,556 | 1.07x |

## Where a nano decode step goes (nsys)

| capture | ms/step | GPU busy ms | GPU idle ms | kernels/step | launch calls/step | top kernel categories |
|---|---:|---:|---:|---:|---:|---|
| nano_awq_graph_b1 | 4.57 | 4.16 | 0.41 | 332 | 2 | gemm 90%, attention 5%, norm 3%, rope 1% |
| nano_awq_graph_b16 | 6.30 | 5.83 | 0.48 | 332 | 2 | gemm 67%, attention 29%, norm 2%, rope 1% |
| nano_awq_graph_b64 | 12.48 | 11.79 | 0.69 | 332 | 2 | attention 55%, gemm 42%, norm 1%, rope 1% |
| vllmw4_b1 | 4.71 | 4.46 | 0.25 | 398 | 15 | other 67%, gemm 16%, attention 11%, norm 3% |
| vllmw4_b16 | 6.26 | 5.99 | 0.26 | 463 | 15 | other 52%, attention 29%, gemm 12%, elementwise/copy 4% |
| vllmw4_b64 | 12.16 | 11.89 | 0.26 | 461 | 15 | attention 54%, other 35%, gemm 7%, elementwise/copy 3% |


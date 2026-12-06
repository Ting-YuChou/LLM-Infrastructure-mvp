# Run s5a-20261122-183559-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 81 |
| download_bf16 | 0 | 83 |
| install_venv | 0 | 361 |
| nano_deps | 0 | 14 |
| tests | 0 | 386 |
| kbench | 0 | 20 |
| prefill | 0 | 161 |
| serve | 0 | 569 |
| environment | 0 | 5 |

## Tests on the GPU

```text
264 passed in 383.71s (0:06:23)
```

## The Gated DeltaNet prefill kernels alone (one layer, eager)

| value columns a program | num_warps | matches the reference, fp32 | bf16 |
|---|---|---|---|
| 4 | 1 | True | True |
| 8 | 1 | True | True |
| 16 | 1 | True | True |

The delta rule's CUDA kernel:

| state rows a thread | computing warps | moving warps | tokens a slot | matches the reference, fp32 | bf16 |
|---|---|---|---|---|---|
| 32 | 1 | 1 | 8 | True | True |
| 32 | 1 | 2 | 8 | True | True |
| 32 | 2 | 1 | 16 | True | True |
| 32 | 2 | 2 | 16 | True | True |
| 32 | 4 | 1 | 16 | True | True |
| 16 | 1 | 1 | 8 | True | True |
| 16 | 2 | 1 | 16 | True | True |
| 16 | 4 | 1 | 16 | True | True |
| 64 | 1 | 1 | 16 | True | True |
| 64 | 1 | 2 | 16 | True | True |
| 64 | 2 | 1 | 16 | True | True |

ms: the inputs' launches, the output norm's, then the rule's (with its output norm) per build (columns:warps; cuda rows:warps:movers:tokens)

| sequences | tokens | inputs | norm | 4:1 | 8:1 | 16:1 | cuda 16:1:1:8 | cuda 16:2:1:16 | cuda 16:4:1:16 | cuda 32:1:1:8 | cuda 32:1:2:8 | cuda 32:2:1:16 | cuda 32:2:2:16 | cuda 32:4:1:16 | cuda 64:1:1:16 | cuda 64:1:2:16 | cuda 64:2:1:16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.123 | 0.043 | 1.182 | 1.348 | 1.633 | 2.423 | 1.768 | 1.495 | 1.865 | 1.936 | 1.938 | 1.946 | 2.350 | 0.773 | 1.209 | 1.052 |
| 1 | 4352 | 0.328 | 0.100 | 3.921 | 4.577 | 5.499 | 7.929 | 5.768 | 6.259 | 6.082 | 6.326 | 6.329 | 6.359 | 7.691 | 3.217 | 5.051 | 4.403 |
| 2 | 4352 | 0.629 | 0.204 | 6.685 | 6.071 | 6.883 | 15.094 | 11.676 | 10.666 | 12.407 | 12.627 | 10.788 | 10.721 | 11.007 | 6.055 | 7.855 | 6.692 |
| 4 | 2048 | 0.595 | 0.191 | 6.112 | 4.284 | 4.408 | 11.959 | 11.226 | 10.070 | 11.038 | 11.806 | 9.307 | 10.027 | 8.768 | 5.236 | 7.732 | 5.252 |
| 8 | 1024 | 0.594 | 0.191 | 5.636 | 4.020 | 3.596 | 11.855 | 10.494 | 9.263 | 9.589 | 10.909 | 8.806 | 8.903 | 8.768 | 3.996 | 6.222 | 5.166 |
| 16 | 272 | 0.328 | 0.102 | 3.329 | 2.048 | 1.773 | 6.297 | 5.586 | 4.932 | 5.059 | 5.781 | 4.699 | 4.727 | 4.337 | 2.174 | 3.244 | 2.508 |
| 64 | 128 | 0.601 | 0.191 | 6.918 | 3.866 | 3.057 | 11.830 | 10.565 | 9.315 | 9.472 | 10.842 | 8.825 | 8.872 | 8.151 | 4.081 | 6.323 | 4.786 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 0.106 | 9705 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 32:1:1:8 | 0.118 | 8679 | 1 | 53733 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 0.105 | 9712 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 32:1:1:8 | 0.118 | 8702 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 0.411 | 10590 | 3 | 53733 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 32:1:1:8 | 0.464 | 9389 | 3 | 53733 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 0.385 | 11315 | 1 | 52549 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 32:1:1:8 | 0.433 | 10053 | 1 | 52549 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1.649 | 10557 | 9 | 53398 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 32:1:1:8 | 1.871 | 9304 | 9 | 53398 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 1.455 | 11967 | 3 | 52015 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 32:1:1:8 | 1.707 | 10197 | 3 | 52015 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1.401 | 11692 | 8 | 52217 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 32:1:1:8 | 1.681 | 9748 | 8 | 52217 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 1.176 | 13928 | 2 | 50833 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 32:1:1:8 | 1.443 | 11353 | 2 | 50833 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing | of the attention: its kernel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 88 | 4 | 24 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | rule 8:1, 1+ 32:1:1:8 | 88 | 5 | 36 | 4 | 4 | 8 | 5 | 6 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 89 | 5 | 24 | 4 | 5 | 8 | 6 | 5 | 20 | 2 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | rule 8:1, 1+ 32:1:1:8 | 88 | 5 | 36 | 4 | 4 | 8 | 5 | 5 | 19 | 2 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | kernel 8:1 | 303 | 17 | 99 | 11 | 29 | 25 | 18 | 15 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 2048 | rule 8:1, 1+ 32:1:1:8 | 303 | 17 | 150 | 12 | 29 | 25 | 18 | 15 | 39 | 22 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | kernel 8:1 | 257 | 10 | 96 | 5 | 22 | 13 | 12 | 9 | 20 | 18 |
| nano_w4a_triton_cuda | 1 | 4352 | 8192 | rule 8:1, 1+ 32:1:1:8 | 256 | 11 | 147 | 4 | 22 | 13 | 11 | 9 | 19 | 18 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | kernel 8:1 | 1185 | 55 | 404 | 35 | 108 | 81 | 61 | 51 | 173 | 84 |
| nano_w4a_triton_cuda | 4 | 4352 | 2048 | rule 8:1, 1+ 32:1:1:8 | 1185 | 55 | 626 | 35 | 107 | 80 | 61 | 50 | 173 | 83 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | kernel 8:1 | 964 | 39 | 352 | 13 | 82 | 46 | 41 | 30 | 58 | 68 |
| nano_w4a_triton_cuda | 4 | 4352 | 8192 | rule 8:1, 1+ 32:1:1:8 | 957 | 39 | 609 | 13 | 81 | 46 | 42 | 30 | 59 | 68 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1099 | 50 | 277 | 32 | 47 | 73 | 56 | 47 | 153 | 26 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | rule 8:1, 1+ 32:1:1:8 | 1101 | 51 | 572 | 33 | 47 | 74 | 57 | 47 | 155 | 26 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 891 | 34 | 182 | 9 | 29 | 37 | 36 | 26 | 39 | 18 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | rule 8:1, 1+ 32:1:1:8 | 874 | 34 | 471 | 9 | 28 | 38 | 36 | 26 | 39 | 17 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_base | warmup | True | 498.4 | 682.14 | 1626.37 | 8.02 | 181.90 | 21.30 | 2021.54 |
| nano_w4a_base | w1_c1 | True | 160.0 | 34.26 | 46.77 | 6.12 | 6.66 | 6.12 | 1595.84 |
| nano_w4a_base | w1_c4 | True | 569.0 | 69.29 | 320.84 | 6.52 | 7.06 | 6.53 | 1734.36 |
| nano_w4a_base | w1_c16 | True | 1389.9 | 460.51 | 1404.92 | 8.04 | 47.81 | 8.35 | 2590.88 |
| nano_w4a_base | w1_c64 | True | 1922.0 | 742.62 | 5686.59 | 15.47 | 186.62 | 34.64 | 9530.77 |
| nano_w4a_base | w1u_c1 | True | 142.6 | 117.81 | 136.13 | 6.12 | 6.46 | 6.12 | 895.40 |
| nano_w4a_base | w1u_c16 | True | 812.6 | 546.43 | 1518.55 | 8.03 | 181.75 | 14.93 | 2505.41 |
| nano_w4a_base | w2b | True | 567.3 | 280.69 | 4910.37 | 9.16 | 200.24 | 19.94 | 2815.69 |
| nano_w4a_share | warmup | True | 505.7 | 683.38 | 1563.63 | 8.01 | 182.29 | 21.27 | 1991.77 |
| nano_w4a_share | w1_c1 | True | 160.1 | 33.47 | 45.64 | 6.12 | 6.66 | 6.12 | 1595.23 |
| nano_w4a_share | w1_c4 | True | 588.3 | 70.98 | 80.22 | 6.52 | 7.10 | 6.53 | 1735.30 |
| nano_w4a_share | w1_c16 | True | 1427.9 | 159.14 | 1415.16 | 8.04 | 46.55 | 8.33 | 2428.76 |
| nano_w4a_share | w1_c64 | True | 1923.3 | 742.54 | 5702.78 | 15.48 | 187.19 | 34.65 | 9542.66 |
| nano_w4a_share | w1u_c1 | True | 142.6 | 117.04 | 138.31 | 6.12 | 6.46 | 6.12 | 894.44 |
| nano_w4a_share | w1u_c16 | True | 810.7 | 547.23 | 1551.21 | 8.03 | 181.18 | 14.92 | 2504.41 |
| nano_w4a_share | w2b | True | 568.2 | 144.99 | 5307.05 | 9.17 | 202.18 | 20.12 | 2743.90 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_base_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_base_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_base_w2b | 835590 | 563184 | 67.4% | 138 | 410 | 410 | 241 / 241 |
| nano_w4a_share_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_share_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_share_w2b | 835590 | 559088 | 66.9% | 137 | 410 | 410 | 241 / 241 |

## What each server logged

### nano_w4a_base

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_share

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```


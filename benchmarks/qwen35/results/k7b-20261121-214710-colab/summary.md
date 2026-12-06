# Run k7b-20261121-214710-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 0 | 122 |
| nano | 0 | 173 |
| prefill | 0 | 237 |
| serve | 0 | 563 |
| environment | 0 | 4 |

## Tests on the GPU

```text
174 passed in 120.56s (0:02:00)
```

## nano_vllm against transformers

| | |
|---|---|
| model | Qwen3.5-9B |
| hf_class | Qwen3_5ForConditionalGeneration |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.987793 |
| max_abs_logit_diff | 8.414062 |
| mean_abs_logit_diff | 0.022904 |
| kl_hf_to_nano | 0.000643 |
| hf_forward_s | 2.370000 |
| nano_forward_s | 4.740000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 113 |
| paged_triton_cuda_prefill_top1 | 0.994792 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.024887 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.024486 |
| greedy_engine_triton_cuda_same_as_static | 36 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 0.100 | 10191 | 1 | 35260 |
| nano_bf16_triton_cuda | 1 | 1024 | 2048 | groups | 0.152 | 6754 | 1 | 34290 |
| nano_bf16_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 0.101 | 10181 | 1 | 34843 |
| nano_bf16_triton_cuda | 1 | 1024 | 8192 | groups | 0.151 | 6763 | 1 | 32911 |
| nano_bf16_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1.380 | 11871 | 8 | 33724 |
| nano_bf16_triton_cuda | 16 | 1024 | 2048 | groups | 2.103 | 7792 | 8 | 32396 |
| nano_bf16_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 1.259 | 13013 | 2 | 33248 |
| nano_bf16_triton_cuda | 16 | 1024 | 8192 | groups | 1.936 | 8462 | 2 | 30589 |
| nano_bf16_triton_cuda | 64 | 1024 | 2048 | kernel 8:1 | 5.565 | 11776 | 32 | 29003 |
| nano_bf16_triton_cuda | 64 | 1024 | 2048 | groups | 8.431 | 7773 | 32 | 27213 |
| nano_bf16_triton_cuda | 64 | 1024 | 8192 | kernel 8:1 | 5.053 | 12970 | 8 | 28518 |
| nano_bf16_triton_cuda | 64 | 1024 | 8192 | groups | 7.765 | 8439 | 8 | 25508 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 2048 | kernel 8:1 | 3.311 | 11633 | 19 | 29003 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 2048 | groups | 5.728 | 6724 | 19 | 27213 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 8192 | kernel 8:1 | 3.044 | 12655 | 5 | 28518 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 8192 | groups | 5.303 | 7264 | 5 | 25508 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 2048 | kernel 8:1 | 67 | 5 | 28 | 4 | 11 | 9 | 5 | 4 |
| 1 | 1024 | 2048 | groups | 67 | 15 | 69 | 21 | 11 | 10 | 5 | 4 |
| 1 | 1024 | 8192 | kernel 8:1 | 67 | 5 | 28 | 4 | 11 | 9 | 5 | 4 |
| 1 | 1024 | 8192 | groups | 67 | 15 | 68 | 21 | 11 | 10 | 5 | 4 |
| 16 | 1024 | 2048 | kernel 8:1 | 943 | 50 | 278 | 30 | 126 | 88 | 56 | 46 |
| 16 | 1024 | 2048 | groups | 942 | 205 | 746 | 250 | 126 | 90 | 56 | 42 |
| 16 | 1024 | 8192 | kernel 8:1 | 864 | 35 | 206 | 8 | 96 | 43 | 36 | 25 |
| 16 | 1024 | 8192 | groups | 840 | 177 | 622 | 179 | 92 | 43 | 36 | 24 |
| 64 | 1024 | 2048 | kernel 8:1 | 3779 | 199 | 1108 | 118 | 503 | 348 | 222 | 181 |
| 64 | 1024 | 2048 | groups | 3775 | 822 | 2985 | 996 | 507 | 359 | 225 | 170 |
| 64 | 1024 | 8192 | kernel 8:1 | 3474 | 140 | 827 | 31 | 384 | 170 | 141 | 99 |
| 64 | 1024 | 8192 | groups | 3375 | 708 | 2492 | 718 | 371 | 173 | 144 | 97 |
| 64 | 256-1024 | 2048 | kernel 8:1 | 2228 | 118 | 718 | 69 | 280 | 205 | 130 | 108 |
| 64 | 256-1024 | 2048 | groups | 2216 | 825 | 3028 | 1005 | 280 | 211 | 133 | 108 |
| 64 | 256-1024 | 8192 | kernel 8:1 | 2036 | 82 | 569 | 20 | 207 | 104 | 85 | 62 |
| 64 | 256-1024 | 8192 | groups | 1979 | 575 | 2145 | 743 | 200 | 105 | 86 | 62 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 13.03 | 13.02 | 77 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 12.77 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 15.47 | 15.46 | 1034 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 14.67 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 21.68 | 21.67 | 2952 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 19.21 ms |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | warmup | True | 419.9 | 672.54 | 1591.04 | 14.95 | 179.80 | 27.14 | 2374.19 |
| nano_bf16 | w1_c1 | True | 73.9 | 107.90 | 131.99 | 13.15 | 13.33 | 13.15 | 3461.53 |
| nano_bf16 | w1_c4 | True | 264.4 | 283.44 | 426.95 | 13.56 | 13.97 | 14.05 | 3866.33 |
| nano_bf16 | w1_c16 | True | 779.3 | 540.86 | 1507.72 | 14.98 | 178.06 | 18.11 | 5221.22 |
| nano_bf16 | w1_c64 | True | 1502.3 | 733.78 | 6013.43 | 20.85 | 184.67 | 39.59 | 10834.11 |
| nano_bf16 | w1u_c1 | True | 71.7 | 111.14 | 133.64 | 13.15 | 13.40 | 13.15 | 1781.40 |
| nano_bf16 | w1u_c16 | True | 614.3 | 542.71 | 1492.36 | 14.98 | 179.48 | 21.22 | 3302.39 |
| nano_bf16_mbt8192 | warmup | True | 450.2 | 1051.79 | 1360.67 | 14.95 | 48.97 | 19.32 | 2253.06 |
| nano_bf16_mbt8192 | w1_c1 | True | 73.9 | 107.76 | 129.90 | 13.15 | 13.38 | 13.15 | 3461.03 |
| nano_bf16_mbt8192 | w1_c4 | True | 268.0 | 351.30 | 392.81 | 13.56 | 13.89 | 13.57 | 3810.83 |
| nano_bf16_mbt8192 | w1_c16 | True | 797.5 | 995.95 | 1327.00 | 14.98 | 16.37 | 16.23 | 5133.15 |
| nano_bf16_mbt8192 | w1_c64 | True | 1566.7 | 1906.37 | 5456.56 | 20.84 | 630.61 | 32.92 | 10349.74 |
| nano_bf16_mbt8192 | w1u_c1 | True | 71.8 | 110.60 | 129.98 | 13.15 | 13.44 | 13.15 | 1780.87 |
| nano_bf16_mbt8192 | w1u_c16 | True | 634.8 | 963.36 | 1356.41 | 14.98 | 75.77 | 17.80 | 3215.85 |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 28939 blocks (463024 tokens, 14.13 GiB); 17.53 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.74, allocated 16.69), activation peak 0.24 GiB for 2048 tokens (allocated before: 16.69 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```

### nano_bf16_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 27505 blocks (440080 tokens, 13.43 GiB); 17.53 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.74, allocated 16.69), activation peak 0.94 GiB for 8192 tokens (allocated before: 16.69 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```


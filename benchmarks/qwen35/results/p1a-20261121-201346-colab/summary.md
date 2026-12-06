# Run p1a-20261121-201346-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_bf16 | 0 | 77 |
| install_venv | 0 | 80 |
| nano_deps | 0 | 13 |
| tests | 1 | 145 |
| kbench | 0 | 58 |
| nano | 0 | 186 |
| prefill | 0 | 533 |
| nsys | 0 | 63 |
| serve | 0 | 614 |
| environment | 0 | 4 |
| summarize | 1 | 0 |

## Tests on the GPU

```text
1 failed, 159 passed in 143.28s (0:02:23)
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
| hf_forward_s | 2.390000 |
| nano_forward_s | 4.820000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 113 |
| paged_triton_cuda_prefill_top1 | 0.994792 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.025264 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.024478 |
| greedy_engine_triton_cuda_same_as_static | 24 |

## Kernels alone (24 layers' launches as one CUDA graph)

| kernel | batch | num_warps | ms/step | us/launch | state GB/s | of 1555 GB/s |
|---|---|---|---|---|---|---|
| gdn_decode | 1 | 1 | 3.218 | 134.1 | 31 | 2% |
| gdn_decode | 1 | 2 | 2.524 | 105.2 | 40 | 3% |
| gdn_decode | 1 | 4 (default) | 0.464 | 19.3 | 217 | 14% |
| gdn_decode | 16 | 1 | 7.455 | 310.6 | 216 | 14% |
| gdn_decode | 16 | 2 | 6.032 | 251.3 | 267 | 17% |
| gdn_decode | 16 | 4 (default) | 1.513 | 63.0 | 1065 | 68% |
| gdn_decode | 64 | 1 | 23.599 | 983.3 | 273 | 18% |
| gdn_decode | 64 | 2 | 24.899 | 1037.4 | 259 | 17% |
| gdn_decode | 64 | 4 (default) | 5.247 | 218.6 | 1228 | 79% |

## One Gated DeltaNet layer's prefill, piece by piece (eager PyTorch operations, ms)

| sequences | tokens | conv1d | conv as taps | (max diff) | gdn_inputs | gdn_chunks | with TF32 | (max diff, relative) | two solves | one solve |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 0.185 | 0.220 | 0.062 | 0.414 | 3.036 | - | - | 0.579 | 0.553 |
| 2 | 1024 | 0.355 | 0.432 | 0.062 | 0.784 | 4.409 | - | - | 1.103 | 1.075 |
| 8 | 1024 | 1.386 | 1.628 | 0.062 | 2.755 | 14.735 | - | - | 3.322 | 3.294 |
| 64 | 128 | 1.118 | 1.393 | 0.062 | 2.439 | 11.998 | - | - | 3.322 | 3.295 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda | 1 | 1024 | 2048 | groups | 0.151 | 6776 | 1 | 34290 |
| nano_bf16_triton_cuda | 1 | 1024 | 2048 | single | 0.152 | 6757 | 1 | 34290 |
| nano_bf16_triton_cuda | 1 | 1024 | 8192 | groups | 0.151 | 6779 | 1 | 32911 |
| nano_bf16_triton_cuda | 1 | 1024 | 8192 | single | 0.151 | 6781 | 1 | 32911 |
| nano_bf16_triton_cuda | 16 | 1024 | 2048 | groups | 2.095 | 7822 | 8 | 32396 |
| nano_bf16_triton_cuda | 16 | 1024 | 2048 | single | 2.336 | 7015 | 8 | 32817 |
| nano_bf16_triton_cuda | 16 | 1024 | 8192 | groups | 1.921 | 8529 | 2 | 30589 |
| nano_bf16_triton_cuda | 16 | 1024 | 8192 | single | 2.264 | 7236 | 2 | 31438 |
| nano_bf16_triton_cuda | 64 | 1024 | 2048 | groups | 8.383 | 7818 | 32 | 27213 |
| nano_bf16_triton_cuda | 64 | 1024 | 2048 | single | 9.353 | 7007 | 32 | 28101 |
| nano_bf16_triton_cuda | 64 | 1024 | 8192 | groups | 7.697 | 8515 | 8 | 25508 |
| nano_bf16_triton_cuda | 64 | 1024 | 8192 | single | 9.058 | 7235 | 8 | 26722 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 2048 | groups | 5.703 | 6754 | 19 | 27213 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 2048 | single | 6.164 | 6249 | 19 | 28101 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 8192 | groups | 5.260 | 7323 | 5 | 25508 |
| nano_bf16_triton_cuda | 64 | 256-1024 | 8192 | single | 5.783 | 6661 | 5 | 26722 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 2048 | groups | 67 | 15 | 67 | 20 | 11 | 9 | 5 | 4 |
| 1 | 1024 | 2048 | single | 67 | 15 | 67 | 20 | 11 | 10 | 5 | 4 |
| 1 | 1024 | 8192 | groups | 67 | 15 | 67 | 21 | 11 | 9 | 5 | 4 |
| 1 | 1024 | 8192 | single | 67 | 15 | 68 | 21 | 11 | 10 | 5 | 4 |
| 16 | 1024 | 2048 | groups | 934 | 205 | 744 | 247 | 127 | 89 | 56 | 43 |
| 16 | 1024 | 2048 | single | 933 | 243 | 1076 | 314 | 128 | 89 | 56 | 44 |
| 16 | 1024 | 8192 | groups | 831 | 176 | 619 | 179 | 93 | 43 | 36 | 24 |
| 16 | 1024 | 8192 | single | 825 | 241 | 1072 | 288 | 92 | 43 | 36 | 25 |
| 64 | 1024 | 2048 | groups | 3742 | 819 | 2972 | 990 | 508 | 357 | 227 | 171 |
| 64 | 1024 | 2048 | single | 3740 | 964 | 4307 | 1257 | 510 | 357 | 225 | 172 |
| 64 | 1024 | 8192 | groups | 3330 | 706 | 2479 | 719 | 373 | 175 | 143 | 98 |
| 64 | 1024 | 8192 | single | 3301 | 968 | 4329 | 1164 | 369 | 176 | 145 | 99 |
| 64 | 256-1024 | 2048 | groups | 2198 | 817 | 3001 | 1005 | 284 | 214 | 134 | 109 |
| 64 | 256-1024 | 2048 | single | 2197 | 1092 | 4063 | 1151 | 284 | 214 | 134 | 107 |
| 64 | 256-1024 | 8192 | groups | 1952 | 571 | 2131 | 740 | 200 | 106 | 87 | 63 |
| 64 | 256-1024 | 8192 | single | 1944 | 926 | 3642 | 962 | 200 | 106 | 87 | 62 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 13.03 | 13.02 | 77 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 12.77 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 15.48 | 15.46 | 1034 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 14.67 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 21.71 | 21.69 | 2949 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 19.20 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 13.01 | 13.00 | 77 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 12.76 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 21.75 | 21.72 | 2943 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 19.20 ms |
| vllm_bf16_uncached | Qwen3.5-9B | 1 | 1024/16 | 13.68 | 13.75 | 73 | engine_step |
| vllm_bf16_uncached | Qwen3.5-9B | 16 | 1024/16 | 14.97 | 15.09 | 1069 | engine_step |
| vllm_bf16_uncached | Qwen3.5-9B | 64 | 1024/16 | 18.92 | 19.80 | 3382 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | warmup | True | 312.7 | 1085.54 | 2408.68 | 14.95 | 282.30 | 34.41 | 3210.71 |
| nano_bf16 | w1_c1 | True | 72.9 | 158.43 | 193.64 | 13.14 | 13.41 | 13.14 | 3509.70 |
| nano_bf16 | w1_c4 | True | 250.4 | 455.67 | 633.30 | 13.57 | 14.27 | 14.18 | 4071.68 |
| nano_bf16 | w1_c16 | True | 673.4 | 856.00 | 2305.35 | 14.97 | 278.65 | 20.06 | 6065.58 |
| nano_bf16 | w1_c64 | True | 1120.8 | 1190.70 | 9661.23 | 20.86 | 319.99 | 52.62 | 14646.00 |
| nano_bf16 | w1u_c1 | True | 69.8 | 161.08 | 184.48 | 13.14 | 13.37 | 13.14 | 1830.26 |
| nano_bf16 | w1u_c16 | True | 491.5 | 856.26 | 2319.97 | 14.96 | 280.85 | 25.12 | 4143.86 |
| nano_bf16_mbt8192 | warmup | True | 339.9 | 1906.60 | 2079.09 | 14.94 | 128.06 | 17.43 | 2990.90 |
| nano_bf16_mbt8192 | w1_c1 | True | 72.8 | 158.47 | 194.24 | 13.14 | 13.39 | 13.14 | 3509.87 |
| nano_bf16_mbt8192 | w1_c4 | True | 255.6 | 535.14 | 569.41 | 13.57 | 13.91 | 13.58 | 3998.78 |
| nano_bf16_mbt8192 | w1_c16 | True | 699.7 | 1838.27 | 2046.45 | 14.97 | 16.32 | 15.75 | 5834.49 |
| nano_bf16_mbt8192 | w1_c64 | True | 1212.1 | 3101.26 | 8469.76 | 20.85 | 1022.84 | 40.29 | 13406.00 |
| nano_bf16_mbt8192 | w1u_c1 | True | 69.8 | 161.55 | 195.65 | 13.14 | 13.36 | 13.14 | 1830.76 |
| nano_bf16_mbt8192 | w1u_c16 | True | 521.5 | 1820.86 | 2029.13 | 14.96 | 37.86 | 16.51 | 3909.18 |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 27149 blocks (434384 tokens, 13.26 GiB); 17.53 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.74, allocated 16.69), activation peak 1.11 GiB for 2048 tokens (allocated before: 16.69 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```

### nano_bf16_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22165 blocks (354640 tokens, 10.82 GiB); 17.53 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.74, allocated 16.69), activation peak 3.54 GiB for 8192 tokens (allocated before: 16.69 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```


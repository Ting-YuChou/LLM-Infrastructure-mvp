# Run k2c-20261122-023000-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_bf16 | 0 | 57 |
| install_venv | 0 | 496 |
| nano_deps | 0 | 13 |
| tests | 1 | 138 |
| kbench | 0 | 50 |
| nano | 0 | 188 |
| environment | 0 | 5 |

## Tests on the GPU

```text
1 failed, 110 passed in 135.97s (0:02:15)
```

## nano_vllm against transformers

| | |
|---|---|
| model | Qwen3.5-9B |
| hf_class | Qwen3_5ForConditionalGeneration |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.992188 |
| max_abs_logit_diff | 8.394531 |
| mean_abs_logit_diff | 0.022686 |
| kl_hf_to_nano | 0.000639 |
| hf_forward_s | 2.370000 |
| nano_forward_s | 4.650000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.992188 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.025679 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.023958 |
| greedy_engine_triton_cuda_same_as_static | 36 |

## Kernels alone (24 layers' launches as one CUDA graph)

| kernel | batch | num_warps | ms/step | us/launch | state GB/s | of 1555 GB/s |
|---|---|---|---|---|---|---|
| gdn_decode | 1 | 1 | 3.224 | 134.3 | 31 | 2% |
| gdn_decode | 1 | 2 | 2.533 | 105.5 | 40 | 3% |
| gdn_decode | 1 | 4 (default) | 0.465 | 19.4 | 217 | 14% |
| gdn_decode | 16 | 1 | 7.400 | 308.3 | 218 | 14% |
| gdn_decode | 16 | 2 | 6.046 | 251.9 | 266 | 17% |
| gdn_decode | 16 | 4 (default) | 1.511 | 63.0 | 1066 | 69% |
| gdn_decode | 64 | 1 | 23.564 | 981.8 | 273 | 18% |
| gdn_decode | 64 | 2 | 24.901 | 1037.6 | 259 | 17% |
| gdn_decode | 64 | 4 (default) | 5.245 | 218.6 | 1228 | 79% |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 14.26 | 14.25 | 70 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 13.99 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 17.55 | 17.53 | 912 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 16.12 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 23.94 | 23.93 | 2673 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 19.87 ms |


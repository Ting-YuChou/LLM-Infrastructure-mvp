# Run k2b-20261122-011500-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 1 | 1180 |
| kbench | 0 | 26 |
| nano | 0 | 286 |
| nsys | 0 | 155 |
| serve | 0 | 281 |
| quality | 0 | 37 |
| environment | 0 | 4 |

## Tests on the GPU

```text
20 failed, 1540 passed, 1 warning in 1177.42s (0:19:37)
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
| hf_forward_s | 2.390000 |
| nano_forward_s | 6.230000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_torch_torch_prefill_top1 | 0.994792 |
| paged_torch_torch_decode_top1 | 1.000000 |
| paged_torch_torch_mean_abs_logit_diff | 0.025943 |
| paged_torch_torch_decode_mean_abs_logit_diff | 0.023588 |
| greedy_engine_torch_torch_same_as_static | 36 |
| paged_triton_cuda_gdntorch_prefill_top1 | 0.992188 |
| paged_triton_cuda_gdntorch_decode_top1 | 1.000000 |
| paged_triton_cuda_gdntorch_mean_abs_logit_diff | 0.025755 |
| paged_triton_cuda_gdntorch_decode_mean_abs_logit_diff | 0.024262 |
| greedy_engine_triton_cuda_gdntorch_same_as_static | 75 |
| paged_triton_triton_prefill_top1 | 0.992188 |
| paged_triton_triton_decode_top1 | 1.000000 |
| paged_triton_triton_mean_abs_logit_diff | 0.025790 |
| paged_triton_triton_decode_mean_abs_logit_diff | 0.024405 |
| greedy_engine_triton_triton_same_as_static | 36 |
| paged_triton_cuda_prefill_top1 | 0.992188 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.025679 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.023958 |
| greedy_engine_triton_cuda_same_as_static | 36 |

## Kernels alone (24 layers' launches as one CUDA graph)

| kernel | batch | num_warps | ms/step | us/launch | state GB/s | of 1555 GB/s |
|---|---|---|---|---|---|---|
| gdn_decode | 1 | 1 | 3.427 | 142.8 | 29 | 2% |
| gdn_decode | 1 | 2 | 2.492 | 103.8 | 40 | 3% |
| gdn_decode | 1 | 4 (default) | 0.383 | 16.0 | 263 | 17% |
| gdn_decode | 16 | 1 | 7.652 | 318.8 | 210 | 14% |
| gdn_decode | 16 | 2 | 6.040 | 251.7 | 267 | 17% |
| gdn_decode | 16 | 4 (default) | 1.513 | 63.0 | 1064 | 68% |
| gdn_decode | 64 | 1 | 23.571 | 982.1 | 273 | 18% |
| gdn_decode | 64 | 2 | 24.859 | 1035.8 | 259 | 17% |
| gdn_decode | 64 | 4 (default) | 5.248 | 218.7 | 1228 | 79% |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_torch_torch | Qwen3.5-9B | 1 | 128/128 | 19.79 | 19.78 | 51 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 19.45 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 16 | 1024/128 | 54.14 | 54.10 | 296 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 51.90 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 64 | 1024/128 | 160.37 | 160.33 | 399 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 152.06 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 1 | 128/128 | 17.45 | 17.44 | 57 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 17.10 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 16 | 1024/128 | 27.06 | 27.03 | 591 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 25.29 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 64 | 1024/128 | 53.53 | 53.49 | 1196 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 46.81 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/128 | 14.59 | 14.58 | 69 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 14.29 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 16 | 1024/128 | 17.41 | 17.39 | 919 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 15.90 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 64 | 1024/128 | 24.06 | 24.04 | 2660 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 19.86 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 14.27 | 14.26 | 70 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 13.98 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 17.59 | 17.58 | 910 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 16.13 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 24.05 | 24.03 | 2662 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 19.88 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 1 | 128/128 | 17.46 | 17.46 | 57 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 17.10 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 64 | 1024/128 | 53.53 | 53.49 | 1196 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 46.78 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 14.27 | 14.26 | 70 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 13.97 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 24.01 | 23.99 | 2666 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 19.86 ms |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | warmup | True | 240.7 | 1488.82 | 3244.39 | 16.87 | 401.29 | 43.62 | 4187.38 |
| nano_bf16 | w1_c1 | True | 66.3 | 199.13 | 229.69 | 14.35 | 14.56 | 14.35 | 3859.02 |
| nano_bf16 | w1_c4 | True | 222.0 | 611.56 | 758.20 | 14.99 | 15.40 | 15.68 | 4606.61 |
| nano_bf16 | w1_c16 | True | 550.4 | 1239.01 | 3147.30 | 16.91 | 392.11 | 23.73 | 7413.80 |
| nano_bf16 | w1_c64 | True | 890.2 | 1603.29 | 12942.14 | 23.04 | 410.60 | 66.03 | 18460.84 |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| nano_bf16 | Qwen3.5-9B | 8.305 | reference |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 28335 blocks (453360 tokens, 13.84 GiB); 17.54 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.75, allocated 16.69), activation peak 0.52 GiB for 2048 tokens (allocated before: 16.68 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.8 s
```


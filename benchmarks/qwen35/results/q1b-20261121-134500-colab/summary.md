# Run q1b-20261121-134500-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 8 |
| tests | 0 | 1197 |
| nano | 0 | 122 |
| serve | 0 | 374 |
| quality | 0 | 344 |
| environment | 0 | 4 |

## Tests on the GPU

```text
1525 passed, 1 warning in 1195.35s (0:19:55)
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
| hf_forward_s | 2.400000 |
| nano_forward_s | 6.240000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_torch_torch_prefill_top1 | 0.994792 |
| paged_torch_torch_decode_top1 | 1.000000 |
| paged_torch_torch_mean_abs_logit_diff | 0.025943 |
| greedy_engine_torch_torch_same_as_static | 24 |
| paged_triton_triton_prefill_top1 | 0.992188 |
| paged_triton_triton_decode_top1 | 1.000000 |
| paged_triton_triton_mean_abs_logit_diff | 0.025703 |
| greedy_engine_triton_triton_same_as_static | 75 |
| paged_triton_cuda_prefill_top1 | 0.992188 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.025755 |
| greedy_engine_triton_cuda_same_as_static | 75 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_torch_torch | Qwen3.5-9B | 1 | 128/32 | 58.78 | 58.06 | 17 | nano eager, attention torch, linear torch |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/32 | 65.08 | 64.89 | 15 | nano eager, attention triton, linear triton |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/32 | 51.86 | 51.17 | 19 | nano eager, attention triton, linear cuda |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | smoke | True | 14.9 | 155.30 | 236.52 | 65.28 | 71.04 | 63.70 | 2129.57 |
| nano_bf16 | warmup | True | 135.1 | 1580.70 | 3440.23 | 68.40 | 427.24 | 93.29 | 7339.57 |
| nano_bf16 | w1_c1 | True | 15.1 | 263.10 | 275.91 | 65.47 | 72.92 | 65.48 | 16955.96 |
| nano_bf16 | w1_c16 | True | 196.1 | 1334.29 | 3421.24 | 68.99 | 414.60 | 75.69 | 20801.01 |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| vllm_bf16 | Qwen3.5-9B | 8.309 | reference |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.695 | 89.86% vs vllm_bf16 |
| nano_bf16 | Qwen3.5-9B | 8.305 | 98.72% vs vllm_bf16 |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 28398 blocks (454368 tokens, 13.87 GiB); 17.54 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.75, allocated 16.69), activation peak 0.52 GiB for 2048 tokens (allocated before: 16.68 GiB)
INFO:src.serving.nano_vllm.core:nano-vLLM: hybrid models run eagerly for now (no CUDA graphs)
```


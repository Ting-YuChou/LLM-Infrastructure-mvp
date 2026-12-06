# Run k1b-20261121-144500-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 0 | 355 |
| nano | 0 | 101 |
| serve | 0 | 312 |
| quality | 0 | 38 |
| environment | 0 | 16 |

## Tests on the GPU

```text
152 passed, 1 warning in 352.75s (0:05:52)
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
| hf_forward_s | 2.360000 |
| nano_forward_s | 6.260000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_torch_torch_prefill_top1 | 0.994792 |
| paged_torch_torch_decode_top1 | 1.000000 |
| paged_torch_torch_mean_abs_logit_diff | 0.025943 |
| greedy_engine_torch_torch_same_as_static | 36 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_torch_torch | Qwen3.5-9B | 64 | 1024/32 | error: StatisticsError: fmean requires at least one data point | | | |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | smoke | True | 49.1 | 89.31 | 151.57 | 17.50 | 19.49 | 17.49 | 631.55 |
| nano_bf16 | warmup | True | 212.4 | 1489.19 | 3187.27 | 26.30 | 407.41 | 52.90 | 4729.36 |
| nano_bf16 | w1_c1 | True | 54.9 | 194.82 | 212.51 | 17.50 | 17.71 | 17.50 | 4658.17 |
| nano_bf16 | w1_c16 | True | 414.3 | 1240.06 | 3238.58 | 26.32 | 399.52 | 33.22 | 9864.97 |
| nano_bf16 | w1_c64 | True | 642.0 | 1645.65 | 13309.61 | 52.31 | 421.82 | 93.15 | 25396.26 |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| hf_bf16 | Qwen3.5-9B | 8.304 | reference |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.39 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 27603 blocks (441648 tokens, 13.48 GiB); 17.54 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.75, allocated 16.69), activation peak 0.52 GiB for 2048 tokens (allocated before: 16.68 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 1.3 s
```


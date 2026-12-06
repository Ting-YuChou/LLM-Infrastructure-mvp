# Run k8a-20261122-040000-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_bf16 | 0 | 61 |
| install_venv | 0 | 270 |
| nano_deps | 0 | 13 |
| tests | 0 | 142 |
| nano | 0 | 262 |
| nsys | 1 | 102 |
| serve | 0 | 261 |
| environment | 0 | 4 |

## Tests on the GPU

```text
133 passed in 138.96s (0:02:18)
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
| hf_forward_s | 2.330000 |
| nano_forward_s | 4.870000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_normtorch_prefill_top1 | 0.992188 |
| paged_triton_cuda_normtorch_decode_top1 | 1.000000 |
| paged_triton_cuda_normtorch_mean_abs_logit_diff | 0.025679 |
| paged_triton_cuda_normtorch_decode_mean_abs_logit_diff | 0.023958 |
| greedy_engine_triton_cuda_normtorch_same_as_static | 36 |
| paged_triton_triton_prefill_top1 | 0.994792 |
| paged_triton_triton_decode_top1 | 1.000000 |
| paged_triton_triton_mean_abs_logit_diff | 0.025127 |
| paged_triton_triton_decode_mean_abs_logit_diff | 0.023930 |
| greedy_engine_triton_triton_same_as_static | 113 |
| paged_triton_cuda_prefill_top1 | 0.994792 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.025264 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.024478 |
| greedy_engine_triton_cuda_same_as_static | 24 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_triton_cuda_normtorch | Qwen3.5-9B | 1 | 128/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda_normtorch | Qwen3.5-9B | 16 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda_normtorch | Qwen3.5-9B | 64 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_triton | Qwen3.5-9B | 16 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_triton | Qwen3.5-9B | 64 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda_normtorch | Qwen3.5-9B | 1 | 128/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda_normtorch | Qwen3.5-9B | 64 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | error: RuntimeError: Inplace update to inference tensor outside InferenceMode is not al | | | |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_bf16 | warmup | True | 253.8 | 1440.43 | 3132.50 | 14.94 | 392.48 | 40.91 | 3977.84 |
| nano_bf16 | w1_c1 | True | 72.2 | 191.85 | 219.78 | 13.13 | 13.33 | 13.13 | 3540.49 |
| nano_bf16 | w1_c4 | True | 243.5 | 575.32 | 727.72 | 13.55 | 13.94 | 14.22 | 4203.91 |
| nano_bf16 | w1_c16 | True | 597.8 | 1181.54 | 3045.51 | 14.97 | 381.11 | 21.66 | 6829.08 |
| nano_bf16 | w1_c64 | True | 938.4 | 1550.33 | 12510.36 | 20.86 | 395.04 | 62.64 | 17546.42 |

## What each server logged

### nano_bf16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 28343 blocks (453488 tokens, 13.84 GiB); 17.53 GiB already on the GPU of 39.49 GiB (PyTorch reserved 16.74, allocated 16.69), activation peak 0.53 GiB for 2048 tokens (allocated before: 16.69 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```


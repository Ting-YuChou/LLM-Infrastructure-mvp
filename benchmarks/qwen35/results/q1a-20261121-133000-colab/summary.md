# Run q1a-20261121-133000-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 96 |
| download_w4a | 0 | 101 |
| download_bf16 | 0 | 102 |
| nano_deps | 0 | 14 |
| tests | 0 | 115 |
| nano | 0 | 351 |
| environment | 0 | 6 |

## Tests on the GPU

```text
68 passed in 112.65s (0:01:52)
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
| hf_forward_s | 2.430000 |
| nano_forward_s | 6.630000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| greedy_engine_torch_torch_same_as_static | 24 |
| greedy_engine_triton_triton_same_as_static | 75 |
| greedy_engine_triton_cuda_same_as_static | 75 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_torch_torch | Qwen3.5-9B | 1 | 128/128 | 60.28 | 59.81 | 17 | nano eager, attention torch, linear torch |
| nano_bf16_torch_torch | Qwen3.5-9B | 16 | 1024/128 | 61.99 | 61.67 | 258 | nano eager, attention torch, linear torch |
| nano_bf16_torch_torch | Qwen3.5-9B | 64 | 1024/128 | 98.97 | 98.94 | 647 | nano eager, attention torch, linear torch |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/128 | 67.19 | 66.91 | 15 | nano eager, attention triton, linear triton |
| nano_bf16_triton_triton | Qwen3.5-9B | 16 | 1024/128 | 69.07 | 68.72 | 232 | nano eager, attention triton, linear triton |
| nano_bf16_triton_triton | Qwen3.5-9B | 64 | 1024/128 | 65.24 | 64.83 | 981 | nano eager, attention triton, linear triton |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 54.10 | 53.73 | 18 | nano eager, attention triton, linear cuda |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 59.90 | 59.48 | 267 | nano eager, attention triton, linear cuda |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 64.89 | 64.80 | 986 | nano eager, attention triton, linear cuda |


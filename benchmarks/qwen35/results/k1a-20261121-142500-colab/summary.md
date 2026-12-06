# Run k1a-20261121-142500-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 104 |
| download_bf16 | 0 | 114 |
| download_w4a | 0 | 114 |
| install_sglang | 0 | 117 |
| nano_deps | 0 | 13 |
| tests | 1 | 125 |
| nano | 0 | 313 |
| environment | 0 | 22 |

## Tests on the GPU

```text
1 failed, 87 passed in 121.61s (0:02:01)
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
| nano_forward_s | 6.760000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_torch_torch_prefill_top1 | 0.994792 |
| paged_torch_torch_decode_top1 | 1.000000 |
| paged_torch_torch_mean_abs_logit_diff | 0.025943 |
| greedy_engine_torch_torch_same_as_static | 36 |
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
| nano_bf16_torch_torch | Qwen3.5-9B | 1 | 128/128 | 19.77 | 19.76 | 51 | nano decode CUDA graphs, attention torch, linear torch; the graph alone 19.49 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 16 | 1024/128 | 53.93 | 53.90 | 297 | nano decode CUDA graphs, attention torch, linear torch; the graph alone 51.84 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 64 | 1024/128 | error: OutOfMemoryError: CUDA out of memory. Tried to allocate 768.00 MiB. GPU 0 has a  | | | |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/128 | 17.71 | 17.71 | 56 | nano decode CUDA graphs, attention triton, linear triton; the graph alone 17.42 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 16 | 1024/128 | 26.83 | 26.79 | 596 | nano decode CUDA graphs, attention triton, linear triton; the graph alone 25.00 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 64 | 1024/128 | 53.44 | 53.41 | 1198 | nano decode CUDA graphs, attention triton, linear triton; the graph alone 46.80 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 17.46 | 17.45 | 57 | nano decode CUDA graphs, attention triton, linear cuda; the graph alone 17.19 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 27.00 | 26.96 | 593 | nano decode CUDA graphs, attention triton, linear cuda; the graph alone 25.31 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 53.39 | 53.38 | 1199 | nano decode CUDA graphs, attention triton, linear cuda; the graph alone 46.80 ms |


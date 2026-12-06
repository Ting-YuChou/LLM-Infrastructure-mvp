# Run k2a-20261122-002000-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_bf16 | 0 | 60 |
| install_venv | 0 | 289 |
| nano_deps | 0 | 14 |
| tests | 1 | 131 |
| kbench | 0 | 19 |
| nano | 0 | 373 |
| nsys | 0 | 158 |
| environment | 0 | 4 |

## Tests on the GPU

```text
26 failed, 77 passed in 129.28s (0:02:09)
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
| nano_forward_s | 6.210000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_torch_torch_prefill_top1 | 0.994792 |
| paged_torch_torch_decode_top1 | 1.000000 |
| paged_torch_torch_mean_abs_logit_diff | 0.025943 |
| greedy_engine_torch_torch_same_as_static | 36 |
| paged_triton_cuda_gdntorch_prefill_top1 | 0.992188 |
| paged_triton_cuda_gdntorch_decode_top1 | 1.000000 |
| paged_triton_cuda_gdntorch_mean_abs_logit_diff | 0.025755 |
| greedy_engine_triton_cuda_gdntorch_same_as_static | 75 |
| paged_triton_triton_prefill_top1 | 0.992188 |
| paged_triton_triton_decode_top1 | 1.000000 |
| paged_triton_triton_mean_abs_logit_diff | 0.027228 |
| greedy_engine_triton_triton_same_as_static | 36 |
| paged_triton_cuda_prefill_top1 | 0.992188 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.026517 |
| greedy_engine_triton_cuda_same_as_static | 36 |

## Kernels alone (24 layers' launches as one CUDA graph)

| kernel | batch | num_warps | ms/step | us/launch | state GB/s | of 1555 GB/s |
|---|---|---|---|---|---|---|
| gdn_decode | 1 | 4 | 0.467 | 19.4 | 216 | 14% |
| gdn_decode | 1 | 8 (default) | 0.567 | 23.6 | 178 | 11% |
| gdn_decode | 1 | 16 | 0.587 | 24.4 | 172 | 11% |
| gdn_decode | 16 | 4 | 1.597 | 66.5 | 1009 | 65% |
| gdn_decode | 16 | 8 (default) | 1.767 | 73.6 | 911 | 59% |
| gdn_decode | 16 | 16 | 1.715 | 71.4 | 939 | 60% |
| gdn_decode | 64 | 4 | 5.307 | 221.1 | 1214 | 78% |
| gdn_decode | 64 | 8 (default) | 5.778 | 240.8 | 1115 | 72% |
| gdn_decode | 64 | 16 | 5.722 | 238.4 | 1126 | 72% |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_bf16_torch_torch | Qwen3.5-9B | 1 | 128/128 | 19.77 | 19.76 | 51 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 19.45 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 16 | 1024/128 | 54.20 | 54.17 | 295 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 51.99 ms |
| nano_bf16_torch_torch | Qwen3.5-9B | 64 | 1024/128 | 160.69 | 160.67 | 398 | nano decode CUDA graphs, attention torch, linear torch, GDN reference; the graph alone 152.37 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 1 | 128/128 | 17.43 | 17.43 | 57 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 17.10 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 16 | 1024/128 | 27.10 | 27.07 | 590 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 25.31 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 64 | 1024/128 | 53.56 | 53.53 | 1195 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 46.83 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 1 | 128/128 | 14.68 | 14.68 | 68 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 14.36 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 16 | 1024/128 | 17.77 | 17.75 | 900 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 16.28 ms |
| nano_bf16_triton_triton | Qwen3.5-9B | 64 | 1024/128 | 24.65 | 24.63 | 2597 | nano decode CUDA graphs, attention triton, linear triton, GDN decode kernel; the graph alone 21.51 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 14.38 | 14.37 | 70 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 14.05 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 16 | 1024/128 | 17.91 | 17.89 | 893 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 16.54 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 24.69 | 24.70 | 2592 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 21.53 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 1 | 128/128 | 17.46 | 17.44 | 57 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 17.10 ms |
| nano_bf16_triton_cuda_gdntorch | Qwen3.5-9B | 64 | 1024/128 | 53.50 | 53.46 | 1196 | nano decode CUDA graphs, attention triton, linear cuda, GDN reference; the graph alone 46.78 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 1 | 128/128 | 14.37 | 14.36 | 70 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 14.04 ms |
| nano_bf16_triton_cuda | Qwen3.5-9B | 64 | 1024/128 | 24.69 | 24.67 | 2592 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel; the graph alone 21.51 ms |


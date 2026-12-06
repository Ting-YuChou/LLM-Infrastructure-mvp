# Run k8b-20261122-014731-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 89 |
| download_bf16 | 0 | 97 |
| install_venv | 0 | 127 |
| nano_deps | 0 | 18 |
| tests | 1 | 277 |
| nano | 0 | 177 |
| environment | 0 | 5 |

## Tests on the GPU

```text
13 failed, 290 passed in 275.01s (0:04:35)
```

## nano_vllm against its own dequantized weights (the hf keys read: that reference)

| | |
|---|---|
| model | Qwen3.5-9B-AWQ-4bit |
| reference | dequant |
| hf_class | nano, dequantized weights |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.989258 |
| max_abs_logit_diff | 5.574219 |
| mean_abs_logit_diff | 0.024104 |
| kl_hf_to_nano | 0.000681 |
| hf_forward_s | 1.940000 |
| nano_forward_s | 4.770000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_fusetorch_prefill_top1 | 0.984375 |
| paged_triton_cuda_fusetorch_decode_top1 | 0.992188 |
| paged_triton_cuda_fusetorch_mean_abs_logit_diff | 0.027376 |
| paged_triton_cuda_fusetorch_decode_mean_abs_logit_diff | 0.027956 |
| greedy_engine_triton_cuda_fusetorch_same_as_static | 128 |
| paged_triton_cuda_prefill_top1 | 0.986979 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.029204 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.029943 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 1 | 128/128 | 6.51 | 6.50 | 154 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 6.47 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 16 | 1024/128 | 8.44 | 8.50 | 1895 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 8.48 ms; the host's own work 0.62 ms a step |
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 64 | 1024/128 | 16.46 | 15.73 | 3889 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 15.70 ms; the host's own work 1.34 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/128 | 6.24 | 6.28 | 160 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.25 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/128 | 8.12 | 8.18 | 1969 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.16 ms; the host's own work 0.61 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/128 | 16.18 | 15.40 | 3956 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.36 ms; the host's own work 1.28 ms a step |


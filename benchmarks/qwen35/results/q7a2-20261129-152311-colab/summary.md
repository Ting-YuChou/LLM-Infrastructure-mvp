# Run q7a2-20261129-152311-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 93 |
| download_w4a | 0 | 98 |
| download_bf16 | 0 | 100 |
| nano_deps | 0 | 14 |
| nano | 0 | 732 |
| offline | 0 | 317 |
| environment | 0 | 7 |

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
| hf_forward_s | 2.030000 |
| nano_forward_s | 4.770000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.986979 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.027521 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.026522 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 4096/256 | 6.18 | 6.17 | 162 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.15 ms; the host's own work 0.41 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 16384/256 | 6.54 | 6.53 | 153 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.50 ms; the host's own work 0.45 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 32768/256 | 6.99 | 6.96 | 143 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.94 ms; the host's own work 0.52 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 8192/256 | 10.67 | 10.66 | 1499 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 10.66 ms; the host's own work 0.98 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 16384/256 | 13.65 | 13.62 | 1173 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 13.60 ms; the host's own work 1.35 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 32 | 8192/256 | 15.57 | 15.55 | 2056 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.56 ms; the host's own work 1.56 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 4096/256 | 19.76 | 19.75 | 3238 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 19.75 ms; the host's own work 2.08 ms a step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 4096/256 | 6.54 | 6.56 | 153 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 16384/256 | 6.87 | 6.89 | 145 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 32768/256 | 7.32 | 7.30 | 137 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 8192/256 | 11.07 | 11.06 | 1446 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 16384/256 | 14.06 | 14.04 | 1138 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 32 | 8192/256 | 15.93 | 15.88 | 2008 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 64 | 4096/256 | 21.13 | 21.11 | 3028 | engine_step |


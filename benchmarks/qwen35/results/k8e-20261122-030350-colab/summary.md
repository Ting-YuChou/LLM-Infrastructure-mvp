# Run k8e-20261122-030350-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 93 |
| download_bf16 | 0 | 100 |
| install_venv | 0 | 109 |
| nano_deps | 0 | 13 |
| kbench | 0 | 12 |
| nano | 0 | 453 |
| environment | 0 | 5 |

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
| hf_forward_s | 2.020000 |
| nano_forward_s | 4.780000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_fusetorch_prefill_top1 | 0.984375 |
| paged_triton_cuda_fusetorch_decode_top1 | 0.992188 |
| paged_triton_cuda_fusetorch_mean_abs_logit_diff | 0.027376 |
| paged_triton_cuda_fusetorch_decode_mean_abs_logit_diff | 0.027956 |
| greedy_engine_triton_cuda_fusetorch_same_as_static | 128 |
| paged_triton_cuda_fuseattention_prefill_top1 | 0.989583 |
| paged_triton_cuda_fuseattention_decode_top1 | 1.000000 |
| paged_triton_cuda_fuseattention_mean_abs_logit_diff | 0.028530 |
| paged_triton_cuda_fuseattention_decode_mean_abs_logit_diff | 0.029099 |
| greedy_engine_triton_cuda_fuseattention_same_as_static | 128 |
| paged_triton_cuda_prefill_top1 | 0.989583 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.028507 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.029007 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.53 | 6.47 | 153 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 6.45 ms; the host's own work 0.40 ms a step |
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.50 | 8.49 | 1883 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 8.50 ms; the host's own work 0.63 ms a step |
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.80 | 15.80 | 4050 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 15.86 ms; the host's own work 1.37 ms a step |
| nano_w4a_triton_cuda_fusetorch | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.50 | 26.49 | 4830 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps reference; the graph alone 26.61 ms; the host's own work 2.48 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.15 | 6.15 | 162 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 6.13 ms; the host's own work 0.40 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.13 | 8.13 | 1968 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 8.14 ms; the host's own work 0.66 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.38 | 15.37 | 4160 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 15.45 ms; the host's own work 1.40 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.06 | 26.05 | 4912 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 26.16 ms; the host's own work 2.47 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.08 | 6.08 | 165 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.06 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.03 | 8.03 | 1992 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.04 ms; the host's own work 0.66 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.45 | 15.44 | 4143 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.51 ms; the host's own work 1.40 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.41 | 26.39 | 4847 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.52 ms; the host's own work 2.51 ms a step |


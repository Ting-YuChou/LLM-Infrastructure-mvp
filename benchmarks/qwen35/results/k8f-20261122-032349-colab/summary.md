# Run k8f-20261122-032349-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 6 |
| tests | 0 | 199 |
| kbench | 0 | 7 |
| nano | 0 | 217 |
| nsys | 0 | 57 |
| environment | 0 | 5 |

## Tests on the GPU

```text
94 passed in 196.69s (0:03:16)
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
| nano_forward_s | 4.750000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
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
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.15 | 6.15 | 162 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 6.13 ms; the host's own work 0.39 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.13 | 8.13 | 1968 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 8.14 ms; the host's own work 0.64 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.37 | 15.37 | 4164 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 15.43 ms; the host's own work 1.38 ms a step |
| nano_w4a_triton_cuda_fuseattention | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.01 | 26.00 | 4921 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels but the dense rows; the graph alone 26.13 ms; the host's own work 2.50 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.08 | 6.08 | 165 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.05 ms; the host's own work 0.40 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.04 | 8.03 | 1990 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.05 ms; the host's own work 0.64 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.39 | 15.39 | 4158 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.45 ms; the host's own work 1.42 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.04 | 26.03 | 4915 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.15 ms; the host's own work 2.60 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.07 | 6.07 | 165 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.04 ms; the host's own work 0.41 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.42 | 15.42 | 4151 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.48 ms; the host's own work 1.37 ms a step |


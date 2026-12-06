# Run k8d-20261122-022736-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 6 |
| tests | 0 | 1299 |
| nano | 0 | 93 |
| environment | 0 | 4 |

## Tests on the GPU

```text
1760 passed, 1 warning in 1295.99s (0:21:35)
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
| hf_forward_s | 1.960000 |
| nano_forward_s | 5.120000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.989583 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.028521 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.029067 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.28 | 6.28 | 159 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.25 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.20 | 8.20 | 1950 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.21 ms; the host's own work 0.62 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.49 | 15.49 | 4130 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.55 ms; the host's own work 1.35 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.29 | 26.29 | 4869 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.39 ms; the host's own work 2.37 ms a step |


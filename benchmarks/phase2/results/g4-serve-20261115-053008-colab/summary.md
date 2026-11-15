# Phase 2 run g4-serve-20261115-053008-colab

| step | rc | seconds |
|---|---:|---:|
| serve | 0 | 605 |

## W1: random 1024/256

**output tok/s**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 213 | 2055 | 3015 |
| nano_awq | 247 | 2084 | 2662 |
| vllm_bf16 | 88 | 1079 | 2243 |
| nano_bf16 | 93 | 1134 | 2240 |

**TTFT p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 12.3 | 61.9 | 1025.4 |
| nano_awq | 8.4 | 68.7 | 219.2 |
| vllm_bf16 | 20.0 | 79.7 | 1012.6 |
| nano_bf16 | 16.0 | 81.0 | 178.9 |

**ITL p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 4.67 | 6.27 | 12.53 |
| nano_awq | 4.03 | 5.63 | 12.26 |
| vllm_bf16 | 11.32 | 13.41 | 20.64 |
| nano_bf16 | 10.66 | 12.57 | 20.42 |

**ITL p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 4.78 | 7.13 | 365.00 |
| nano_awq | 4.16 | 66.51 | 73.31 |
| vllm_bf16 | 11.41 | 14.14 | 335.91 |
| nano_bf16 | 10.83 | 52.83 | 59.37 |

## W1u: random 1024/128, prompts no earlier run sent (uncached)

**output tok/s**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 199 | 1346 |
| nano_awq | 225 | 1198 |
| vllm_bf16 | 86 | 861 |
| nano_bf16 | 91 | 890 |

**TTFT p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 52.5 | 578.5 |
| nano_awq | 58.4 | 200.1 |
| vllm_bf16 | 55.1 | 402.8 |
| nano_bf16 | 51.3 | 159.0 |

**ITL p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 4.66 | 6.21 |
| nano_awq | 4.00 | 5.57 |
| vllm_bf16 | 11.32 | 13.34 |
| nano_bf16 | 10.66 | 12.46 |

**ITL p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 4.74 | 7.07 |
| nano_awq | 4.13 | 66.67 |
| vllm_bf16 | 11.43 | 51.25 |
| nano_bf16 | 10.84 | 53.00 |

## Server settings from the logs

- vllm_awq_server: max_num_batched_tokens=8192, GPU KV cache size: 639,104 tokens
- vllm_bf16_server: max_num_batched_tokens=8192, GPU KV cache size: 560,336 tokens


# Phase 2 run g4-serve2-20261116-031030-colab

| step | rc | seconds |
|---|---:|---:|
| tests | 0 | 77 |
| serve | 0 | 347 |

## W1: random 1024/256

**output tok/s**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 211 | 2046 | 3012 |
| nano_awq | 248 | 2190 | 2931 |

**TTFT p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 13.0 | 66.1 | 1101.1 |
| nano_awq | 8.4 | 63.0 | 184.7 |

**ITL p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 4.70 | 6.31 | 12.62 |
| nano_awq | 4.01 | 5.63 | 12.27 |

**ITL p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 4.80 | 7.24 | 364.96 |
| nano_awq | 4.13 | 54.59 | 61.48 |

## W1u: random 1024/128, prompts no earlier run sent (uncached)

**output tok/s**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 199 | 1350 |
| nano_awq | 228 | 1345 |

**TTFT p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 53.9 | 575.2 |
| nano_awq | 50.7 | 164.4 |

**ITL p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 4.66 | 6.21 |
| nano_awq | 4.00 | 5.57 |

**ITL p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 4.77 | 7.09 |
| nano_awq | 4.13 | 54.75 |

## Server settings from the logs

- vllm_awq_server: max_num_batched_tokens=8192, GPU KV cache size: 639,104 tokens


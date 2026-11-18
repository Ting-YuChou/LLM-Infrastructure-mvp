# Phase 2 run a100-sched-20261117-061210-colab

| step | rc | seconds |
|---|---:|---:|
| install_venv | 0 | 53 |
| install_nsys | 0 | 0 |
| download_model | 0 | 45 |
| cuda129 | 0 | 48 |
| serve | 0 | 1545 |

Runs that did not complete every request with the full output: nano_awq_b8192/w1r_r6

## W1: random 1024/256

**output tok/s**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 167 | 1502 | 1939 |
| vllm_awq_b8192 | 172 | 1504 | 1988 |
| nano_awq | 191 | 1620 | 2085 |
| nano_awq_b8192 | 191 | 1684 | 2319 |
| nano_awq_b512 | 191 | 1602 | 2040 |

**TTFT p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 21.7 | 132.6 | 733.7 |
| vllm_awq_b8192 | 21.5 | 129.0 | 2096.1 |
| nano_awq | 15.0 | 109.9 | 289.3 |
| nano_awq_b8192 | 15.0 | 124.5 | 1368.3 |
| nano_awq_b512 | 15.0 | 121.8 | 206.6 |

**TTFT mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 60.0 | 326.7 | 1068.1 |
| vllm_awq_b8192 | 21.6 | 427.5 | 1993.4 |
| nano_awq | 15.1 | 248.4 | 908.3 |
| nano_awq_b8192 | 15.2 | 249.1 | 1266.5 |
| nano_awq_b512 | 15.2 | 263.9 | 986.3 |

**TTFT p90 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 61.8 | 784.4 | 2887.1 |
| vllm_awq_b8192 | 22.2 | 1131.6 | 4239.3 |
| nano_awq | 15.5 | 606.5 | 3164.0 |
| nano_awq_b8192 | 16.1 | 505.9 | 2396.3 |
| nano_awq_b512 | 15.5 | 830.0 | 3653.6 |

**TTFT p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 368.8 | 1141.2 | 4845.9 |
| vllm_awq_b8192 | 24.2 | 1135.4 | 5151.1 |
| nano_awq | 16.4 | 904.2 | 5246.8 |
| nano_awq_b8192 | 17.1 | 569.4 | 3166.4 |
| nano_awq_b512 | 16.9 | 1293.5 | 6373.9 |

**ITL p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 5.76 | 7.89 | 16.37 |
| vllm_awq_b8192 | 5.74 | 7.88 | 16.30 |
| nano_awq | 5.18 | 7.12 | 15.26 |
| nano_awq_b8192 | 5.18 | 7.12 | 15.15 |
| nano_awq_b512 | 5.19 | 7.14 | 15.64 |

**ITL mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 5.76 | 9.38 | 28.81 |
| vllm_awq_b8192 | 5.75 | 8.98 | 24.44 |
| nano_awq | 5.17 | 8.86 | 26.84 |
| nano_awq_b8192 | 5.17 | 8.50 | 22.59 |
| nano_awq_b512 | 5.17 | 8.83 | 26.70 |

**ITL p90 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 5.86 | 8.16 | 18.14 |
| vllm_awq_b8192 | 5.84 | 8.13 | 17.12 |
| nano_awq | 5.24 | 7.33 | 92.49 |
| nano_awq_b8192 | 5.25 | 7.31 | 15.74 |
| nano_awq_b512 | 5.24 | 7.47 | 49.27 |

**ITL p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 6.49 | 77.08 | 185.90 |
| vllm_awq_b8192 | 5.99 | 21.51 | 364.80 |
| nano_awq | 5.80 | 87.53 | 93.87 |
| nano_awq_b8192 | 5.45 | 31.35 | 452.58 |
| nano_awq_b512 | 5.49 | 45.14 | 50.27 |

**end-to-end latency mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| vllm_awq | 1530 | 2719 | 8409 |
| vllm_awq_b8192 | 1487 | 2718 | 8225 |
| nano_awq | 1339 | 2516 | 7781 |
| nano_awq_b8192 | 1339 | 2426 | 7049 |
| nano_awq_b512 | 1340 | 2523 | 7822 |

## W1u: random 1024/128, prompts no earlier run sent (uncached)

**output tok/s**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 154 | 880 |
| nano_awq | 170 | 915 |
| nano_awq_b8192 | 170 | 1039 |
| nano_awq_b512 | 169 | 906 |

**TTFT p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 95.6 | 665.3 |
| nano_awq | 89.8 | 351.4 |
| nano_awq_b8192 | 89.8 | 839.0 |
| nano_awq_b512 | 92.8 | 202.1 |

**TTFT mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 97.8 | 638.9 |
| nano_awq | 91.5 | 435.5 |
| nano_awq_b8192 | 91.8 | 708.6 |
| nano_awq_b512 | 95.1 | 359.5 |

**TTFT p90 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 98.7 | 983.0 |
| nano_awq | 92.0 | 887.2 |
| nano_awq_b8192 | 94.3 | 1022.3 |
| nano_awq_b512 | 95.7 | 958.3 |

**TTFT p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 114.3 | 1411.2 |
| nano_awq | 106.0 | 1384.0 |
| nano_awq_b8192 | 106.3 | 1102.0 |
| nano_awq_b512 | 113.8 | 1515.8 |

**ITL p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 5.76 | 7.82 |
| nano_awq | 5.19 | 7.04 |
| nano_awq_b8192 | 5.19 | 7.04 |
| nano_awq_b512 | 5.19 | 7.07 |

**ITL mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 5.76 | 13.24 |
| nano_awq | 5.16 | 13.98 |
| nano_awq_b8192 | 5.15 | 9.85 |
| nano_awq_b512 | 5.17 | 14.59 |

**ITL p90 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 5.87 | 8.02 |
| nano_awq | 5.24 | 8.05 |
| nano_awq_b8192 | 5.25 | 7.15 |
| nano_awq_b512 | 5.27 | 43.92 |

**ITL p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 6.13 | 167.00 |
| nano_awq | 5.84 | 88.24 |
| nano_awq_b8192 | 5.55 | 33.79 |
| nano_awq_b512 | 5.86 | 45.28 |

**end-to-end latency mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| vllm_awq | 829 | 2321 |
| nano_awq | 752 | 2226 |
| nano_awq_b8192 | 751 | 1969 |
| nano_awq_b512 | 757 | 2227 |

## W1r: random 1024/256 at a fixed arrival rate (Poisson, uncached)

**output tok/s**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 966 | 1420 |
| vllm_awq_b8192 | 966 | 1420 |
| nano_awq | 972 | 1435 |
| nano_awq_b8192 | 971 | 1429 ✗ |
| nano_awq_b512 | 971 | 1434 |

**TTFT p50 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 116.9 | 168.7 |
| vllm_awq_b8192 | 116.6 | 166.0 |
| nano_awq | 107.9 | 128.7 |
| nano_awq_b8192 | 107.5 | 123.9 ✗ |
| nano_awq_b512 | 119.5 | 167.3 |

**TTFT mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 141.9 | 200.7 |
| vllm_awq_b8192 | 142.1 | 197.9 |
| nano_awq | 127.0 | 161.8 |
| nano_awq_b8192 | 127.6 | 154.5 ✗ |
| nano_awq_b512 | 141.5 | 204.8 |

**TTFT p90 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 195.9 | 342.4 |
| vllm_awq_b8192 | 198.6 | 334.5 |
| nano_awq | 181.0 | 260.4 |
| nano_awq_b8192 | 180.5 | 249.9 ✗ |
| nano_awq_b512 | 203.0 | 333.7 |

**TTFT p99 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 377.9 | 477.5 |
| vllm_awq_b8192 | 364.8 | 431.1 |
| nano_awq | 305.3 | 369.4 |
| nano_awq_b8192 | 318.0 | 320.4 ✗ |
| nano_awq_b512 | 336.2 | 520.8 |

**ITL p50 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 7.70 | 12.18 |
| vllm_awq_b8192 | 7.67 | 12.19 |
| nano_awq | 6.75 | 10.20 |
| nano_awq_b8192 | 6.74 | 9.47 ✗ |
| nano_awq_b512 | 6.78 | 10.97 |

**ITL mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 11.13 | 23.14 |
| vllm_awq_b8192 | 11.12 | 23.06 |
| nano_awq | 9.77 | 18.10 |
| nano_awq_b8192 | 9.72 | 17.32 ✗ |
| nano_awq_b512 | 9.65 | 18.02 |

**ITL p90 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 8.79 | 80.59 |
| vllm_awq_b8192 | 8.67 | 80.60 |
| nano_awq | 8.11 | 62.18 |
| nano_awq_b8192 | 8.14 | 33.24 ✗ |
| nano_awq_b512 | 10.91 | 46.52 |

**ITL p99 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 78.35 | 166.63 |
| vllm_awq_b8192 | 78.00 | 171.89 |
| nano_awq | 63.44 | 91.67 |
| nano_awq_b8192 | 63.95 | 92.24 ✗ |
| nano_awq_b512 | 45.11 | 49.71 |

**end-to-end latency mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| vllm_awq | 2980 | 6100 |
| vllm_awq_b8192 | 2978 | 6079 |
| nano_awq | 2628 | 4794 |
| nano_awq_b8192 | 2616 | 4588 ✗ |
| nano_awq_b512 | 2611 | 4818 |

## Server settings from the logs

- vllm_awq_b8192_server: max_num_batched_tokens=8192, GPU KV cache size: 237,056 tokens
- vllm_awq_server: GPU KV cache size: 237,824 tokens


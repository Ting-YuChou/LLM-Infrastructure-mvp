# Phase 2 run a100-fill-20261117-082239-colab

| step | rc | seconds |
|---|---:|---:|
| install_venv | 0 | 114 |
| install_nsys | 0 | 0 |
| download_model | 0 | 42 |
| cuda129 | 0 | 29 |
| serve | 0 | 1191 |

## W1: random 1024/256

**output tok/s**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 190 | 1620 | 2092 |
| nano_awq_fill | 190 | 1690 | 2240 |
| nano_awq_b8192 | 190 | 1685 | 2318 |
| nano_awq_b8192_fill | 190 | 1684 | 2340 |

**TTFT p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 15.0 | 109.1 | 375.7 |
| nano_awq_fill | 14.7 | 109.0 | 580.6 |
| nano_awq_b8192 | 14.9 | 109.2 | 1365.0 |
| nano_awq_b8192_fill | 14.8 | 116.1 | 1726.7 |

**TTFT mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 15.1 | 250.7 | 922.4 |
| nano_awq_fill | 14.9 | 261.1 | 920.2 |
| nano_awq_b8192 | 15.1 | 247.2 | 1348.5 |
| nano_awq_b8192_fill | 15.0 | 246.6 | 1468.4 |

**TTFT p90 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 15.2 | 659.0 | 3140.0 |
| nano_awq_fill | 15.2 | 559.4 | 2663.3 |
| nano_awq_b8192 | 15.5 | 500.3 | 2324.0 |
| nano_awq_b8192_fill | 15.2 | 501.3 | 2637.1 |

**TTFT p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 16.4 | 897.0 | 5196.9 |
| nano_awq_fill | 16.4 | 560.7 | 4299.0 |
| nano_awq_b8192 | 16.9 | 626.7 | 3936.1 |
| nano_awq_b8192_fill | 16.3 | 619.4 | 3762.0 |

**ITL p50 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 5.20 | 7.15 | 15.29 |
| nano_awq_fill | 5.20 | 7.15 | 15.23 |
| nano_awq_b8192 | 5.20 | 7.14 | 15.19 |
| nano_awq_b8192_fill | 5.20 | 7.15 | 15.16 |

**ITL mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 5.19 | 8.85 | 26.69 |
| nano_awq_fill | 5.19 | 8.42 | 24.80 |
| nano_awq_b8192 | 5.20 | 8.51 | 22.27 |
| nano_awq_b8192_fill | 5.19 | 8.52 | 21.55 |

**ITL p90 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 5.25 | 7.35 | 91.91 |
| nano_awq_fill | 5.26 | 7.33 | 16.51 |
| nano_awq_b8192 | 5.25 | 7.32 | 15.75 |
| nano_awq_b8192_fill | 5.26 | 7.32 | 15.76 |

**ITL p99 (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 5.57 | 86.80 | 93.26 |
| nano_awq_fill | 5.53 | 60.92 | 145.86 |
| nano_awq_b8192 | 5.92 | 30.37 | 447.59 |
| nano_awq_b8192_fill | 5.49 | 31.77 | 495.17 |

**end-to-end latency mean (ms)**

| config | c=1 | c=16 | c=64 |
|---|---:|---:|---:|
| nano_awq | 1344 | 2517 | 7756 |
| nano_awq_fill | 1344 | 2418 | 7269 |
| nano_awq_b8192 | 1345 | 2425 | 7050 |
| nano_awq_b8192_fill | 1344 | 2427 | 6984 |

## W1u: random 1024/128, prompts no earlier run sent (uncached)

**output tok/s**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 170 | 917 |
| nano_awq_fill | 170 | 1007 |
| nano_awq_b8192 | 170 | 1040 |
| nano_awq_b8192_fill | 170 | 1042 |

**TTFT p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 89.4 | 349.2 |
| nano_awq_fill | 89.2 | 556.4 |
| nano_awq_b8192 | 89.0 | 834.6 |
| nano_awq_b8192_fill | 89.1 | 885.1 |

**TTFT mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 91.0 | 434.8 |
| nano_awq_fill | 90.8 | 539.1 |
| nano_awq_b8192 | 91.1 | 708.6 |
| nano_awq_b8192_fill | 91.1 | 724.5 |

**TTFT p90 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 92.0 | 891.7 |
| nano_awq_fill | 91.5 | 825.4 |
| nano_awq_b8192 | 93.3 | 1012.5 |
| nano_awq_b8192_fill | 92.1 | 1004.2 |

**TTFT p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 105.5 | 1382.2 |
| nano_awq_fill | 105.4 | 1191.4 |
| nano_awq_b8192 | 105.9 | 1109.1 |
| nano_awq_b8192_fill | 106.4 | 1111.9 |

**ITL p50 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 5.21 | 7.06 |
| nano_awq_fill | 5.21 | 7.05 |
| nano_awq_b8192 | 5.21 | 7.05 |
| nano_awq_b8192_fill | 5.20 | 7.04 |

**ITL mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 5.18 | 13.96 |
| nano_awq_fill | 5.19 | 11.62 |
| nano_awq_b8192 | 5.18 | 9.82 |
| nano_awq_b8192_fill | 5.17 | 9.67 |

**ITL p90 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 5.27 | 8.21 |
| nano_awq_fill | 5.27 | 7.19 |
| nano_awq_b8192 | 5.28 | 7.18 |
| nano_awq_b8192_fill | 5.26 | 7.18 |

**ITL p99 (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 5.90 | 87.56 |
| nano_awq_fill | 5.92 | 139.86 |
| nano_awq_b8192 | 5.81 | 32.01 |
| nano_awq_b8192_fill | 5.62 | 54.14 |

**end-to-end latency mean (ms)**

| config | c=1 | c=16 |
|---|---:|---:|
| nano_awq | 755 | 2222 |
| nano_awq_fill | 755 | 2027 |
| nano_awq_b8192 | 754 | 1966 |
| nano_awq_b8192_fill | 753 | 1962 |

## W1r: random 1024/256 at a fixed arrival rate (Poisson, uncached)

**output tok/s**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 971 | 1435 |
| nano_awq_fill | 971 | 1437 |
| nano_awq_b8192 | 971 | 1437 |
| nano_awq_b8192_fill | 971 | 1437 |

**TTFT p50 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 107.2 | 132.1 |
| nano_awq_fill | 107.2 | 126.3 |
| nano_awq_b8192 | 106.7 | 126.1 |
| nano_awq_b8192_fill | 107.0 | 124.7 |

**TTFT mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 126.1 | 161.1 |
| nano_awq_fill | 127.0 | 157.0 |
| nano_awq_b8192 | 126.0 | 152.8 |
| nano_awq_b8192_fill | 126.5 | 153.7 |

**TTFT p90 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 181.1 | 254.0 |
| nano_awq_fill | 178.8 | 260.5 |
| nano_awq_b8192 | 180.5 | 242.7 |
| nano_awq_b8192_fill | 179.4 | 249.6 |

**TTFT p99 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 300.3 | 366.4 |
| nano_awq_fill | 329.7 | 345.1 |
| nano_awq_b8192 | 314.7 | 315.1 |
| nano_awq_b8192_fill | 313.2 | 319.1 |

**ITL p50 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 6.78 | 9.57 |
| nano_awq_fill | 6.78 | 9.43 |
| nano_awq_b8192 | 6.77 | 9.44 |
| nano_awq_b8192_fill | 6.77 | 9.43 |

**ITL mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 9.79 | 17.88 |
| nano_awq_fill | 9.76 | 17.15 |
| nano_awq_b8192 | 9.73 | 17.14 |
| nano_awq_b8192_fill | 9.72 | 17.08 |

**ITL p90 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 8.15 | 61.64 |
| nano_awq_fill | 8.11 | 32.82 |
| nano_awq_b8192 | 8.12 | 33.25 |
| nano_awq_b8192_fill | 8.12 | 32.95 |

**ITL p99 (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 63.80 | 90.61 |
| nano_awq_fill | 63.13 | 91.54 |
| nano_awq_b8192 | 63.85 | 89.90 |
| nano_awq_b8192_fill | 63.01 | 90.80 |

**end-to-end latency mean (ms)**

| config | 4 req/s | 6 req/s |
|---|---:|---:|
| nano_awq | 2631 | 4739 |
| nano_awq_fill | 2625 | 4548 |
| nano_awq_b8192 | 2618 | 4539 |
| nano_awq_b8192_fill | 2615 | 4526 |


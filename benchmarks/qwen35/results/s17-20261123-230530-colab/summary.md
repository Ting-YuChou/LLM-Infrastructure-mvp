# Run s17-20261123-230530-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 111 |
| download_bf16 | 0 | 118 |
| install_venv | 0 | 146 |
| install_sglang | 0 | 219 |
| nano_deps | 0 | 16 |
| tests | 1 | 2052 |
| kbench | 0 | 17 |
| serve | 1 | 3641 |
| environment | 0 | 16 |

## Tests on the GPU

```text
2 failed, 313 passed in 2048.35s (0:34:08)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_base | warmup | True | 570.7 | 602.88 | 1372.57 | 8.02 | 151.24 | 17.77 | 1764.37 |
| nano_base | w1_c1 | True | 160.0 | 35.57 | 48.57 | 6.12 | 6.43 | 6.12 | 1596.53 |
| nano_base | w1_c4 | True | 589.8 | 63.86 | 76.00 | 6.53 | 7.06 | 6.54 | 1730.37 |
| nano_base | w1_c16 | True | 1489.7 | 172.43 | 1152.05 | 8.04 | 53.91 | 8.35 | 2458.95 |
| nano_base | w1_c64 | True | 2111.4 | 630.24 | 4508.20 | 15.46 | 157.32 | 31.48 | 8538.96 |
| nano_base | w1u_c1 | True | 145.2 | 101.62 | 118.64 | 6.12 | 6.65 | 6.12 | 878.72 |
| nano_base | w1u_c16 | True | 908.9 | 585.65 | 1301.38 | 8.03 | 151.36 | 12.98 | 2230.99 |
| nano_base | w2b | True | 700.6 | 318.36 | 4503.68 | 9.15 | 165.32 | 14.31 | 2213.54 |
| nano_io | warmup | True | 579.5 | 604.21 | 1338.95 | 8.03 | 151.32 | 17.20 | 1741.89 |
| nano_io | w1_c1 | True | 159.8 | 37.44 | 53.45 | 6.12 | 6.57 | 6.12 | 1598.46 |
| nano_io | w1_c4 | True | 588.3 | 73.13 | 78.82 | 6.53 | 7.03 | 6.53 | 1738.48 |
| nano_io | w1_c16 | True | 1501.6 | 122.38 | 1154.13 | 8.05 | 63.04 | 8.40 | 2381.23 |
| nano_io | w1_c64 | True | 2136.8 | 629.87 | 4650.68 | 15.48 | 157.26 | 31.37 | 8532.13 |
| nano_io | w1u_c1 | True | 145.2 | 102.31 | 120.53 | 6.12 | 6.36 | 6.12 | 879.72 |
| nano_io | w1u_c16 | True | 913.2 | 602.78 | 1278.16 | 8.03 | 151.43 | 12.91 | 2230.25 |
| nano_io | w2b | True | 713.0 | 416.82 | 3994.48 | 9.15 | 165.59 | 13.58 | 2122.10 |
| nano_pf | warmup | True | 576.0 | 600.22 | 1348.04 | 8.02 | 150.25 | 17.88 | 1747.92 |
| nano_pf | w1_c1 | True | 159.8 | 37.45 | 50.74 | 6.12 | 6.38 | 6.12 | 1599.12 |
| nano_pf | w1_c4 | True | 587.6 | 69.68 | 79.18 | 6.53 | 7.09 | 6.54 | 1735.88 |
| nano_pf | w1_c16 | True | 1503.2 | 122.89 | 1143.60 | 8.05 | 73.93 | 8.42 | 2382.97 |
| nano_pf | w1_c64 | True | 2131.9 | 559.83 | 4760.36 | 15.48 | 156.32 | 31.46 | 8584.18 |
| nano_pf | w1u_c1 | True | 145.1 | 101.42 | 117.78 | 6.12 | 6.62 | 6.12 | 879.04 |
| nano_pf | w1u_c16 | True | 912.1 | 550.83 | 1296.08 | 8.04 | 150.22 | 13.17 | 2222.29 |
| nano_pf | w2b | True | 712.1 | 310.59 | 4054.31 | 9.16 | 163.09 | 13.64 | 2037.95 |
| nano_pf | w1s_c1 | True | 153.3 | 100.24 | 117.56 | 6.14 | 6.38 | 6.15 | 1667.36 |
| nano_pf | w1s_c16 | True | 1300.6 | 550.74 | 1115.00 | 8.10 | 146.05 | 10.46 | 3266.32 |
| nano_pf | w1s_c64 | True | 2126.8 | 626.42 | 4563.68 | 15.60 | 156.44 | 31.25 | 8553.15 |
| nano_pf | w3_bg | True | 2955.7 | 367.32 | 716.55 | 10.08 | 11.70 | 10.45 | 11089.46 |
| nano_pf | w3_fg | True | 2.0 | 381.88 | 642.41 | 6.19 | 154.33 | 6.26 | 430.25 |
| nano_pf | w1r_r4 | True | 961.9 | 136.79 | 365.03 | 7.99 | 74.29 | 12.23 | 3298.93 |
| nano_pf1536 | warmup | True | 567.0 | 480.59 | 1382.08 | 8.02 | 117.07 | 19.41 | 1769.52 |
| nano_pf1536 | w1_c1 | True | 159.7 | 38.76 | 51.89 | 6.12 | 6.52 | 6.12 | 1599.91 |
| nano_pf1536 | w1_c4 | True | 586.7 | 72.73 | 83.06 | 6.53 | 7.11 | 6.54 | 1738.43 |
| nano_pf1536 | w1_c16 | True | 1491.1 | 131.29 | 1172.81 | 8.05 | 96.97 | 8.41 | 2324.76 |
| nano_pf1536 | w1_c64 | True | 2102.0 | 493.32 | 4803.14 | 15.48 | 124.07 | 32.06 | 8671.42 |
| nano_pf1536 | w1u_c1 | True | 145.1 | 101.22 | 122.75 | 6.12 | 6.43 | 6.12 | 878.89 |
| nano_pf1536 | w1u_c16 | True | 902.7 | 467.48 | 1325.63 | 8.04 | 117.69 | 13.99 | 2239.79 |
| nano_pf1536 | w2b | True | 701.5 | 226.19 | 4632.06 | 9.16 | 127.32 | 14.15 | 2238.53 |
| nano_pyprof | warmup | True | 573.0 | 558.36 | 1346.92 | 8.02 | 150.79 | 18.55 | 1757.04 |
| nano_pyprof | w1_c1 | True | 158.5 | 50.19 | 63.23 | 6.12 | 6.61 | 6.12 | 1611.87 |
| nano_pyprof | w1_c4 | True | 578.7 | 98.19 | 108.97 | 6.53 | 7.09 | 6.54 | 1764.69 |
| nano_pyprof | w1_c16 | True | 1489.4 | 199.35 | 1260.15 | 8.05 | 16.03 | 8.12 | 2401.86 |
| nano_pyprof | w1_c64 | True | 2129.0 | 569.06 | 4649.52 | 15.47 | 156.28 | 31.52 | 8591.02 |
| nano_pyprof | w2b | True | 704.6 | 371.13 | 4267.05 | 9.15 | 162.15 | 13.47 | 2253.83 |
| vllm_w4a | warmup | True | 519.4 | 676.52 | 1488.92 | 8.47 | 136.33 | 19.28 | 1934.65 |
| vllm_w4a | w1_c1 | True | 150.5 | 58.02 | 68.35 | 6.43 | 6.93 | 6.43 | 1697.87 |
| vllm_w4a | w1_c4 | True | 524.7 | 174.62 | 224.63 | 6.93 | 7.40 | 6.92 | 1939.17 |
| vllm_w4a | w1_c16 | True | 1271.1 | 561.55 | 1265.10 | 8.50 | 125.43 | 10.03 | 2926.85 |
| vllm_w4a | w1_c64 | True | 1799.9 | 734.69 | 3979.23 | 16.49 | 150.01 | 35.49 | 9689.35 |
| vllm_w4a | w1u_c1 | True | 134.0 | 135.79 | 149.18 | 6.43 | 6.93 | 6.42 | 951.61 |
| vllm_w4a | w1u_c16 | True | 817.6 | 661.87 | 1465.76 | 8.48 | 135.92 | 14.17 | 2496.85 |
| vllm_w4a | w2b | True | 640.7 | 295.51 | 4971.92 | 9.62 | 152.71 | 15.53 | 2528.75 |
| vllm_w4a | w1s_c1 | True | 123.5 | 136.62 | 2617.65 | 6.52 | 6.93 | 6.52 | 1798.09 |
| vllm_w4a | w1s_c16 | True | 1154.2 | 628.06 | 1058.85 | 8.76 | 129.74 | 11.72 | 3649.58 |
| vllm_w4a | w1s_c64 | True | 1759.2 | 741.57 | 4007.48 | 17.36 | 151.01 | 36.08 | 9919.99 |
| vllm_w4a | w3_bg | True | 2781.2 | 384.73 | 801.87 | 10.45 | 12.26 | 11.12 | 11760.84 |
| vllm_w4a | w3_fg | True | 2.0 | 423.44 | 815.30 | 6.59 | 64.69 | 5.88 | 464.10 |
| vllm_w4a | w1r_r4 | True | 954.2 | 229.51 | 416.38 | 9.21 | 88.49 | 16.17 | 4350.00 |
| sglang_w4a | warmup | True | 524.5 | 893.92 | 1449.83 | 8.28 | 219.67 | 17.14 | 1948.62 |
| sglang_w4a | w1_c1 | True | 150.9 | 105.76 | 124.16 | 6.23 | 6.48 | 6.23 | 1693.59 |
| sglang_w4a | w1_c4 | True | 504.7 | 254.63 | 508.37 | 6.72 | 7.44 | 6.72 | 2022.74 |
| sglang_w4a | w1_c16 | True | 1266.4 | 834.99 | 1396.28 | 8.30 | 9.19 | 9.16 | 3516.03 |
| sglang_w4a | w1_c64 | True | 626.3 | 3600.90 | 19435.74 | 53.58 | 58.42 | 58.70 | 17359.13 |
| sglang_w4a | w1u_c1 | True | 141.8 | 109.24 | 125.12 | 6.23 | 6.74 | 6.23 | 900.02 |
| sglang_w4a | w1u_c16 | True | 828.2 | 869.26 | 1445.13 | 8.30 | 15.55 | 12.71 | 2459.34 |
| sglang_w4a | w2b | True | 555.4 | 1144.07 | 5033.10 | 9.37 | 17.55 | 13.24 | 3242.21 |
| sglang_w4a | w1s_c1 | True | 20.4 | 106.84 | 98643.07 | 6.38 | 6.89 | 6.38 | 1734.06 |
| sglang_w4a | w1s_c16 | True | 1199.0 | 844.03 | 1406.80 | 8.56 | 9.24 | 9.41 | 3592.94 |
| sglang_w4a | w1s_c64 | True | 636.2 | 3592.13 | 19343.28 | 53.25 | 59.40 | 57.74 | 17324.73 |
| sglang_w4a | w3_bg | True | 2656.1 | 551.56 | 821.63 | 10.75 | 13.17 | 11.65 | 12406.23 |
| sglang_w4a | w3_fg | True | 2.0 | 414.12 | 772.85 | 6.46 | 219.03 | 6.17 | 457.34 |
| sglang_w4a | w1r_r4 | True | 957.5 | 136.41 | 479.35 | 9.43 | 151.15 | 14.80 | 3982.35 |

## nano's step trace: nano_base (8 sessions, one per workload)

### Session 0

Session: 3.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 29% | 8.4 | 0.7 / 0.8 | 0 | 15.5 |
| 897-2,048 | 18 | 2.48 | 71% | 137.7 | 135.7 / 136.7 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.7 / 6.6 / 8.2 | 79.3 / 69.5 / 138.1 | 205.7 / 150.4 / 620.8 | 1.4 | 331.0 / 300.8 / 450.9 | 1.9 / 1.9 / 2.7 | 624.6 / 592.6 / 1092.8 |

### Session 1

Session: 15.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.62 | 98% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.35 | 2% | 35.2 | 25.5 / 26.1 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.9 / 4.7 / 5.9 | 1.0 / 1.0 / 1.1 | 2.2 / 0.9 / 13.9 | 1.0 | 26.5 / 26.6 / 27.3 | 0.4 / 0.5 / 0.5 | 35.0 / 33.7 / 47.9 |

### Session 2

Session: 6.93 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.67 | 96% | 6.5 | 0.5 / 0.6 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.26 | 4% | 32.4 | 31.4 / 32.7 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.7 / 4.7 / 5.7 | 12.5 / 15.2 / 21.4 | 1.7 / 1.8 / 1.9 | 1.0 | 40.1 / 32.8 / 61.7 | 0.6 / 0.6 / 0.7 | 59.4 / 59.9 / 68.8 |

### Session 3

Session: 10.98 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1013 | 8.29 | 75% | 8.2 | 0.5 / 0.6 | 0 | 15.9 |
| prompt rows 1-256 | 9 | 0.30 | 3% | 33.4 | 32.3 / 40.4 | 512 | 5.6 |
| 897-2,048 | 18 | 2.39 | 22% | 132.8 | 136.0 / 137.4 | 32,768 | 8.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.9 / 4.7 / 6.6 | 23.5 / 24.9 / 44.3 | 3.6 / 3.9 / 5.2 | 1.0 | 71.9 / 71.9 / 86.9 | 2.8 / 1.6 / 2.5 | 106.7 / 106.9 / 123.7 |
| miss | 32 | 6.2 / 6.0 / 8.0 | 68.5 / 47.7 / 139.2 | 196.3 / 150.6 / 578.2 | 1.4 | 332.5 / 302.6 / 452.6 | 1.9 / 1.8 / 2.8 | 605.4 / 592.6 / 1062.4 |

### Session 4

Session: 31.00 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1004 | 15.40 | 50% | 15.3 | 0.9 / 1.0 | 0 | 59.7 |
| prompt rows 1-256 | 5 | 0.22 | 1% | 43.2 | 32.9 / 33.9 | 688 | 9.6 |
| 257-896 | 1 | 0.09 | 0% | 91.1 | 112.4 / 112.4 | 748 | 63.0 |
| 897-2,048 | 106 | 15.29 | 49% | 144.2 | 140.3 / 141.2 | 199,220 | 49.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.2 / 5.3 / 7.0 | 261.0 / 266.2 / 331.9 | 19.7 / 7.7 / 82.9 | 1.0 | 118.2 / 106.6 / 201.1 | 32.1 / 6.4 / 53.2 | 436.2 / 440.3 / 496.8 |
| miss | 195 | 6.5 / 6.5 / 8.1 | 128.3 / 138.2 / 188.1 | 569.7 / 0.4 / 2442.0 | 1.5 | 364.0 / 312.4 / 468.9 | 13.0 / 6.4 / 7.4 | 1081.4 / 618.9 / 3102.7 |

### Session 5

Session: 8.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.78 | 88% | 6.1 | 0.4 / 0.5 | 0 | 1.0 |
| 897-2,048 | 10 | 1.02 | 12% | 102.5 | 54.3 / 56.4 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.1 / 7.4 / 8.5 | 0.9 / 0.9 / 1.1 | 0.1 / 0.1 / 0.1 | 1.0 | 92.8 / 90.8 / 110.5 | 0.5 / 0.5 / 0.6 | 101.4 / 99.9 / 118.6 |

### Session 6

Session: 8.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.12 | 46% | 8.4 | 0.5 / 0.6 | 0 | 15.8 |
| 897-2,048 | 36 | 4.87 | 54% | 135.4 | 135.8 / 138.0 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.4 / 6.4 / 8.1 | 81.1 / 58.3 / 141.1 | 137.0 / 60.8 / 469.0 | 1.4 | 335.1 / 303.3 / 452.6 | 2.0 / 2.0 / 2.8 | 561.6 / 574.7 / 832.9 |

### Session 7

Session: 35.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1463 | 15.27 | 44% | 10.4 | 0.8 / 1.0 | 0 | 15.1 |
| prompt rows 1-256 | 69 | 1.54 | 4% | 22.3 | 38.6 / 40.6 | 17,438 | 13.2 |
| 257-896 | 18 | 0.76 | 2% | 42.4 | 42.1 / 129.5 | 9,738 | 12.7 |
| 897-2,048 | 114 | 17.45 | 50% | 153.1 | 157.0 / 172.9 | 227,806 | 10.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 28.1 / 28.4 / 29.5 | 38.1 / 18.5 / 111.7 | 100.1 / 2.5 / 180.9 | 1.0 | 137.1 / 81.0 / 316.5 | 10.1 / 2.0 / 24.1 | 313.5 / 141.6 / 596.5 |
| miss | 49 | 28.4 / 28.3 / 29.7 | 82.2 / 103.1 / 130.4 | 562.7 / 163.4 / 2215.3 | 3.1 | 606.2 / 633.9 / 647.4 | 3.5 / 2.0 / 4.7 | 1283.0 / 959.6 / 3015.2 |

## nano's step trace: nano_io (8 sessions, one per workload)

### Session 0

Session: 3.47 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 29% | 8.4 | 0.7 / 0.8 | 0 | 15.4 |
| prompt rows 1-256 | 2 | 0.03 | 1% | 16.0 | 86.8 / 86.8 | 124 | 15.0 |
| 897-2,048 | 16 | 2.42 | 70% | 151.2 | 136.3 / 137.3 | 32,644 | 7.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 23.6 / 19.0 / 44.1 | 132.5 / 140.0 / 190.5 | 179.5 / 94.5 / 627.3 | 1.5 | 337.3 / 302.3 / 452.0 | 1.9 / 1.9 / 2.8 | 674.7 / 601.4 / 1147.4 |

### Session 1

Session: 16.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.63 | 98% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.37 | 2% | 36.9 | 25.0 / 26.3 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 7.2 / 7.2 / 11.2 | 1.0 / 1.0 / 1.1 | 2.3 / 0.9 / 14.6 | 1.0 | 26.2 / 26.1 / 27.4 | 0.4 / 0.4 / 0.4 | 37.1 / 35.9 / 52.8 |

### Session 2

Session: 6.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.67 | 96% | 6.5 | 0.6 / 0.6 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.27 | 4% | 34.4 | 31.0 / 31.9 | 256 | 0.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 10.1 / 10.2 / 13.3 | 16.8 / 21.7 / 27.7 | 1.6 / 1.8 / 1.9 | 1.0 | 41.1 / 32.9 / 59.8 | 0.6 / 0.6 / 0.8 | 70.1 / 71.2 / 76.0 |

### Session 3

Session: 10.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1016 | 8.37 | 77% | 8.2 | 0.7 / 0.7 | 0 | 15.9 |
| prompt rows 1-256 | 6 | 0.16 | 2% | 27.4 | 32.9 / 87.0 | 582 | 4.3 |
| 897-2,048 | 18 | 2.33 | 21% | 129.3 | 136.3 / 137.1 | 32,698 | 8.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 19.3 / 21.6 / 25.2 | 23.8 / 33.7 / 34.9 | 6.5 / 7.4 / 8.0 | 1.0 | 45.5 / 36.1 / 72.2 | 1.7 / 1.6 / 2.3 | 96.8 / 103.6 / 107.8 |
| miss | 32 | 11.4 / 10.4 / 16.9 | 66.4 / 47.9 / 138.6 | 160.5 / 0.2 / 540.3 | 1.4 | 324.9 / 302.5 / 452.2 | 2.1 / 1.9 / 2.8 | 565.3 / 488.9 / 1052.2 |

### Session 4

Session: 30.63 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 967 | 15.09 | 49% | 15.6 | 1.2 / 1.3 | 0 | 62.3 |
| prompt rows 1-256 | 2 | 0.09 | 0% | 44.8 | 45.0 / 45.0 | 80 | 0.5 |
| 257-896 | 1 | 0.09 | 0% | 88.3 | 42.1 / 42.1 | 272 | 5.0 |
| 897-2,048 | 103 | 15.36 | 50% | 149.1 | 140.6 / 141.2 | 200,304 | 48.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 78.4 / 99.6 / 103.3 | 29.9 / 20.0 / 53.5 | 37.1 / 12.5 / 98.7 | 1.0 | 181.1 / 198.3 / 234.9 | 4.9 / 4.1 / 6.6 | 331.4 / 338.2 / 459.0 |
| miss | 195 | 30.8 / 10.4 / 68.0 | 106.8 / 139.6 / 144.7 | 676.1 / 154.1 / 2887.4 | 1.5 | 373.1 / 312.6 / 468.7 | 6.5 / 6.5 / 7.1 | 1193.4 / 626.2 / 3396.6 |

### Session 5

Session: 8.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.77 | 88% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 1.03 | 12% | 103.3 | 54.0 / 56.6 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.2 / 7.3 / 8.9 | 1.0 / 1.0 / 1.2 | 0.1 / 0.1 / 0.1 | 1.0 | 93.2 / 91.1 / 111.9 | 0.5 / 0.5 / 0.6 | 102.0 / 100.4 / 120.3 |

### Session 6

Session: 8.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.12 | 46% | 8.4 | 0.7 / 0.7 | 0 | 15.8 |
| prompt rows 1-256 | 2 | 0.03 | 0% | 16.0 | 87.3 / 87.3 | 124 | 15.0 |
| 897-2,048 | 34 | 4.79 | 54% | 140.8 | 136.0 / 137.5 | 65,412 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 12.5 / 9.2 / 29.3 | 82.9 / 58.2 / 139.1 | 150.6 / 125.5 / 428.3 | 1.5 | 337.5 / 303.2 / 453.0 | 2.2 / 2.2 / 2.8 | 585.8 / 600.2 / 953.8 |

### Session 7

Session: 34.33 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1469 | 14.41 | 42% | 9.8 | 0.7 / 1.1 | 0 | 15.5 |
| prompt rows 1-256 | 25 | 0.97 | 3% | 38.6 | 42.9 / 84.5 | 5,613 | 10.4 |
| 257-896 | 7 | 0.36 | 1% | 50.9 | 104.1 / 104.5 | 3,148 | 12.3 |
| 897-2,048 | 125 | 18.60 | 54% | 148.8 | 156.0 / 174.6 | 246,221 | 10.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 142 | 54.5 / 48.0 / 94.8 | 40.1 / 29.0 / 75.2 | 133.5 / 9.4 / 272.8 | 1.0 | 197.3 / 171.1 / 317.1 | 3.2 / 2.2 / 4.6 | 428.6 / 315.8 / 708.4 |
| miss | 50 | 54.3 / 39.4 / 111.3 | 74.9 / 64.9 / 129.0 | 608.5 / 164.1 / 2498.6 | 3.1 | 606.7 / 636.9 / 659.6 | 2.4 / 2.0 / 3.4 | 1346.9 / 958.9 / 3302.9 |

## nano's step trace: nano_pf1536 (8 sessions, one per workload)

### Session 0

Session: 3.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 119 | 1.01 | 29% | 8.5 | 0.5 / 0.7 | 0 | 15.2 |
| prompt rows 1-256 | 1 | 0.02 | 1% | 18.9 | 55.7 / 55.7 | 104 | 15.0 |
| 897-2,048 | 22 | 2.52 | 71% | 114.4 | 75.3 / 76.6 | 32,664 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 23.7 / 21.8 / 46.3 | 101.9 / 105.9 / 147.9 | 224.0 / 116.6 / 727.9 | 1.6 | 283.9 / 302.8 / 350.3 | 1.8 / 1.8 / 2.5 | 635.3 / 484.6 / 1138.7 |

### Session 1

Session: 16.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.62 | 98% | 6.1 | 0.6 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.38 | 2% | 38.2 | 26.0 / 27.0 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 7.6 / 7.4 / 9.1 | 1.0 / 1.0 / 1.1 | 2.2 / 0.9 / 13.4 | 1.0 | 27.0 / 27.0 / 27.9 | 0.4 / 0.4 / 0.5 | 38.3 / 36.8 / 51.1 |

### Session 2

Session: 6.96 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.68 | 96% | 6.5 | 0.6 / 0.8 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.28 | 4% | 34.8 | 32.3 / 32.9 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 10.7 / 10.6 / 14.2 | 17.6 / 20.7 / 28.3 | 1.6 / 1.8 / 1.9 | 1.0 | 40.8 / 33.6 / 62.8 | 0.6 / 0.6 / 0.8 | 71.4 / 71.0 / 78.3 |

### Session 3

Session: 10.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1013 | 8.40 | 77% | 8.3 | 0.7 / 0.8 | 0 | 15.9 |
| prompt rows 1-256 | 6 | 0.18 | 2% | 30.7 | 35.8 / 56.1 | 583 | 3.7 |
| 897-2,048 | 23 | 2.36 | 22% | 102.7 | 75.0 / 78.7 | 32,697 | 9.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 23.1 / 25.3 / 29.3 | 28.1 / 32.1 / 41.2 | 6.7 / 7.3 / 8.0 | 1.0 | 44.8 / 41.1 / 82.6 | 1.9 / 1.7 / 2.9 | 104.6 / 103.4 / 121.2 |
| miss | 32 | 10.8 / 9.8 / 16.2 | 60.8 / 54.5 / 105.0 | 168.0 / 0.2 / 622.2 | 1.6 | 268.4 / 272.2 / 350.8 | 2.1 / 2.0 / 2.9 | 510.0 / 459.6 / 1030.8 |

### Session 4

Session: 31.13 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 948 | 14.76 | 47% | 15.6 | 1.2 / 1.3 | 0 | 61.5 |
| prompt rows 1-256 | 3 | 0.19 | 1% | 63.3 | 39.5 / 43.3 | 160 | 1.0 |
| 257-896 | 4 | 0.29 | 1% | 72.9 | 63.2 / 158.7 | 2,434 | 60.5 |
| 897-2,048 | 136 | 15.88 | 51% | 116.8 | 77.6 / 78.4 | 198,062 | 49.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 86.6 / 90.5 / 94.5 | 67.5 / 45.0 / 112.2 | 54.8 / 22.6 / 194.5 | 1.0 | 167.4 / 167.4 / 204.3 | 5.4 / 4.6 / 6.3 | 381.6 / 388.3 / 538.3 |
| miss | 195 | 23.3 / 9.7 / 48.8 | 90.4 / 104.7 / 110.0 | 705.8 / 0.4 / 3106.2 | 1.6 | 309.9 / 356.7 / 366.4 | 6.1 / 6.2 / 7.0 | 1135.5 / 489.3 / 3575.0 |

### Session 5

Session: 8.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.78 | 88% | 6.1 | 0.6 / 0.7 | 0 | 1.0 |
| 897-2,048 | 10 | 1.03 | 12% | 102.9 | 67.7 / 82.8 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.5 / 7.5 / 9.4 | 1.0 / 1.0 / 1.2 | 0.1 / 0.1 / 0.1 | 1.0 | 92.4 / 90.1 / 113.8 | 0.6 / 0.6 / 0.6 | 101.6 / 99.4 / 122.7 |

### Session 6

Session: 9.03 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 484 | 4.09 | 45% | 8.4 | 0.8 / 0.9 | 0 | 15.8 |
| prompt rows 1-256 | 4 | 0.07 | 1% | 18.5 | 56.1 / 56.2 | 395 | 15.0 |
| 897-2,048 | 44 | 4.87 | 54% | 110.8 | 75.8 / 78.9 | 65,141 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 13.8 / 8.7 / 32.6 | 77.9 / 72.2 / 107.3 | 124.5 / 0.3 / 512.0 | 1.6 | 280.7 / 295.1 / 352.4 | 2.3 / 2.4 / 3.0 | 499.3 / 464.7 / 951.2 |

### Session 7

Session: 34.94 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1434 | 14.29 | 41% | 10.0 | 0.9 / 1.0 | 0 | 15.3 |
| prompt rows 1-256 | 32 | 1.85 | 5% | 57.9 | 40.3 / 57.6 | 7,744 | 11.8 |
| 257-896 | 19 | 1.06 | 3% | 55.6 | 46.8 / 94.0 | 9,944 | 13.0 |
| 897-2,048 | 158 | 17.75 | 51% | 112.3 | 87.6 / 111.8 | 236,270 | 11.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 40.8 / 36.3 / 57.5 | 30.3 / 22.6 / 78.5 | 102.3 / 5.0 / 256.5 | 1.1 | 137.6 / 121.6 / 247.0 | 2.9 / 2.2 / 3.8 | 314.0 / 192.0 / 573.8 |
| miss | 49 | 51.5 / 33.8 / 111.1 | 53.2 / 45.0 / 90.9 | 671.7 / 154.7 / 2864.2 | 3.8 | 554.3 / 611.4 / 623.7 | 2.2 / 2.1 / 3.6 | 1332.9 / 871.7 / 3503.0 |

## nano's step trace: nano_pf (15 sessions, one per workload)

### Session 0

Session: 3.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.03 | 29% | 8.5 | 0.5 / 0.6 | 0 | 15.5 |
| 897-2,048 | 18 | 2.46 | 71% | 136.8 | 103.4 / 105.2 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 23.7 / 28.6 / 45.3 | 103.3 / 112.6 / 137.3 | 213.2 / 149.5 / 630.8 | 1.4 | 329.3 / 300.4 / 449.5 | 1.8 / 1.8 / 2.6 | 671.2 / 599.1 / 1226.1 |

### Session 1

Session: 16.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.63 | 98% | 6.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.37 | 2% | 37.0 | 25.7 / 26.0 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 7.1 / 7.0 / 8.7 | 0.9 / 0.9 / 1.1 | 2.1 / 0.8 / 13.4 | 1.0 | 26.8 / 26.7 / 27.0 | 0.3 / 0.3 / 0.4 | 37.2 / 35.7 / 50.1 |

### Session 2

Session: 6.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.68 | 96% | 6.5 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.27 | 4% | 34.0 | 31.5 / 32.6 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 8.7 / 9.1 / 11.6 | 17.3 / 20.4 / 28.8 | 1.6 / 1.8 / 1.8 | 1.0 | 40.2 / 33.0 / 61.5 | 0.5 / 0.5 / 0.7 | 68.4 / 67.3 / 74.6 |

### Session 3

Session: 10.86 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1016 | 8.42 | 78% | 8.3 | 0.6 / 0.7 | 0 | 15.9 |
| prompt rows 1-256 | 6 | 0.17 | 2% | 28.0 | 33.3 / 76.3 | 582 | 3.3 |
| 897-2,048 | 18 | 2.27 | 21% | 126.3 | 103.6 / 105.2 | 32,698 | 9.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 20.2 / 21.2 / 26.7 | 28.1 / 30.3 / 35.8 | 6.7 / 7.1 / 8.1 | 1.0 | 38.8 / 36.8 / 36.8 | 1.6 / 1.5 / 2.1 | 95.4 / 97.5 / 103.9 |
| miss | 32 | 11.8 / 9.5 / 18.4 | 72.7 / 58.8 / 137.7 | 142.3 / 0.2 / 522.3 | 1.4 | 320.0 / 301.3 / 449.8 | 2.2 / 1.9 / 2.8 | 548.9 / 466.3 / 1035.2 |

### Session 4

Session: 30.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 976 | 15.19 | 49% | 15.6 | 1.1 / 1.5 | 0 | 61.5 |
| prompt rows 1-256 | 3 | 0.20 | 1% | 65.3 | 36.9 / 52.7 | 416 | 5.7 |
| 257-896 | 1 | 0.09 | 0% | 91.1 | 103.5 / 103.5 | 740 | 63.0 |
| 897-2,048 | 105 | 15.22 | 50% | 145.0 | 106.9 / 107.4 | 199,500 | 49.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 84.1 / 95.2 / 115.2 | 31.5 / 31.1 / 47.9 | 18.1 / 17.7 / 18.5 | 1.0 | 153.3 / 176.2 / 176.2 | 4.8 / 4.3 / 6.6 | 291.9 / 339.5 / 348.2 |
| miss | 195 | 27.9 / 10.6 / 73.1 | 109.7 / 137.8 / 141.9 | 678.7 / 0.4 / 2960.2 | 1.5 | 366.9 / 310.6 / 466.4 | 5.8 / 6.6 / 7.4 | 1189.0 / 621.9 / 3422.8 |

### Session 5

Session: 8.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.78 | 88% | 6.1 | 0.5 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 1.02 | 12% | 102.3 | 67.8 / 68.9 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.5 / 7.7 / 8.7 | 1.1 / 1.1 / 1.2 | 0.1 / 0.1 / 0.1 | 1.0 | 91.8 / 89.9 / 109.2 | 0.5 / 0.5 / 0.6 | 101.0 / 99.6 / 117.6 |

### Session 6

Session: 8.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.16 | 46% | 8.4 | 0.7 / 0.8 | 0 | 15.8 |
| 897-2,048 | 36 | 4.79 | 54% | 133.1 | 103.1 / 105.1 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 12.6 / 9.1 / 29.9 | 88.4 / 75.2 / 138.9 | 139.2 / 76.1 / 501.7 | 1.4 | 328.7 / 301.6 / 449.3 | 2.1 / 2.0 / 2.8 | 571.1 / 548.3 / 885.5 |

### Session 7

Session: 34.44 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1469 | 14.42 | 42% | 9.8 | 0.9 / 1.2 | 0 | 15.5 |
| prompt rows 1-256 | 22 | 1.17 | 3% | 53.4 | 43.8 / 57.7 | 5,110 | 10.1 |
| 257-896 | 16 | 0.97 | 3% | 60.9 | 44.6 / 129.2 | 8,949 | 11.1 |
| 897-2,048 | 121 | 17.87 | 52% | 147.7 | 143.2 / 165.6 | 241,947 | 10.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 54.1 / 47.8 / 83.5 | 38.8 / 33.8 / 107.7 | 109.3 / 8.3 / 200.4 | 1.1 | 180.8 / 165.3 / 316.2 | 2.8 / 2.2 / 5.1 | 385.8 / 278.5 / 702.5 |
| miss | 49 | 56.5 / 33.2 / 125.8 | 84.2 / 108.0 / 125.6 | 672.7 / 400.7 / 2507.9 | 3.1 | 603.6 / 632.7 / 641.9 | 2.8 / 2.5 / 5.1 | 1419.8 / 1134.7 / 3371.2 |

### Session 8

Session: 16.69 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.67 | 94% | 6.1 | 0.6 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 1.01 | 6% | 101.3 | 68.3 / 70.2 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 6.2 / 6.2 / 7.9 | 1.1 / 1.0 / 1.1 | 0.2 / 0.2 / 0.2 | 1.0 | 91.9 / 90.0 / 109.3 | 0.5 / 0.5 / 0.6 | 99.9 / 98.6 / 117.2 |

### Session 9

Session: 12.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1009 | 8.37 | 67% | 8.3 | 0.7 / 0.8 | 0 | 15.9 |
| prompt rows 1-256 | 2 | 0.14 | 1% | 67.5 | 77.2 / 77.2 | 182 | 7.5 |
| 897-2,048 | 30 | 3.94 | 32% | 131.2 | 103.5 / 106.0 | 55,274 | 8.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 61.2 / 31.2 / 134.9 | 12.9 / 12.4 / 36.0 | 41.8 / 4.1 / 193.7 | 1.0 | 195.2 / 187.8 / 301.6 | 1.4 / 1.4 / 2.2 | 312.4 / 248.5 / 540.4 |
| miss | 54 | 11.8 / 9.0 / 25.4 | 78.4 / 68.1 / 138.0 | 142.2 / 80.4 / 466.9 | 1.4 | 324.7 / 301.7 / 450.1 | 2.5 / 2.6 / 3.6 | 559.6 / 547.6 / 916.2 |

### Session 10

Session: 30.78 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 972 | 15.27 | 50% | 15.7 | 1.3 / 1.9 | 0 | 61.9 |
| prompt rows 1-256 | 3 | 0.19 | 1% | 63.4 | 35.9 / 42.7 | 112 | 1.0 |
| 257-896 | 1 | 0.09 | 0% | 91.3 | 103.4 / 103.4 | 753 | 63.0 |
| 897-2,048 | 104 | 15.23 | 49% | 146.4 | 107.0 / 107.6 | 199,791 | 48.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 116.1 / 123.8 / 130.8 | 45.0 / 47.6 / 56.7 | 39.2 / 28.8 / 119.2 | 1.0 | 179.0 / 176.2 / 232.3 | 5.4 / 5.2 / 6.7 | 384.8 / 385.5 / 500.5 |
| miss | 195 | 24.8 / 9.4 / 66.8 | 106.7 / 138.7 / 142.3 | 660.6 / 148.1 / 2879.9 | 1.5 | 369.5 / 311.1 / 466.7 | 6.4 / 6.8 / 8.1 | 1168.1 / 623.5 / 3277.4 |

### Session 11

Session: 34.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 3068 | 31.05 | 90% | 10.1 | 0.8 / 1.2 | 0 | 31.9 |
| prompt rows 1-256 | 6 | 0.33 | 1% | 55.4 | 61.8 / 92.8 | 880 | 16.2 |
| 257-896 | 1 | 0.04 | 0% | 40.4 | 76.8 / 76.8 | 293 | 30.0 |
| 897-2,048 | 18 | 3.16 | 9% | 175.5 | 83.6 / 122.0 | 35,691 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 99 | 11.6 / 6.6 / 26.4 | 51.7 / 51.5 / 116.5 | 47.8 / 0.7 / 191.1 | 1.1 | 260.3 / 278.8 / 319.4 | 3.3 / 3.0 / 6.0 | 374.9 / 361.5 / 552.3 |

### Session 12

Session: 5.22 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 28 | 0.17 | 3% | 6.2 | 0.5 / 0.7 | 0 | 1.0 |
| 897-2,048 | 8 | 5.05 | 97% | 631.1 | 78.3 / 86.4 | 16,384 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 4 | 25.9 / 28.5 / 29.1 | 1.4 / 1.4 / 1.4 | 0.3 / 0.3 / 0.3 | 2.0 | 331.1 / 349.4 / 351.3 | 0.7 / 0.7 / 0.7 | 359.4 / 380.3 / 382.8 |

### Session 13

Session: 0.39 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 7 | 0.04 | 11% | 6.2 | 0.4 / 0.7 | 0 | 1.0 |
| 897-2,048 | 2 | 0.35 | 89% | 175.5 | 87.4 / 87.4 | 4,096 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 1 | 30.7 / 30.7 / 30.7 | 1.4 / 1.4 / 1.4 | 0.3 / 0.3 / 0.3 | 2.0 | 351.0 / 351.0 / 351.0 | 0.6 / 0.6 / 0.6 | 384.0 / 384.0 / 384.0 |

### Session 14

Session: 31.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2635 | 25.74 | 82% | 9.8 | 0.5 / 0.6 | 0 | 11.1 |
| prompt rows 1-256 | 4 | 0.04 | 0% | 10.3 | 31.2 / 38.7 | 53 | 13.0 |
| 897-2,048 | 115 | 5.60 | 18% | 48.7 | 72.5 / 73.5 | 122,827 | 12.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 120 | 7.3 / 7.4 / 8.9 | 15.7 / 6.1 / 50.1 | 1.4 / 0.2 / 0.2 | 1.0 | 124.2 / 106.6 / 147.9 | 1.6 / 1.7 / 2.2 | 150.3 / 138.0 / 200.9 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_base_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_base_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_base_w2b | 835590 | 580608 | 69.5% | 143 | 392 | 392 | 241 / 241 |
| nano_io_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_io_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_io_w2b | 835590 | 580608 | 69.5% | 142 | 392 | 392 | 241 / 241 |
| nano_pf1536_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 24 | 238 / 238 |
| nano_pf1536_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 238 / 238 |
| nano_pf1536_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 392 | 238 / 238 |
| nano_pf_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 25 | 237 / 237 |
| nano_pf_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 237 / 237 |
| nano_pf_w1s | 337920 | 71568 | 21.2% | 71 | 262 | 262 | 237 / 237 |
| nano_pf_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 237 / 237 |
| nano_pf_w2b | 835590 | 579584 | 69.4% | 143 | 392 | 392 | 237 / 237 |
| nano_pf_w3 | 57344 | 0 | 0.0% | 0 | 128 | 128 | 237 / 237 |
| nano_pyprof_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 25 | 237 / 237 |
| nano_pyprof_w2b | 835590 | 581632 | 69.6% | 143 | 391 | 391 | 237 / 237 |

## What each server logged

### nano_base

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 6.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_io

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_pf1536

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 238 state checkpoints, 11.42 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23443 blocks (375088 tokens, 11.45 GiB); 8.78 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.25, allocated 7.83), activation peak 0.25 GiB for 1536 tokens (allocated before: 7.83 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_pf

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 237 state checkpoints, 11.37 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23420 blocks (374720 tokens, 11.44 GiB); 8.78 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.25, allocated 7.83), activation peak 0.31 GiB for 2048 tokens (allocated before: 7.83 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_pyprof

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 237 state checkpoints, 11.37 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23420 blocks (374720 tokens, 11.44 GiB); 8.78 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.25, allocated 7.83), activation peak 0.31 GiB for 2048 tokens (allocated before: 7.83 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### sglang_w4a

```text
[2026-11-24 08:31:31] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 08:31:39] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 08:31:57] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 08:31:57] Using triton_attn as multimodal attention backend.
[2026-11-24 08:31:57] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 08:32:12] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 08:32:12] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-24 08:32:14] Warmed fused Mamba slot copy kernel in 1952.237 ms
[2026-11-24 08:32:14] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-24 08:32:14] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 08:32:14] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 08:32:14] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-24 08:40:51] Capture target prefill CUDA graph end. elapsed=517.15 s, mem usage=1.13 GB, avail mem=7.85 GB.
[2026-11-24 08:40:51] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.85 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.85 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-24 08:40:52] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-24 08:40:56] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=5.00 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-24 08:40:57] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-24 08:40:57] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
```

### vllm_w4a

```text
(APIServer pid=22621) INFO 11-24 08:20:59 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=22621) INFO 11-24 08:21:24 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=22621) INFO 11-24 08:21:25 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=22621) INFO 11-24 08:21:25 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=22918) INFO 11-24 08:21:42 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=22918) INFO 11-24 08:21:46 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=22918) INFO 11-24 08:21:46 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=22918) INFO 11-24 08:21:46 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=22918) INFO 11-24 08:21:46 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=22918) INFO 11-24 08:21:46 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=22918) INFO 11-24 08:21:51 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=22918) INFO 11-24 08:21:51 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=22918) INFO 11-24 08:21:51 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=22918) INFO 11-24 08:22:04 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=22918) INFO 11-24 08:22:04 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=22918) INFO 11-24 08:22:04 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=22918) INFO 11-24 08:22:04 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=22918) INFO 11-24 08:22:04 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=22918) INFO 11-24 08:22:23 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  6.09it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.49it/s]
C
```


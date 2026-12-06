# Run q6-20261128-012931-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 96 |
| install_venv | 0 | 132 |
| download_w4a | 0 | 136 |
| download_bf16 | 0 | 137 |
| install_sglang | 0 | 145 |
| nano_deps | 0 | 14 |
| tests | 1 | 3482 |
| nano | 0 | 138 |
| offline | 0 | 204 |
| serve | 0 | 9851 |
| quality | 0 | 121 |
| environment | 0 | 18 |

## Tests on the GPU

```text
2 failed, 2167 passed, 1 warning in 3477.84s (0:57:57)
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
| nano_forward_s | 5.020000 |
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
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.15 | 6.09 | 162 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.07 ms; the host's own work 0.41 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.04 | 8.04 | 1990 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.05 ms; the host's own work 0.66 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.43 | 15.42 | 4149 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.49 ms; the host's own work 1.46 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.09 | 26.09 | 4906 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.20 ms; the host's own work 2.50 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 256 | 512/256 | error: RuntimeError: Only 0 KV blocks fit in gpu_memory_utilization=0.9 but one max_mod | | | |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.41 | 6.41 | 156 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.49 | 8.51 | 1884 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.38 | 16.44 | 3907 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 27.05 | 27.25 | 4731 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 256 | 512/256 | 46.22 | 46.63 | 5539 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q6s | warmup | True | 600.5 | 45.60 | 127.06 | 0.10 | 31.56 | 3.48 | 183.00 |
| nano_q6s | alpaca_c1 | True | 351.3 | 22.62 | 26.73 | 0.07 | 8.55 | 2.74 | 702.07 |
| nano_q6s | alpaca_c4 | True | 1058.6 | 40.09 | 56.07 | 0.06 | 22.44 | 3.44 | 875.24 |
| nano_q6s | alpaca_c16 | True | 2306.8 | 53.78 | 97.95 | 0.06 | 27.28 | 6.14 | 1403.78 |
| nano_q6s | alpaca_c64 | True | 3909.2 | 78.71 | 268.00 | 14.10 | 39.59 | 15.13 | 3902.06 |
| nano_q6s | humaneval_c1 | True | 1110.3 | 27.72 | 32.65 | 0.05 | 8.38 | 0.66 | 129.27 |
| nano_q6s | humaneval_c4 | True | 2054.0 | 55.40 | 79.09 | 0.05 | 17.28 | 1.32 | 274.35 |
| nano_q6s | humaneval_c16 | True | 3156.2 | 109.24 | 234.27 | 0.10 | 50.38 | 3.97 | 932.58 |
| nano_q6s | humaneval_c64 | True | 4616.4 | 164.73 | 218.13 | 0.05 | 92.71 | 11.37 | 2552.56 |
| nano_q6s | gsm8k_c1 | True | 737.8 | 23.55 | 27.80 | 0.05 | 8.19 | 1.25 | 326.51 |
| nano_q6s | gsm8k_c16 | True | 3191.0 | 64.23 | 157.49 | 0.05 | 26.62 | 4.37 | 1169.10 |
| nano_q6s | long_c1 | True | 238.9 | 117.76 | 218.29 | 0.06 | 8.46 | 3.18 | 515.93 |
| nano_q6s | long_c16 | True | 770.4 | 266.51 | 1793.47 | 10.25 | 126.69 | 17.23 | 2444.88 |
| nano_q6s | gsm8k_think_c1 | True | 772.0 | 23.47 | 26.75 | 0.05 | 8.33 | 1.21 | 331.05 |
| nano_q6s | gsm8k_think_c16 | True | 3211.8 | 70.28 | 161.86 | 0.05 | 30.32 | 4.33 | 1183.89 |
| nano_q6s | warmup | True | 590.7 | 46.65 | 55.14 | 0.06 | 28.07 | 4.63 | 179.76 |
| nano_q6s | alpaca_c1s | True | 327.8 | 22.91 | 29.26 | 0.06 | 9.19 | 2.87 | 747.58 |
| nano_q6s | alpaca_c16s | True | 2169.6 | 54.63 | 86.23 | 0.06 | 28.06 | 6.39 | 1459.52 |
| nano_q6s | humaneval_c1s | True | 1022.8 | 28.87 | 33.19 | 0.05 | 8.92 | 0.72 | 143.07 |
| nano_q6s | humaneval_c16s | True | 2872.0 | 118.53 | 227.22 | 0.05 | 47.64 | 4.22 | 1021.39 |
| nano_q6s | warmup | True | 570.1 | 50.57 | 56.05 | 0.06 | 28.10 | 4.56 | 182.25 |
| nano_q6s | fewshot_c1 | True | 657.7 | 32.53 | 194.63 | 0.05 | 8.45 | 1.14 | 196.38 |
| nano_q6s | fewshot_c16 | True | 2449.2 | 66.33 | 229.97 | 0.05 | 35.93 | 5.34 | 687.63 |
| nano_q6s | fewshot_c64 | True | 3418.6 | 148.24 | 659.15 | 0.05 | 86.68 | 16.31 | 1997.66 |
| nano_q6s | docqa_c1 | True | 354.6 | 63.13 | 294.10 | 0.06 | 8.67 | 2.15 | 574.96 |
| nano_q6s | docqa_c16 | True | 1218.7 | 93.22 | 3755.94 | 0.05 | 123.84 | 7.47 | 1753.62 |
| nano_q6s | docqa_c64 | True | 2186.7 | 130.73 | 9975.46 | 0.06 | 134.45 | 17.98 | 4643.07 |
| nano_q6sp | warmup | True | 553.7 | 42.29 | 67.54 | 5.80 | 6.68 | 5.81 | 221.22 |
| nano_q6sp | alpaca_c1 | True | 180.6 | 21.51 | 23.76 | 5.46 | 5.62 | 5.46 | 1414.67 |
| nano_q6sp | alpaca_c4 | True | 596.5 | 29.30 | 48.76 | 5.83 | 6.82 | 5.90 | 1538.91 |
| nano_q6sp | alpaca_c16 | True | 1881.1 | 46.61 | 81.32 | 7.01 | 22.77 | 7.36 | 1909.89 |
| nano_q6sp | alpaca_c64 | True | 3937.6 | 77.26 | 264.25 | 13.99 | 26.91 | 14.71 | 3822.36 |
| nano_q6sp | humaneval_c1 | True | 178.7 | 24.90 | 32.25 | 5.47 | 5.65 | 5.47 | 899.88 |
| nano_q6sp | humaneval_c4 | True | 578.4 | 32.69 | 68.08 | 5.83 | 22.94 | 6.03 | 1018.15 |
| nano_q6sp | humaneval_c16 | True | 1743.6 | 51.33 | 232.73 | 7.07 | 24.03 | 8.16 | 1814.91 |
| nano_q6sp | humaneval_c64 | True | 3479.0 | 74.92 | 317.52 | 14.11 | 36.63 | 15.30 | 3422.88 |
| nano_q6sp | gsm8k_c1 | True | 180.1 | 23.57 | 28.09 | 5.47 | 5.68 | 5.47 | 1417.62 |
| nano_q6sp | gsm8k_c16 | True | 1983.2 | 87.69 | 150.67 | 7.03 | 23.83 | 7.30 | 1968.11 |
| nano_q6sp | long_c1 | True | 154.6 | 113.31 | 208.34 | 5.49 | 5.82 | 5.49 | 789.84 |
| nano_q6sp | long_c16 | True | 758.8 | 218.73 | 1705.60 | 7.50 | 118.81 | 18.17 | 2535.61 |
| nano_q6sp | gsm8k_think_c1 | True | 180.4 | 23.06 | 29.82 | 5.47 | 5.63 | 5.47 | 1417.89 |
| nano_q6sp | gsm8k_think_c16 | True | 2119.0 | 115.12 | 153.03 | 7.04 | 8.02 | 7.12 | 1933.17 |
| nano_q6sp | warmup | True | 562.1 | 43.92 | 50.40 | 5.82 | 6.75 | 5.81 | 223.56 |
| nano_q6sp | alpaca_c1s | True | 161.1 | 22.58 | 25.71 | 6.13 | 6.30 | 6.13 | 1585.45 |
| nano_q6sp | alpaca_c16s | True | 1685.3 | 47.41 | 85.57 | 7.69 | 23.13 | 8.03 | 2088.96 |
| nano_q6sp | humaneval_c1s | True | 159.5 | 26.17 | 33.18 | 6.13 | 6.41 | 6.14 | 1032.63 |
| nano_q6sp | humaneval_c16s | True | 1602.0 | 45.84 | 225.90 | 7.75 | 23.61 | 8.82 | 1996.89 |
| nano_q6sp | warmup | True | 570.0 | 40.48 | 47.06 | 5.80 | 6.68 | 5.81 | 220.26 |
| nano_q6sp | fewshot_c1 | True | 173.0 | 32.02 | 188.47 | 5.50 | 5.70 | 5.50 | 705.01 |
| nano_q6sp | fewshot_c16 | True | 1573.1 | 54.60 | 216.26 | 7.37 | 26.20 | 8.70 | 1025.53 |
| nano_q6sp | fewshot_c64 | True | 2897.8 | 80.86 | 666.17 | 15.65 | 34.21 | 19.45 | 2330.41 |
| nano_q6sp | docqa_c1 | True | 165.9 | 59.98 | 278.51 | 5.51 | 5.67 | 5.52 | 1269.28 |
| nano_q6sp | docqa_c16 | True | 1072.7 | 113.75 | 3616.96 | 8.16 | 120.91 | 8.84 | 2282.87 |
| nano_q6sp | docqa_c64 | True | 2192.6 | 88.42 | 9325.35 | 17.04 | 128.81 | 18.42 | 4777.30 |
| vllm_q6s | warmup | True | 418.9 | 91.26 | 106.01 | 6.80 | 7.69 | 6.76 | 299.64 |
| vllm_q6s | alpaca_c1 | True | 151.6 | 45.89 | 50.09 | 6.42 | 6.62 | 6.42 | 1681.57 |
| vllm_q6s | alpaca_c4 | True | 494.0 | 59.82 | 99.88 | 6.80 | 7.85 | 6.94 | 1842.77 |
| vllm_q6s | alpaca_c16 | True | 1474.9 | 99.91 | 126.05 | 8.09 | 47.35 | 9.28 | 2438.97 |
| vllm_q6s | alpaca_c64 | True | 3145.8 | 164.96 | 336.63 | 14.76 | 52.54 | 19.00 | 4663.58 |
| vllm_q6s | humaneval_c1 | True | 150.0 | 46.93 | 48.45 | 6.42 | 6.67 | 6.41 | 1073.27 |
| vllm_q6s | humaneval_c4 | True | 474.5 | 57.20 | 102.72 | 6.81 | 46.46 | 7.27 | 1226.05 |
| vllm_q6s | humaneval_c16 | True | 1406.4 | 101.25 | 255.10 | 8.14 | 48.71 | 10.28 | 2230.50 |
| vllm_q6s | humaneval_c64 | True | 2767.9 | 138.29 | 832.42 | 14.77 | 88.49 | 20.93 | 4282.12 |
| vllm_q6s | gsm8k_c1 | True | 151.7 | 46.76 | 54.61 | 6.42 | 6.66 | 6.42 | 1681.91 |
| vllm_q6s | gsm8k_c16 | True | 1623.2 | 139.41 | 182.09 | 8.11 | 47.37 | 8.92 | 2405.51 |
| vllm_q6s | long_c1 | True | 132.7 | 134.10 | 219.58 | 6.44 | 6.64 | 6.43 | 936.69 |
| vllm_q6s | long_c16 | True | 648.6 | 258.43 | 1933.57 | 8.56 | 117.63 | 21.37 | 2865.07 |
| vllm_q6s | gsm8k_think_c1 | True | 152.0 | 46.54 | 49.93 | 6.42 | 6.67 | 6.42 | 1682.49 |
| vllm_q6s | gsm8k_think_c16 | True | 1833.6 | 147.70 | 179.66 | 8.14 | 8.63 | 8.15 | 2230.96 |
| vllm_q6s | warmup | True | 421.3 | 88.45 | 98.57 | 6.81 | 7.72 | 6.76 | 297.50 |
| vllm_q6s | alpaca_c1s | True | 139.9 | 47.72 | 1994.25 | 6.51 | 6.71 | 6.51 | 1706.47 |
| vllm_q6s | alpaca_c16s | True | 1406.3 | 100.76 | 116.12 | 8.36 | 49.50 | 9.68 | 2531.21 |
| vllm_q6s | humaneval_c1s | True | 148.1 | 48.98 | 50.41 | 6.50 | 6.75 | 6.49 | 1087.57 |
| vllm_q6s | humaneval_c16s | True | 1384.6 | 66.67 | 264.07 | 8.35 | 49.33 | 10.52 | 2264.17 |
| vllm_q6s | warmup | True | 418.9 | 92.83 | 98.87 | 6.80 | 7.66 | 6.76 | 301.79 |
| vllm_q6s | fewshot_c1 | True | 142.9 | 63.24 | 211.65 | 6.49 | 6.69 | 6.48 | 835.59 |
| vllm_q6s | fewshot_c16 | True | 1045.2 | 117.93 | 734.93 | 8.60 | 54.62 | 13.00 | 1581.96 |
| vllm_q6s | fewshot_c64 | True | 1477.6 | 226.75 | 2729.05 | 17.33 | 171.72 | 39.71 | 4844.72 |
| vllm_q6s | docqa_c1 | True | 139.9 | 96.91 | 321.23 | 6.47 | 6.68 | 6.46 | 1510.96 |
| vllm_q6s | docqa_c16 | True | 913.9 | 164.23 | 4084.62 | 9.17 | 146.75 | 11.73 | 3045.83 |
| vllm_q6s | docqa_c64 | True | 1703.1 | 209.45 | 9551.20 | 18.42 | 155.10 | 27.31 | 7122.05 |
| vllm_q6s_mtp1 | warmup | True | 444.6 | 119.20 | 129.50 | 8.83 | 60.41 | 4.84 | 267.09 |
| vllm_q6s_mtp1 | alpaca_c1 | True | 206.7 | 56.33 | 61.00 | 8.26 | 8.56 | 4.54 | 1210.50 |
| vllm_q6s_mtp1 | alpaca_c4 | True | 645.3 | 74.28 | 128.21 | 8.86 | 60.51 | 5.38 | 1427.98 |
| vllm_q6s_mtp1 | alpaca_c16 | True | 1594.5 | 83.48 | 251.74 | 11.32 | 63.19 | 8.33 | 2171.89 |
| vllm_q6s_mtp1 | alpaca_c64 | True | 3333.8 | 158.53 | 357.30 | 24.95 | 70.44 | 17.75 | 4486.10 |
| vllm_q6s_mtp1 | humaneval_c1 | True | 220.4 | 58.67 | 63.34 | 8.30 | 8.96 | 4.18 | 731.78 |
| vllm_q6s_mtp1 | humaneval_c4 | True | 645.9 | 75.95 | 130.36 | 8.92 | 61.58 | 5.16 | 877.59 |
| vllm_q6s_mtp1 | humaneval_c16 | True | 1764.9 | 122.91 | 282.13 | 11.46 | 65.00 | 8.00 | 1775.25 |
| vllm_q6s_mtp1 | humaneval_c64 | True | 3045.3 | 198.22 | 973.70 | 25.18 | 106.72 | 18.55 | 3885.71 |
| vllm_q6s_mtp1 | gsm8k_c1 | True | 222.6 | 58.89 | 66.55 | 8.28 | 8.54 | 4.25 | 1132.82 |
| vllm_q6s_mtp1 | gsm8k_c16 | True | 1943.5 | 135.31 | 194.80 | 11.39 | 63.21 | 7.36 | 1981.19 |
| vllm_q6s_mtp1 | long_c1 | True | 159.4 | 145.33 | 228.28 | 8.76 | 9.25 | 5.05 | 779.17 |
| vllm_q6s_mtp1 | long_c16 | True | 654.1 | 387.30 | 2075.43 | 12.96 | 163.76 | 20.02 | 2891.74 |
| vllm_q6s_mtp1 | gsm8k_think_c1 | True | 223.4 | 57.51 | 62.02 | 8.29 | 8.54 | 4.25 | 1139.84 |
| vllm_q6s_mtp1 | gsm8k_think_c16 | True | 2118.1 | 187.95 | 204.04 | 11.44 | 63.17 | 6.86 | 1930.23 |
| vllm_q6s_mtp2 | warmup | True | 426.1 | 125.86 | 177.80 | 10.93 | 59.21 | 4.79 | 280.77 |
| vllm_q6s_mtp2 | alpaca_c1 | True | 220.6 | 60.12 | 64.82 | 10.03 | 10.32 | 4.27 | 1126.16 |
| vllm_q6s_mtp2 | alpaca_c4 | True | 682.2 | 75.85 | 130.26 | 10.96 | 60.34 | 5.18 | 1283.13 |
| vllm_q6s_mtp2 | alpaca_c16 | True | 1760.7 | 82.37 | 157.44 | 14.68 | 63.01 | 7.80 | 1884.31 |
| vllm_q6s_mtp2 | alpaca_c64 | True | 3410.8 | 167.72 | 365.79 | 34.89 | 67.57 | 16.99 | 4245.61 |
| vllm_q6s_mtp2 | humaneval_c1 | True | 260.0 | 60.36 | 66.74 | 10.07 | 10.37 | 3.46 | 614.71 |
| vllm_q6s_mtp2 | humaneval_c4 | True | 751.7 | 77.78 | 133.77 | 11.02 | 61.54 | 4.27 | 778.19 |
| vllm_q6s_mtp2 | humaneval_c16 | True | 1960.5 | 127.69 | 290.58 | 14.82 | 66.05 | 7.04 | 1523.60 |
| vllm_q6s_mtp2 | humaneval_c64 | True | 3255.8 | 237.97 | 958.28 | 35.16 | 108.68 | 17.01 | 3610.20 |
| vllm_q6s_mtp2 | gsm8k_c1 | True | 258.5 | 60.19 | 66.83 | 10.05 | 10.71 | 3.60 | 958.44 |
| vllm_q6s_mtp2 | gsm8k_c16 | True | 2196.8 | 135.16 | 199.11 | 14.74 | 63.41 | 6.39 | 1711.06 |
| vllm_q6s_mtp2 | long_c1 | True | 166.0 | 147.74 | 226.99 | 10.54 | 11.05 | 4.74 | 754.91 |
| vllm_q6s_mtp2 | long_c16 | True | 669.5 | 393.58 | 2100.95 | 16.47 | 168.66 | 18.68 | 2695.95 |
| vllm_q6s_mtp2 | gsm8k_think_c1 | True | 260.6 | 61.19 | 63.84 | 10.05 | 10.50 | 3.60 | 980.29 |
| vllm_q6s_mtp2 | gsm8k_think_c16 | True | 2263.9 | 185.84 | 202.26 | 14.82 | 63.00 | 6.39 | 1783.16 |
| vllm_q6s_mtp3 | warmup | True | 419.0 | 125.63 | 178.14 | 12.79 | 61.36 | 5.66 | 284.94 |
| vllm_q6s_mtp3 | alpaca_c1 | True | 214.0 | 60.30 | 61.67 | 11.81 | 12.09 | 4.38 | 1171.57 |
| vllm_q6s_mtp3 | alpaca_c4 | True | 682.1 | 77.94 | 135.14 | 12.83 | 60.39 | 5.30 | 1319.67 |
| vllm_q6s_mtp3 | alpaca_c16 | True | 1673.4 | 91.88 | 185.61 | 18.59 | 62.53 | 8.15 | 1937.18 |
| vllm_q6s_mtp3 | alpaca_c64 | True | 3241.4 | 179.39 | 380.65 | 44.21 | 68.47 | 17.70 | 4387.51 |
| vllm_q6s_mtp3 | humaneval_c1 | True | 280.8 | 61.02 | 67.31 | 11.85 | 12.69 | 3.15 | 580.13 |
| vllm_q6s_mtp3 | humaneval_c4 | True | 826.1 | 77.93 | 129.66 | 12.89 | 60.86 | 3.84 | 717.70 |
| vllm_q6s_mtp3 | humaneval_c16 | True | 2074.4 | 131.77 | 272.97 | 18.66 | 64.99 | 6.49 | 1427.95 |
| vllm_q6s_mtp3 | humaneval_c64 | True | 3288.5 | 285.08 | 1027.88 | 46.60 | 170.50 | 16.88 | 3595.10 |
| vllm_q6s_mtp3 | gsm8k_c1 | True | 269.9 | 61.77 | 65.93 | 11.83 | 12.49 | 3.44 | 906.46 |
| vllm_q6s_mtp3 | gsm8k_c16 | True | 2190.1 | 138.63 | 198.36 | 18.69 | 64.82 | 6.37 | 1709.15 |
| vllm_q6s_mtp3 | long_c1 | True | 158.9 | 147.55 | 227.60 | 12.32 | 12.88 | 5.05 | 769.88 |
| vllm_q6s_mtp3 | long_c16 | True | 652.6 | 344.72 | 2104.23 | 20.60 | 172.94 | 20.51 | 2776.28 |
| vllm_q6s_mtp3 | gsm8k_think_c1 | True | 274.5 | 62.98 | 65.00 | 11.84 | 12.18 | 3.35 | 916.38 |
| vllm_q6s_mtp3 | gsm8k_think_c16 | True | 2264.3 | 187.02 | 207.13 | 18.76 | 65.41 | 6.23 | 1746.19 |
| vllm_q6s_mtp3 | warmup | True | 418.3 | 121.47 | 181.17 | 12.82 | 61.44 | 5.68 | 287.29 |
| vllm_q6s_mtp3 | alpaca_c1s | True | 206.6 | 63.71 | 68.88 | 11.94 | 12.24 | 4.55 | 1193.43 |
| vllm_q6s_mtp3 | alpaca_c16s | True | 1604.7 | 92.16 | 148.96 | 19.47 | 65.27 | 8.50 | 1992.17 |
| vllm_q6s_mtp3 | humaneval_c1s | True | 277.5 | 63.98 | 68.14 | 11.96 | 12.68 | 3.17 | 585.68 |
| vllm_q6s_mtp3 | humaneval_c16s | True | 2035.0 | 117.12 | 285.31 | 19.46 | 97.80 | 6.56 | 1527.73 |
| vllm_q6s_mtp3 | warmup | True | 416.0 | 127.12 | 181.41 | 12.80 | 62.23 | 5.70 | 287.85 |
| vllm_q6s_mtp3 | fewshot_c1 | True | 236.4 | 65.99 | 222.49 | 12.70 | 13.00 | 3.61 | 529.70 |
| vllm_q6s_mtp3 | fewshot_c16 | True | 1152.8 | 188.54 | 794.24 | 21.33 | 108.55 | 11.41 | 1421.15 |
| vllm_q6s_mtp3 | fewshot_c64 | True | 1633.6 | 418.05 | 3240.04 | 104.64 | 200.98 | 33.45 | 4379.04 |
| vllm_q6s_mtp3 | docqa_c1 | True | 189.7 | 105.02 | 326.78 | 12.97 | 13.27 | 4.45 | 1101.26 |
| vllm_q6s_mtp3 | docqa_c16 | True | 961.0 | 193.28 | 4527.18 | 22.59 | 167.64 | 10.43 | 2542.92 |
| vllm_q6s_mtp3 | docqa_c64 | True | 1605.8 | 321.94 | 10873.71 | 66.14 | 199.89 | 27.92 | 7378.81 |
| vllm_q6s_df7 | warmup | True | 352.1 | 146.00 | 210.15 | 12.97 | 68.45 | 5.56 | 326.60 |
| vllm_q6s_df7 | alpaca_c1 | True | 243.8 | 66.10 | 70.10 | 11.33 | 11.68 | 3.73 | 990.15 |
| vllm_q6s_df7 | alpaca_c4 | True | 748.3 | 88.02 | 145.59 | 13.27 | 67.50 | 4.88 | 1199.60 |
| vllm_q6s_df7 | alpaca_c16 | True | 1459.8 | 109.84 | 177.16 | 24.93 | 73.30 | 9.55 | 2028.58 |
| vllm_q6s_df7 | alpaca_c64 | True | 2093.6 | 913.15 | 2705.98 | 72.83 | 89.35 | 24.66 | 6575.58 |
| vllm_q6s_df7 | humaneval_c1 | True | 510.2 | 67.14 | 70.12 | 11.38 | 12.36 | 1.49 | 310.84 |
| vllm_q6s_df7 | humaneval_c4 | True | 1246.0 | 89.69 | 144.00 | 13.30 | 67.90 | 2.30 | 483.29 |
| vllm_q6s_df7 | humaneval_c16 | True | 2512.2 | 162.92 | 299.83 | 25.23 | 105.75 | 5.27 | 1257.84 |
| vllm_q6s_df7 | humaneval_c64 | True | 3336.2 | 821.86 | 1912.29 | 117.30 | 189.41 | 13.94 | 3671.11 |
| vllm_q6s_df7 | gsm8k_c1 | True | 429.4 | 66.60 | 68.29 | 11.36 | 12.34 | 1.99 | 541.06 |
| vllm_q6s_df7 | gsm8k_c16 | True | 2399.3 | 160.87 | 220.15 | 25.14 | 73.92 | 5.48 | 1484.89 |
| vllm_q6s_df7 | long_c1 | True | 172.6 | 152.91 | 228.06 | 11.96 | 12.65 | 4.52 | 706.98 |
| vllm_q6s_df7 | long_c16 | True | 583.1 | 408.61 | 2113.35 | 27.77 | 178.63 | 22.26 | 3176.24 |
| vllm_q6s_df7 | gsm8k_think_c1 | True | 435.4 | 66.77 | 69.95 | 11.36 | 11.74 | 2.01 | 576.16 |
| vllm_q6s_df7 | gsm8k_think_c16 | True | 2391.0 | 156.34 | 219.26 | 25.16 | 76.19 | 5.56 | 1578.26 |
| vllm_q6s_df7 | warmup | True | 359.3 | 136.89 | 201.46 | 12.87 | 67.64 | 5.53 | 313.70 |
| vllm_q6s_df7 | alpaca_c1s | True | 242.4 | 67.48 | 69.28 | 11.51 | 11.84 | 3.60 | 975.63 |
| vllm_q6s_df7 | alpaca_c16s | True | 1376.7 | 111.74 | 187.48 | 26.18 | 71.90 | 9.73 | 2128.93 |
| vllm_q6s_df7 | humaneval_c1s | True | 488.2 | 68.44 | 70.99 | 11.53 | 12.51 | 1.54 | 314.98 |
| vllm_q6s_df7 | humaneval_c16s | True | 2400.8 | 159.41 | 294.79 | 26.11 | 107.03 | 5.37 | 1283.85 |
| vllm_q6s_df7 | warmup | True | 357.3 | 136.10 | 211.24 | 13.01 | 72.48 | 5.54 | 308.33 |
| vllm_q6s_df7 | fewshot_c1 | True | 355.7 | 70.70 | 223.70 | 12.44 | 13.36 | 2.15 | 379.32 |
| vllm_q6s_df7 | fewshot_c16 | True | 1232.8 | 248.57 | 833.68 | 28.99 | 129.08 | 9.71 | 1372.58 |
| vllm_q6s_df7 | fewshot_c64 | True | 1577.0 | 1303.86 | 3751.48 | 154.05 | 210.26 | 28.40 | 4564.51 |
| vllm_q6s_df7 | docqa_c1 | True | 231.7 | 112.59 | 328.68 | 12.78 | 13.18 | 3.40 | 879.97 |
| vllm_q6s_df7 | docqa_c16 | True | 912.0 | 230.13 | 4581.67 | 30.27 | 178.41 | 11.18 | 2645.22 |
| vllm_q6s_df7 | docqa_c64 | True | 611.3 | 11169.16 | 15774.42 | 198.88 | 222.84 | 54.98 | 22973.14 |
| vllm_q6s_df15 | warmup | True | 375.8 | 94.00 | 148.12 | 17.09 | 70.35 | 5.42 | 264.77 |
| vllm_q6s_df15 | alpaca_c1 | True | 221.2 | 68.71 | 75.50 | 12.88 | 13.39 | 4.01 | 1080.27 |
| vllm_q6s_df15 | alpaca_c4 | True | 609.9 | 93.95 | 153.37 | 17.61 | 68.27 | 6.26 | 1528.73 |
| vllm_q6s_df15 | alpaca_c16 | True | 1079.6 | 139.02 | 200.15 | 41.52 | 74.21 | 13.12 | 2775.22 |
| vllm_q6s_df15 | alpaca_c64 | True | 1102.9 | 7159.69 | 9336.35 | 67.62 | 79.36 | 22.13 | 11956.56 |
| vllm_q6s_df15 | humaneval_c1 | True | 677.0 | 69.63 | 72.30 | 12.94 | 14.43 | 0.94 | 225.18 |
| vllm_q6s_df15 | humaneval_c4 | True | 1422.8 | 95.72 | 163.36 | 17.63 | 72.10 | 1.83 | 436.56 |
| vllm_q6s_df15 | humaneval_c16 | True | 2686.5 | 198.82 | 305.08 | 42.12 | 109.02 | 4.35 | 1091.07 |
| vllm_q6s_df15 | humaneval_c64 | True | 2851.1 | 2763.69 | 3445.25 | 76.88 | 115.61 | 6.86 | 4224.91 |
| vllm_q6s_df15 | gsm8k_c1 | True | 468.1 | 69.27 | 72.89 | 12.91 | 14.22 | 1.77 | 489.16 |
| vllm_q6s_df15 | gsm8k_c16 | True | 2097.4 | 187.23 | 221.78 | 41.74 | 73.99 | 6.24 | 1682.69 |
| vllm_q6s_df15 | long_c1 | True | 153.1 | 190.61 | 225.30 | 13.53 | 14.53 | 5.12 | 825.39 |
| vllm_q6s_df15 | long_c16 | True | 478.2 | 477.44 | 2316.64 | 44.39 | 182.58 | 27.42 | 3851.79 |
| vllm_q6s_df15 | gsm8k_think_c1 | True | 489.6 | 69.74 | 71.70 | 12.93 | 14.20 | 1.68 | 497.86 |
| vllm_q6s_df15 | gsm8k_think_c16 | True | 2233.5 | 160.66 | 228.25 | 41.63 | 74.92 | 5.89 | 1673.87 |
| vllm_q6s_df15 | warmup | True | 380.3 | 93.75 | 144.73 | 16.95 | 68.86 | 5.41 | 262.86 |
| vllm_q6s_df15 | alpaca_c1s | True | 220.1 | 70.44 | 73.21 | 13.16 | 13.53 | 4.08 | 1106.35 |
| vllm_q6s_df15 | alpaca_c16s | True | 995.5 | 159.98 | 224.21 | 43.56 | 75.44 | 14.39 | 2953.87 |
| vllm_q6s_df15 | humaneval_c1s | True | 624.7 | 71.66 | 74.35 | 13.17 | 14.78 | 1.07 | 235.78 |
| vllm_q6s_df15 | humaneval_c16s | True | 2438.7 | 208.84 | 308.36 | 43.89 | 113.55 | 4.78 | 1151.88 |
| vllm_q6s_df15 | warmup | True | 377.2 | 94.11 | 140.97 | 17.05 | 72.41 | 5.42 | 261.71 |
| vllm_q6s_df15 | fewshot_c1 | True | 408.6 | 72.65 | 201.07 | 13.99 | 14.42 | 1.81 | 317.04 |
| vllm_q6s_df15 | fewshot_c16 | True | 1364.9 | 231.58 | 579.95 | 44.94 | 118.43 | 8.20 | 1191.36 |
| vllm_q6s_df15 | fewshot_c64 | True | 1487.1 | 3551.37 | 4500.06 | 112.94 | 152.22 | 14.46 | 5054.30 |
| vllm_q6s_df15 | docqa_c1 | True | 227.4 | 75.44 | 302.90 | 14.34 | 14.69 | 3.57 | 918.47 |
| vllm_q6s_df15 | docqa_c16 | True | 769.2 | 213.79 | 4923.88 | 47.07 | 177.81 | 13.60 | 3120.34 |
| vllm_q6s_df15 | docqa_c64 | True | 474.4 | 20602.77 | 24789.75 | 161.10 | 201.85 | 39.53 | 29511.09 |
| sglang_q6s | warmup | True | 229.5 | 234.01 | 642.13 | 6.63 | 8.91 | 6.62 | 532.56 |
| sglang_q6s | alpaca_c1 | True | 156.2 | 49.92 | 57.34 | 6.21 | 6.47 | 6.20 | 1631.41 |
| sglang_q6s | alpaca_c4 | True | 495.8 | 56.67 | 197.06 | 6.64 | 9.53 | 6.96 | 1807.25 |
| sglang_q6s | alpaca_c16 | True | 1401.4 | 100.66 | 295.79 | 7.95 | 46.96 | 9.44 | 2495.77 |
| sglang_q6s | alpaca_c64 | True | 724.6 | 5955.15 | 15067.32 | 52.32 | 109.66 | 57.31 | 17077.68 |
| sglang_q6s | humaneval_c1 | True | 153.5 | 56.09 | 58.84 | 6.21 | 6.74 | 6.21 | 1049.30 |
| sglang_q6s | humaneval_c4 | True | 465.6 | 60.28 | 218.47 | 6.64 | 48.92 | 7.28 | 1304.53 |
| sglang_q6s | humaneval_c16 | True | 1357.0 | 67.80 | 307.91 | 7.99 | 53.10 | 10.72 | 2300.82 |
| sglang_q6s | humaneval_c64 | True | 735.7 | 6245.48 | 10999.76 | 51.84 | 152.10 | 59.12 | 16716.97 |
| sglang_q6s | gsm8k_c1 | True | 156.0 | 54.39 | 59.61 | 6.21 | 6.42 | 6.21 | 1637.53 |
| sglang_q6s | gsm8k_c16 | True | 1635.5 | 133.93 | 194.05 | 7.95 | 46.02 | 8.92 | 2402.75 |
| sglang_q6s | long_c1 | True | 136.4 | 141.67 | 220.86 | 6.24 | 6.66 | 6.23 | 932.63 |
| sglang_q6s | long_c16 | True | 658.3 | 240.45 | 1933.22 | 8.38 | 225.26 | 21.18 | 2818.12 |
| sglang_q6s | gsm8k_think_c1 | True | 156.4 | 53.90 | 56.92 | 6.21 | 6.48 | 6.21 | 1637.39 |
| sglang_q6s | gsm8k_think_c16 | True | 1836.2 | 185.72 | 228.10 | 7.97 | 8.74 | 7.99 | 2222.33 |
| sglang_q6s_nextn | warmup | True | 170.6 | 104.85 | 1079.52 | 16.04 | 409.48 | 8.77 | 438.16 |
| sglang_q6s_nextn | alpaca_c1 | True | 184.4 | 59.86 | 122.94 | 13.74 | 14.59 | 5.13 | 1367.52 |
| sglang_q6s_nextn | alpaca_c4 | True | 577.5 | 72.98 | 118.02 | 15.20 | 47.91 | 6.26 | 1555.08 |
| sglang_q6s_nextn | alpaca_c16 | True | 1186.7 | 92.54 | 914.18 | 22.52 | 80.30 | 10.61 | 2718.67 |
| sglang_q6s_nextn | alpaca_c64 | True | 1310.8 | 7347.08 | 8218.29 | 27.45 | 85.30 | 13.35 | 10308.60 |
| sglang_q6s_nextn | humaneval_c1 | True | 241.6 | 65.65 | 70.79 | 13.74 | 14.66 | 3.70 | 670.52 |
| sglang_q6s_nextn | humaneval_c4 | True | 696.1 | 79.86 | 147.59 | 15.23 | 53.50 | 4.69 | 903.42 |
| sglang_q6s_nextn | humaneval_c16 | True | 1622.8 | 114.99 | 334.06 | 22.63 | 137.36 | 8.66 | 1839.73 |
| sglang_q6s_nextn | humaneval_c64 | True | 1594.5 | 5663.92 | 6872.61 | 28.38 | 91.13 | 10.48 | 7946.05 |
| sglang_q6s_nextn | gsm8k_c1 | True | 233.6 | 64.78 | 75.57 | 13.73 | 14.60 | 3.97 | 1055.36 |
| sglang_q6s_nextn | gsm8k_c16 | True | 1778.8 | 126.13 | 214.08 | 22.55 | 124.44 | 8.01 | 2121.34 |
| sglang_q6s_nextn | long_c1 | True | 146.5 | 157.45 | 239.12 | 13.79 | 14.63 | 5.61 | 842.18 |
| sglang_q6s_nextn | long_c16 | True | 603.0 | 287.07 | 2031.68 | 23.30 | 293.91 | 22.66 | 3040.53 |
| sglang_q6s_nextn | gsm8k_think_c1 | True | 236.7 | 64.21 | 68.98 | 13.74 | 14.59 | 3.91 | 1058.08 |
| sglang_q6s_nextn | gsm8k_think_c16 | True | 1821.9 | 127.88 | 239.18 | 22.58 | 131.48 | 7.84 | 2133.15 |
| nano_q6 | warmup | True | 583.9 | 473.06 | 1333.49 | 7.40 | 119.69 | 19.52 | 1717.19 |
| nano_q6 | w1_c1 | True | 179.5 | 25.09 | 40.45 | 5.48 | 5.85 | 5.48 | 1423.17 |
| nano_q6 | w1_c4 | True | 657.6 | 45.98 | 50.88 | 5.89 | 6.92 | 5.91 | 1551.63 |
| nano_q6 | w1_c16 | True | 1586.4 | 114.46 | 1181.49 | 7.42 | 116.37 | 7.78 | 2170.24 |
| nano_q6 | w1_c64 | True | 2105.7 | 490.77 | 3971.06 | 15.47 | 124.62 | 32.17 | 8668.17 |
| nano_q6 | w1u_c1 | True | 159.9 | 100.91 | 121.01 | 5.48 | 5.98 | 5.48 | 797.52 |
| nano_q6 | w1u_c16 | True | 925.7 | 473.13 | 1341.73 | 7.41 | 119.44 | 13.49 | 2185.67 |
| nano_q6 | w1s_c1 | True | 153.5 | 96.32 | 116.78 | 6.14 | 6.37 | 6.15 | 1664.81 |
| nano_q6 | w1s_c16 | True | 1307.9 | 464.10 | 1046.09 | 8.10 | 116.93 | 11.02 | 3278.61 |
| nano_q6 | w1s_c64 | True | 2090.0 | 491.66 | 4028.04 | 15.59 | 124.91 | 32.29 | 8695.36 |
| nano_q6 | w2b | True | 717.5 | 209.34 | 4365.26 | 8.54 | 129.17 | 13.93 | 2180.32 |
| nano_q6 | w3_bg | True | 2957.3 | 331.58 | 718.78 | 10.07 | 12.04 | 10.46 | 11054.96 |
| nano_q6 | w3_fg | True | 2.0 | 400.00 | 679.76 | 6.36 | 120.97 | 6.10 | 451.31 |
| nano_q6 | w1r_r4 | True | 966.2 | 118.25 | 370.64 | 7.33 | 57.14 | 11.52 | 3128.64 |
| vllm_q6 | warmup | True | 514.6 | 664.57 | 1496.57 | 8.45 | 136.98 | 20.50 | 1952.42 |
| vllm_q6 | w1_c1 | True | 150.7 | 56.80 | 68.34 | 6.43 | 6.74 | 6.43 | 1695.85 |
| vllm_q6 | w1_c4 | True | 526.9 | 170.41 | 206.14 | 6.92 | 7.23 | 6.92 | 1934.32 |
| vllm_q6 | w1_c16 | True | 1276.8 | 507.02 | 1275.50 | 8.48 | 128.33 | 10.03 | 2930.66 |
| vllm_q6 | w1_c64 | True | 1804.3 | 732.57 | 3997.22 | 16.46 | 152.54 | 35.32 | 9702.32 |
| vllm_q6 | w1u_c1 | True | 134.8 | 132.30 | 143.11 | 6.43 | 6.65 | 6.42 | 947.70 |
| vllm_q6 | w1u_c16 | True | 815.8 | 640.46 | 1481.60 | 8.47 | 137.51 | 14.56 | 2488.68 |
| vllm_q6 | w1s_c1 | True | 142.6 | 130.90 | 161.15 | 6.51 | 6.75 | 6.51 | 1792.25 |
| vllm_q6 | w1s_c16 | True | 1158.1 | 642.23 | 1085.81 | 8.75 | 131.53 | 11.69 | 3601.34 |
| vllm_q6 | w1s_c64 | True | 1753.6 | 596.67 | 4022.74 | 17.33 | 151.51 | 36.48 | 9923.28 |
| vllm_q6 | w2b | True | 643.5 | 275.42 | 4593.02 | 9.59 | 154.27 | 15.55 | 2512.03 |
| vllm_q6 | w3_bg | True | 2780.6 | 383.94 | 779.55 | 10.44 | 12.67 | 11.12 | 11758.56 |
| vllm_q6 | w3_fg | True | 2.0 | 439.06 | 808.25 | 6.57 | 64.40 | 5.90 | 479.80 |
| vllm_q6 | w1r_r4 | True | 954.4 | 225.22 | 413.30 | 9.22 | 87.82 | 15.77 | 4268.55 |
| sglang_q6 | warmup | True | 524.8 | 893.11 | 1449.93 | 8.28 | 222.19 | 17.14 | 1948.52 |
| sglang_q6 | w1_c1 | True | 151.0 | 104.84 | 123.25 | 6.23 | 6.53 | 6.22 | 1691.66 |
| sglang_q6 | w1_c4 | True | 530.0 | 130.53 | 366.03 | 6.72 | 7.42 | 6.72 | 1910.71 |
| sglang_q6 | w1_c16 | True | 1266.1 | 839.39 | 1402.24 | 8.31 | 8.96 | 9.16 | 3522.75 |
| sglang_q6 | w1_c64 | True | 644.3 | 3611.35 | 19002.17 | 51.75 | 57.16 | 56.49 | 16967.56 |
| sglang_q6 | w1u_c1 | True | 142.1 | 108.26 | 124.78 | 6.23 | 6.86 | 6.22 | 897.94 |
| sglang_q6 | w1u_c16 | True | 828.0 | 867.90 | 1440.93 | 8.30 | 15.91 | 12.72 | 2463.07 |
| sglang_q6 | w1s_c1 | True | 21.1 | 104.99 | 94977.25 | 6.38 | 7.04 | 6.37 | 1730.83 |
| sglang_q6 | w1s_c16 | True | 1199.0 | 838.66 | 1402.06 | 8.56 | 9.16 | 9.42 | 3588.21 |
| sglang_q6 | w1s_c64 | True | 649.0 | 3599.21 | 18866.32 | 51.75 | 56.44 | 56.08 | 16831.26 |
| sglang_q6 | w2b | True | 559.8 | 1156.55 | 5024.20 | 9.38 | 17.44 | 13.53 | 2970.57 |
| sglang_q6 | w3_bg | True | 2658.8 | 521.26 | 789.34 | 10.72 | 13.25 | 11.66 | 12406.47 |
| sglang_q6 | w3_fg | True | 2.0 | 410.37 | 774.11 | 6.44 | 221.50 | 6.14 | 453.00 |
| sglang_q6 | w1r_r4 | True | 957.5 | 125.00 | 450.23 | 8.56 | 103.38 | 14.49 | 3862.42 |

## nano's step trace: nano_q6 (15 sessions, one per workload)

### Session 0

Session: 18.28 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 118 | 0.91 | 26% | 7.7 | 0.7 / 0.8 | 0 | 15.2 |
| prompt rows 1-256 | 2 | 0.04 | 1% | 18.0 | 52.5 / 52.5 | 179 | 15.0 |
| 897-2,048 | 22 | 2.52 | 73% | 114.7 | 90.9 / 91.9 | 32,589 | 8.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 31.0 / 15.5 / 78.8 | 81.4 / 97.5 / 110.7 | 203.8 / 115.5 / 703.3 | 1.6 | 283.0 / 299.5 / 355.1 | 0.9 / 0.9 / 1.3 | 600.1 / 470.2 / 1191.0 |

### Session 1

Session: 29.21 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 13.99 | 98% | 5.5 | 0.5 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.25 | 2% | 25.0 | 15.8 / 17.0 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.9 / 4.7 / 6.2 | 0.9 / 0.9 / 1.0 | 2.1 / 0.7 / 14.5 | 1.0 | 16.9 / 16.5 / 18.6 | 0.3 / 0.3 / 0.4 | 25.1 / 23.7 / 40.1 |

### Session 2

Session: 21.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.04 | 97% | 5.9 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.18 | 3% | 22.4 | 20.2 / 20.7 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 8.0 / 7.6 / 12.7 | 7.2 / 6.4 / 14.9 | 1.5 / 1.7 / 1.8 | 1.0 | 26.4 / 22.3 / 39.8 | 0.5 / 0.5 / 0.6 | 43.7 / 43.3 / 47.9 |

### Session 3

Session: 27.81 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1011 | 7.61 | 74% | 7.5 | 0.5 / 0.6 | 0 | 15.9 |
| prompt rows 1-256 | 11 | 0.23 | 2% | 20.6 | 21.0 / 52.2 | 691 | 6.4 |
| 897-2,048 | 22 | 2.46 | 24% | 112.0 | 91.0 / 92.2 | 32,589 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 34.7 / 35.9 / 56.9 | 11.0 / 10.2 / 21.5 | 2.5 / 2.4 / 3.3 | 1.0 | 38.2 / 44.8 / 46.6 | 0.8 / 0.8 / 1.1 | 87.2 / 89.4 / 98.5 |
| miss | 32 | 11.6 / 9.3 / 18.8 | 64.8 / 47.3 / 107.8 | 197.9 / 116.7 / 587.7 | 1.6 | 286.2 / 346.3 / 357.0 | 0.9 / 0.8 / 1.4 | 561.5 / 469.6 / 1054.9 |

### Session 4

Session: 46.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 932 | 14.39 | 46% | 15.4 | 0.9 / 1.0 | 0 | 62.0 |
| prompt rows 1-256 | 12 | 0.34 | 1% | 28.1 | 22.1 / 24.6 | 802 | 24.8 |
| 257-896 | 2 | 0.11 | 0% | 52.7 | 70.8 / 70.8 | 705 | 61.5 |
| 897-2,048 | 137 | 16.25 | 52% | 118.6 | 93.1 / 94.1 | 199,149 | 51.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 159.6 / 149.0 / 304.3 | 18.0 / 14.6 / 35.5 | 4.4 / 3.0 / 5.6 | 1.0 | 78.3 / 48.0 / 184.4 | 1.7 / 1.5 / 2.5 | 262.0 / 207.3 / 525.4 |
| miss | 195 | 20.1 / 9.0 / 41.5 | 89.6 / 103.9 / 110.6 | 603.4 / 0.4 / 2511.0 | 1.6 | 312.5 / 359.8 / 368.2 | 1.8 / 1.8 / 2.2 | 1027.3 / 487.1 / 2866.6 |

### Session 5

Session: 23.39 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 6.97 | 87% | 5.5 | 0.4 / 0.4 | 0 | 1.0 |
| 897-2,048 | 10 | 1.02 | 13% | 102.2 | 44.2 / 47.8 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.3 / 7.4 / 8.8 | 0.9 / 0.9 / 1.2 | 0.1 / 0.1 / 0.1 | 1.0 | 92.3 / 90.8 / 112.4 | 0.5 / 0.5 / 0.6 | 101.1 / 99.4 / 121.1 |

### Session 6

Session: 23.66 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 484 | 3.73 | 42% | 7.7 | 0.5 / 0.6 | 0 | 15.8 |
| prompt rows 1-256 | 4 | 0.07 | 1% | 18.5 | 52.7 / 52.7 | 395 | 15.0 |
| 897-2,048 | 44 | 5.03 | 57% | 114.2 | 90.9 / 92.1 | 65,141 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 18.6 / 8.6 / 59.5 | 70.9 / 99.2 / 109.0 | 127.8 / 0.3 / 498.3 | 1.6 | 288.6 / 350.2 / 356.1 | 1.0 / 1.0 / 1.4 | 506.8 / 470.2 / 965.4 |

### Session 7

Session: 32.10 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.69 | 94% | 6.2 | 0.4 / 0.6 | 0 | 1.0 |
| 897-2,048 | 10 | 0.98 | 6% | 98.4 | 33.7 / 39.2 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 5.0 / 4.7 / 6.0 | 0.9 / 0.9 / 1.1 | 0.2 / 0.2 / 0.3 | 1.0 | 90.5 / 88.3 / 109.4 | 0.5 / 0.5 / 0.6 | 97.1 / 94.6 / 116.8 |

### Session 8

Session: 29.89 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1001 | 8.20 | 66% | 8.2 | 0.6 / 0.6 | 0 | 15.9 |
| prompt rows 1-256 | 6 | 0.16 | 1% | 26.5 | 24.4 / 37.4 | 493 | 10.2 |
| 897-2,048 | 37 | 4.14 | 33% | 112.0 | 54.4 / 62.2 | 54,963 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 20.1 / 21.6 / 35.6 | 13.1 / 13.7 / 25.2 | 2.9 / 3.2 / 3.3 | 1.0 | 95.4 / 66.2 / 144.6 | 0.9 / 0.9 / 1.2 | 132.4 / 96.4 / 198.4 |
| miss | 54 | 16.0 / 8.9 / 42.8 | 65.4 / 52.7 / 107.5 | 128.4 / 0.4 / 577.3 | 1.6 | 281.9 / 293.5 / 351.4 | 1.0 / 1.0 / 1.5 | 492.8 / 464.1 / 903.1 |

### Session 9

Session: 49.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 949 | 14.62 | 47% | 15.4 | 0.9 / 1.0 | 0 | 61.0 |
| prompt rows 1-256 | 11 | 0.31 | 1% | 28.2 | 21.9 / 29.3 | 789 | 24.2 |
| 257-896 | 2 | 0.10 | 0% | 52.2 | 77.4 / 77.4 | 689 | 60.0 |
| 897-2,048 | 137 | 16.28 | 52% | 118.9 | 94.0 / 94.8 | 199,178 | 51.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 218.2 / 222.7 / 292.7 | 20.0 / 16.4 / 32.5 | 11.1 / 3.1 / 64.5 | 1.0 | 76.1 / 49.6 / 164.4 | 1.6 / 1.4 / 3.0 | 327.0 / 311.4 / 500.2 |
| miss | 195 | 19.0 / 8.9 / 37.4 | 90.6 / 104.1 / 110.6 | 621.5 / 0.5 / 2630.6 | 1.6 | 312.8 / 359.4 / 368.6 | 1.8 / 1.8 / 2.3 | 1045.8 / 487.8 / 3100.8 |

### Session 10

Session: 49.42 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1383 | 12.40 | 36% | 9.0 | 0.7 / 0.8 | 0 | 15.5 |
| prompt rows 1-256 | 96 | 3.24 | 9% | 33.7 | 23.3 / 24.0 | 24,576 | 12.4 |
| 257-896 | 15 | 0.82 | 2% | 54.4 | 67.2 / 83.5 | 7,034 | 13.2 |
| 897-2,048 | 146 | 17.75 | 52% | 121.6 | 110.8 / 129.7 | 221,324 | 10.9 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 63.6 / 51.2 / 109.5 | 22.8 / 9.9 / 60.1 | 117.0 / 1.4 / 372.1 | 1.1 | 111.2 / 72.3 / 250.0 | 1.0 / 0.6 / 2.0 | 315.7 / 162.0 / 696.4 |
| miss | 49 | 81.8 / 45.5 / 243.0 | 55.3 / 64.6 / 96.1 | 650.5 / 373.2 / 2320.5 | 3.7 | 549.7 / 613.4 / 624.4 | 1.5 / 0.9 / 3.1 | 1338.7 / 1112.5 / 3237.6 |

### Session 11

Session: 38.07 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 3065 | 30.91 | 88% | 10.1 | 0.7 / 0.9 | 0 | 31.9 |
| prompt rows 1-256 | 3 | 0.19 | 1% | 62.8 | 24.2 / 25.3 | 768 | 13.7 |
| 257-896 | 4 | 0.25 | 1% | 63.2 | 70.2 / 81.8 | 2,230 | 22.0 |
| 897-2,048 | 23 | 3.66 | 10% | 159.3 | 83.4 / 108.5 | 33,866 | 14.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 99 | 11.2 / 6.6 / 30.6 | 54.4 / 50.8 / 105.6 | 48.6 / 0.4 / 228.6 | 1.2 | 223.7 / 232.4 / 342.7 | 1.6 / 1.5 / 2.6 | 339.6 / 335.8 / 537.8 |

### Session 12

Session: 9.26 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 28 | 0.16 | 3% | 5.9 | 0.5 / 0.7 | 0 | 1.0 |
| 897-2,048 | 12 | 5.08 | 97% | 423.1 | 53.2 / 102.5 | 16,384 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 4 | 26.8 / 28.9 / 32.6 | 1.4 / 1.4 / 1.5 | 0.3 / 0.3 / 0.3 | 3.0 | 353.1 / 372.5 / 373.0 | 0.7 / 0.7 / 0.7 | 382.3 / 404.3 / 407.3 |

### Session 13

Session: 16.90 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 7 | 0.04 | 10% | 5.7 | 0.5 / 0.8 | 0 | 1.0 |
| 897-2,048 | 3 | 0.37 | 90% | 123.8 | 56.6 / 101.7 | 4,096 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 1 | 29.1 / 29.1 / 29.1 | 1.4 / 1.4 / 1.4 | 0.3 / 0.3 / 0.3 | 3.0 | 371.5 / 371.5 / 371.5 | 0.7 / 0.7 / 0.7 | 402.9 / 402.9 / 402.9 |

### Session 14

Session: 31.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2793 | 23.57 | 75% | 8.4 | 0.5 / 0.6 | 0 | 10.5 |
| 257-896 | 2 | 0.12 | 0% | 61.1 | 70.7 / 70.7 | 1,035 | 6.5 |
| 897-2,048 | 117 | 7.55 | 24% | 64.5 | 48.6 / 50.8 | 121,845 | 11.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 120 | 7.2 / 7.2 / 9.0 | 13.8 / 5.7 / 45.3 | 1.6 / 0.2 / 0.2 | 1.0 | 116.9 / 102.5 / 150.0 | 0.7 / 0.7 / 0.9 | 140.1 / 116.5 / 201.7 |

## nano's step trace: nano_q6s (27 sessions, one per workload)

### Session 0

Session: 15.49 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.50 | 63% | 10.4 | 0.5 / 1.9 | 0 | 3.2 |
| prompt rows 1-256 | 11 | 0.29 | 37% | 26.2 | 23.8 / 29.6 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 8.0 / 0.7 / 56.7 | 15.4 / 7.3 / 31.5 | 5.4 / 8.7 / 9.8 | 1.0 | 27.3 / 24.4 / 31.2 | 1.1 / 0.6 / 2.6 | 57.1 / 45.0 / 120.4 |

### Session 1

Session: 30.22 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1898 | 14.99 | 97% | 7.9 | 0.5 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 3% | 21.9 | 18.6 / 19.3 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.6 / 0.7 | 1.8 / 0.8 / 4.9 | 0.1 / 0.1 / 0.1 | 1.0 | 19.0 / 18.9 / 19.6 | 0.4 / 0.4 / 0.5 | 21.9 / 21.0 / 24.5 |

### Session 2

Session: 19.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 527 | 4.40 | 90% | 8.3 | 0.5 / 0.5 | 0 | 3.8 |
| prompt rows 1-256 | 21 | 0.51 | 10% | 24.4 | 22.9 / 28.0 | 571 | 2.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.8 / 0.6 / 1.7 | 6.9 / 5.3 / 19.0 | 6.6 / 8.1 / 8.2 | 1.0 | 24.5 / 23.6 / 29.2 | 0.5 / 0.5 / 0.6 | 39.3 / 38.3 / 51.1 |

### Session 3

Session: 20.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 349 | 4.46 | 81% | 12.8 | 0.6 / 0.6 | 0 | 13.2 |
| prompt rows 1-256 | 37 | 0.99 | 18% | 26.8 | 26.2 / 27.1 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 52.0 | 27.9 / 27.9 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.9 / 0.6 / 11.8 | 11.6 / 10.1 / 20.0 | 8.3 / 12.7 / 14.2 | 1.0 | 32.0 / 26.5 / 51.0 | 1.1 / 0.8 / 2.4 | 56.1 / 51.4 / 82.6 |

### Session 4

Session: 28.57 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 639 | 11.49 | 83% | 18.0 | 0.8 / 2.0 | 0 | 57.0 |
| prompt rows 1-256 | 105 | 2.04 | 15% | 19.4 | 24.5 / 27.2 | 3,814 | 60.8 |
| 257-896 | 3 | 0.13 | 1% | 42.3 | 32.9 / 34.1 | 882 | 28.7 |
| 897-2,048 | 1 | 0.14 | 1% | 144.3 | 56.8 / 56.8 | 1,181 | 13.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 7.3 / 1.4 / 28.9 | 16.9 / 17.0 / 27.6 | 7.1 / 0.5 / 25.2 | 1.0 | 59.4 / 44.8 / 143.4 | 2.3 / 1.7 / 5.1 | 93.0 / 72.6 / 212.8 |

### Session 5

Session: 18.24 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 376 | 3.05 | 85% | 8.1 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.52 | 15% | 21.8 | 19.5 / 20.1 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.3 | 4.1 / 4.3 / 4.7 | 0.6 / 0.5 / 0.6 | 1.0 | 20.4 / 19.8 / 22.6 | 0.4 / 0.4 / 0.5 | 26.6 / 26.3 / 28.9 |
| miss | 9 | 1.0 / 0.9 / 1.3 | 3.2 / 4.1 / 4.9 | 0.1 / 0.1 / 0.1 | 1.0 | 21.1 / 20.0 / 27.6 | 0.4 / 0.4 / 0.6 | 25.7 / 25.5 / 30.4 |

### Session 6

Session: 16.67 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 1.53 | 75% | 13.5 | 0.5 / 0.6 | 0 | 3.6 |
| prompt rows 1-256 | 14 | 0.33 | 16% | 23.5 | 23.3 / 27.6 | 1,819 | 2.5 |
| 257-896 | 4 | 0.19 | 9% | 46.8 | 27.9 / 28.0 | 1,398 | 1.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.4 / 1.7 / 2.3 | 16.0 / 19.5 / 20.7 | 5.1 / 1.0 / 17.5 | 1.0 | 36.4 / 44.3 / 44.3 | 0.6 / 0.7 / 0.7 | 59.5 / 67.7 / 68.1 |
| miss | 20 | 1.2 / 1.0 / 1.8 | 12.0 / 9.0 / 24.5 | 7.7 / 13.2 / 13.4 | 1.0 | 33.7 / 28.2 / 51.8 | 0.5 / 0.5 / 0.8 | 55.1 / 52.6 / 74.0 |

### Session 7

Session: 19.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 92 | 2.88 | 69% | 31.3 | 1.0 / 1.4 | 0 | 13.1 |
| prompt rows 1-256 | 11 | 0.34 | 8% | 30.9 | 24.1 / 27.4 | 1,969 | 13.1 |
| 257-896 | 14 | 0.68 | 16% | 48.4 | 25.8 / 29.4 | 5,727 | 13.3 |
| 897-2,048 | 2 | 0.28 | 7% | 138.3 | 65.6 / 65.6 | 3,057 | 5.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 4.2 / 1.9 / 11.6 | 13.2 / 13.3 / 19.8 | 17.2 / 0.6 / 34.5 | 1.0 | 79.5 / 62.7 / 152.9 | 3.8 / 0.9 / 1.9 | 117.9 / 95.1 / 185.1 |

### Session 8

Session: 21.87 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 89 | 4.01 | 55% | 45.1 | 1.4 / 1.8 | 0 | 44.4 |
| prompt rows 1-256 | 36 | 2.01 | 28% | 55.9 | 26.6 / 32.2 | 2,387 | 57.5 |
| 257-896 | 12 | 1.00 | 14% | 83.3 | 31.0 / 34.8 | 6,246 | 56.5 |
| 897-2,048 | 2 | 0.22 | 3% | 111.1 | 52.1 / 52.1 | 2,199 | 56.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 20.7 / 19.8 / 47.2 | 21.9 / 24.5 / 36.1 | 12.6 / 16.4 / 17.1 | 1.0 | 50.7 / 52.6 / 69.1 | 3.1 / 3.1 / 4.9 | 109.1 / 111.5 / 137.4 |
| miss | 52 | 2.3 / 1.9 / 4.1 | 38.3 / 31.4 / 67.6 | 18.8 / 0.5 / 53.5 | 1.0 | 93.1 / 85.7 / 112.8 | 3.0 / 2.2 / 5.0 | 155.5 / 154.4 / 199.7 |

### Session 9

Session: 22.40 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 900 | 7.20 | 93% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.56 | 7% | 23.2 | 19.5 / 20.3 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 1.7 / 0.8 / 4.3 | 0.1 / 0.1 / 0.1 | 1.0 | 20.0 / 19.8 / 20.6 | 0.4 / 0.4 / 0.5 | 23.1 / 22.0 / 25.9 |

### Session 10

Session: 19.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 228 | 3.92 | 81% | 17.2 | 0.8 / 1.1 | 0 | 14.2 |
| prompt rows 1-256 | 26 | 0.64 | 13% | 24.4 | 24.0 / 25.3 | 2,523 | 13.8 |
| 257-896 | 3 | 0.14 | 3% | 48.0 | 26.7 / 28.3 | 1,041 | 11.3 |
| 897-2,048 | 1 | 0.12 | 2% | 119.3 | 34.7 / 34.7 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.6 / 1.2 / 7.6 | 12.6 / 11.7 / 18.2 | 7.0 / 0.5 / 17.6 | 1.0 | 54.3 / 46.7 / 118.4 | 1.2 / 0.9 / 2.1 | 77.7 / 60.9 / 142.7 |

### Session 11

Session: 27.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1204 | 9.63 | 76% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.04 | 0% | 20.1 | 19.8 / 19.8 | 118 | 0.0 |
| 257-896 | 3 | 0.18 | 1% | 60.6 | 22.1 / 26.0 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.76 | 22% | 115.1 | 57.4 / 58.1 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 7.4 / 7.1 / 9.7 | 1.1 / 1.1 / 1.3 | 0.7 / 0.7 / 0.8 | 1.2 | 121.5 / 105.6 / 170.9 | 0.7 / 0.7 / 0.8 | 131.4 / 116.3 / 184.8 |
| miss | 6 | 7.8 / 8.1 / 9.7 | 1.0 / 1.0 / 1.1 | 0.2 / 0.2 / 0.2 | 1.2 | 116.3 / 120.0 / 141.6 | 0.7 / 0.7 / 0.7 | 126.0 / 127.6 / 151.3 |

### Session 12

Session: 24.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 239 | 3.19 | 32% | 13.4 | 0.6 / 0.9 | 0 | 14.2 |
| prompt rows 1-256 | 4 | 0.17 | 2% | 43.2 | 71.5 / 73.7 | 884 | 14.5 |
| 257-896 | 6 | 0.47 | 5% | 78.4 | 32.5 / 89.1 | 4,135 | 15.0 |
| 897-2,048 | 53 | 6.20 | 62% | 116.9 | 62.5 / 118.5 | 75,147 | 12.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 14.9 / 7.5 / 43.9 | 46.6 / 47.3 / 116.2 | 150.3 / 13.4 / 758.0 | 1.5 | 197.0 / 191.2 / 305.3 | 1.1 / 0.9 / 1.6 | 410.0 / 250.3 / 1159.5 |
| miss | 20 | 17.2 / 8.2 / 69.2 | 42.8 / 15.5 / 127.4 | 214.5 / 13.8 / 1247.0 | 1.6 | 226.9 / 247.7 / 362.5 | 1.1 / 1.0 / 1.6 | 502.4 / 279.9 / 1763.1 |

### Session 13

Session: 22.73 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 7.37 | 93% | 8.0 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.58 | 7% | 24.2 | 19.5 / 19.6 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.0 | 0.8 / 0.8 / 0.8 | 0.1 / 0.1 / 0.1 | 1.0 | 19.9 / 19.8 / 19.9 | 0.4 / 0.4 / 0.4 | 22.1 / 21.9 / 22.1 |

### Session 14

Session: 19.76 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 235 | 4.10 | 81% | 17.5 | 0.7 / 0.8 | 0 | 14.5 |
| prompt rows 1-256 | 34 | 0.86 | 17% | 25.3 | 23.9 / 25.7 | 3,614 | 13.7 |
| 897-2,048 | 1 | 0.13 | 2% | 125.3 | 55.5 / 55.5 | 1,055 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.0 / 1.2 / 9.7 | 13.0 / 11.8 / 19.2 | 7.6 / 0.6 / 17.7 | 1.0 | 55.9 / 47.9 / 124.3 | 1.2 / 1.0 / 2.0 | 80.7 / 66.2 / 146.3 |

### Session 15

Session: 15.46 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 47 | 0.62 | 73% | 13.3 | 0.7 / 0.8 | 0 | 3.3 |
| prompt rows 1-256 | 9 | 0.24 | 27% | 26.2 | 27.4 / 29.4 | 421 | 1.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 0.9 / 0.9 / 1.4 | 10.6 / 10.2 / 18.7 | 4.5 / 0.2 / 13.4 | 1.0 | 26.9 / 27.6 / 29.5 | 0.6 / 0.6 / 1.0 | 43.5 / 44.6 / 52.0 |

### Session 16

Session: 31.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1877 | 16.25 | 97% | 8.7 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 3% | 22.7 | 18.4 / 19.8 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.8 / 0.8 / 5.7 | 0.1 / 0.1 / 0.1 | 1.0 | 19.7 / 19.5 / 20.9 | 0.4 / 0.4 / 0.5 | 22.6 / 21.4 / 26.5 |

### Session 17

Session: 20.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 365 | 4.79 | 81% | 13.1 | 0.6 / 0.6 | 0 | 12.7 |
| prompt rows 1-256 | 39 | 1.04 | 18% | 26.7 | 26.0 / 27.9 | 1,131 | 14.2 |
| 257-896 | 1 | 0.05 | 1% | 52.6 | 29.4 / 29.4 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.1 / 0.7 / 7.2 | 11.4 / 10.0 / 19.1 | 8.4 / 13.0 / 14.4 | 1.0 | 32.0 / 26.5 / 51.7 | 1.0 / 0.9 / 1.9 | 54.9 / 52.3 / 72.5 |

### Session 18

Session: 18.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 382 | 3.36 | 86% | 8.8 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 14% | 22.5 | 19.2 / 19.8 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.0 / 1.0 / 1.2 | 4.5 / 5.1 / 5.3 | 0.5 / 0.6 / 0.6 | 1.0 | 20.6 / 20.3 / 23.1 | 0.4 / 0.4 / 0.4 | 27.1 / 27.4 / 30.1 |
| miss | 9 | 1.0 / 1.0 / 1.2 | 3.8 / 5.1 / 5.7 | 0.1 / 0.1 / 0.2 | 1.0 | 22.0 / 20.5 / 28.2 | 0.4 / 0.4 / 0.6 | 27.3 / 27.2 / 31.9 |

### Session 19

Session: 19.43 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 3.35 | 71% | 29.6 | 1.0 / 1.4 | 0 | 12.0 |
| prompt rows 1-256 | 11 | 0.31 | 7% | 28.2 | 23.9 / 25.8 | 1,753 | 13.2 |
| 257-896 | 17 | 0.91 | 19% | 53.5 | 28.0 / 35.1 | 7,466 | 13.4 |
| 897-2,048 | 1 | 0.14 | 3% | 144.9 | 65.2 / 65.2 | 1,534 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.6 / 1.7 / 10.7 | 20.1 / 21.9 / 24.7 | 20.5 / 0.8 / 35.0 | 1.0 | 72.1 / 63.2 / 143.7 | 1.1 / 0.9 / 1.9 | 117.4 / 110.8 / 171.9 |

### Session 20

Session: 15.71 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 47 | 0.62 | 70% | 13.3 | 0.6 / 0.7 | 0 | 3.2 |
| prompt rows 1-256 | 10 | 0.27 | 30% | 26.7 | 27.3 / 28.2 | 421 | 1.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 0.9 / 0.9 / 1.6 | 12.7 / 10.8 / 20.5 | 3.9 / 0.2 / 13.4 | 1.0 | 26.8 / 27.4 / 28.3 | 0.6 / 0.6 / 0.9 | 44.9 / 48.4 / 52.5 |

### Session 21

Session: 19.77 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 481 | 3.91 | 82% | 8.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 23 | 0.62 | 13% | 26.8 | 19.4 / 20.2 | 1,739 | 0.0 |
| 257-896 | 1 | 0.08 | 2% | 81.2 | 26.8 / 26.8 | 647 | 0.0 |
| 897-2,048 | 1 | 0.15 | 3% | 148.0 | 48.3 / 48.3 | 1,536 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 23 | 8.2 / 8.3 / 8.6 | 1.1 / 1.0 / 1.2 | 1.3 / 1.3 / 1.3 | 1.0 | 20.0 / 19.8 / 20.5 | 0.4 / 0.4 / 0.5 | 31.0 / 30.7 / 31.8 |
| miss | 1 | 8.3 / 8.3 / 8.3 | 1.1 / 1.1 / 1.1 | 0.3 / 0.3 / 0.3 | 2.0 | 229.2 / 229.2 / 229.2 | 0.9 / 0.9 / 0.9 | 239.7 / 239.7 / 239.7 |

### Session 22

Session: 19.12 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 117 | 2.10 | 63% | 18.0 | 0.8 / 1.0 | 0 | 12.5 |
| prompt rows 1-256 | 34 | 1.07 | 32% | 31.4 | 26.3 / 27.5 | 3,416 | 13.2 |
| 257-896 | 2 | 0.14 | 4% | 71.0 | 29.4 / 29.4 | 881 | 7.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 20.5 / 8.4 / 64.7 | 13.5 / 11.4 / 23.2 | 8.9 / 5.2 / 21.4 | 1.0 | 40.9 / 30.6 / 83.6 | 1.2 / 1.1 / 1.9 | 85.1 / 63.8 / 167.9 |

### Session 23

Session: 24.57 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 113 | 4.22 | 43% | 37.3 | 1.6 / 2.1 | 0 | 41.3 |
| prompt rows 1-256 | 55 | 3.41 | 35% | 62.1 | 29.3 / 30.4 | 7,006 | 59.4 |
| 257-896 | 25 | 1.94 | 20% | 77.8 | 32.0 / 33.9 | 9,429 | 48.2 |
| 897-2,048 | 1 | 0.16 | 2% | 162.6 | 55.9 / 55.9 | 1,492 | 34.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 63.8 / 15.5 / 253.7 | 31.6 / 30.3 / 56.5 | 18.9 / 5.9 / 63.8 | 1.0 | 77.5 / 66.5 / 137.6 | 3.8 / 3.4 / 5.1 | 195.7 / 137.9 / 529.6 |

### Session 24

Session: 28.58 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1318 | 10.79 | 81% | 8.2 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 12 | 0.45 | 3% | 37.3 | 19.1 / 20.2 | 386 | 0.0 |
| 257-896 | 5 | 0.46 | 3% | 92.9 | 25.4 / 25.7 | 3,814 | 0.0 |
| 897-2,048 | 13 | 1.63 | 12% | 125.6 | 49.1 / 58.7 | 18,094 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 12.3 / 12.3 / 13.0 | 1.1 / 1.1 / 1.2 | 1.3 / 1.3 / 1.7 | 1.0 | 41.9 / 20.3 / 91.3 | 0.5 / 0.5 / 0.8 | 57.3 / 35.7 / 106.8 |
| miss | 6 | 12.5 / 12.5 / 13.0 | 1.1 / 1.1 / 1.2 | 0.3 / 0.3 / 0.3 | 2.0 | 245.0 / 240.1 / 285.9 | 0.8 / 0.8 / 0.9 | 259.7 / 254.8 / 301.0 |

### Session 25

Session: 26.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 259 | 4.66 | 45% | 18.0 | 0.8 / 1.1 | 0 | 14.2 |
| prompt rows 1-256 | 25 | 0.75 | 7% | 29.8 | 27.3 / 28.1 | 1,149 | 14.4 |
| 257-896 | 5 | 0.47 | 5% | 93.0 | 31.2 / 33.6 | 3,671 | 14.4 |
| 897-2,048 | 36 | 4.46 | 43% | 123.9 | 98.3 / 120.5 | 53,132 | 8.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 14.3 / 12.2 / 22.7 | 15.8 / 14.8 / 24.2 | 14.7 / 17.7 / 22.8 | 1.0 | 59.2 / 28.0 / 169.3 | 1.3 / 1.1 / 2.2 | 105.4 / 77.7 / 212.2 |
| miss | 16 | 90.8 / 94.1 / 159.7 | 77.9 / 85.8 / 139.6 | 1530.1 / 1688.9 / 2980.1 | 2.9 | 437.0 / 437.6 / 616.9 | 1.0 / 1.0 / 1.1 | 2136.7 / 2168.9 / 3653.9 |

### Session 26

Session: 26.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 306 | 10.57 | 41% | 34.5 | 1.7 / 2.0 | 0 | 57.7 |
| prompt rows 1-256 | 99 | 5.43 | 21% | 54.9 | 29.3 / 30.2 | 5,626 | 61.0 |
| 257-896 | 1 | 0.11 | 0% | 113.3 | 33.8 / 33.8 | 516 | 62.0 |
| 897-2,048 | 76 | 9.94 | 38% | 130.8 | 63.8 / 119.7 | 114,586 | 20.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 92.8 / 20.0 / 450.1 | 28.4 / 21.9 / 50.9 | 1192.6 / 5.0 / 7995.9 | 1.1 | 76.6 / 52.6 / 143.1 | 3.4 / 3.0 / 4.8 | 1393.7 / 111.8 / 8780.1 |
| miss | 32 | 178.4 / 182.4 / 311.9 | 69.1 / 75.1 / 120.1 | 3568.0 / 3631.7 / 6590.8 | 3.0 | 417.1 / 394.0 / 487.6 | 1.2 / 1.2 / 1.7 | 4233.9 / 4344.1 / 7447.1 |

## nano's step trace: nano_q6sp (27 sessions, one per workload)

### Session 0

Session: 15.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 124 | 0.73 | 81% | 5.9 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.17 | 19% | 21.5 | 22.0 / 22.7 | 421 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.5 / 0.7 / 14.5 | 13.8 / 14.4 / 22.6 | 0.1 / 0.1 / 0.1 | 1.0 | 27.9 / 23.0 / 41.8 | 0.5 / 0.4 / 0.6 | 45.7 / 40.7 / 62.5 |

### Session 1

Session: 45.11 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 5449 | 29.77 | 98% | 5.5 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.51 | 2% | 21.0 | 17.4 / 17.6 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.2 / 0.8 / 2.8 | 0.1 / 0.1 / 0.1 | 1.0 | 18.1 / 18.0 / 18.2 | 0.3 / 0.3 / 0.3 | 20.3 / 19.9 / 21.7 |

### Session 2

Session: 23.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1451 | 8.64 | 99% | 6.0 | 0.4 / 0.4 | 0 | 3.6 |
| prompt rows 1-256 | 18 | 0.09 | 1% | 5.2 | 21.5 / 23.3 | 571 | 2.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 1.0 / 0.6 / 1.8 | 6.5 / 3.1 / 17.8 | 0.1 / 0.1 / 0.1 | 1.0 | 24.3 / 22.9 / 24.4 | 0.4 / 0.3 / 0.6 | 32.2 / 28.1 / 44.5 |

### Session 3

Session: 21.60 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 919 | 6.71 | 98% | 7.3 | 0.5 / 0.5 | 0 | 13.5 |
| prompt rows 1-256 | 32 | 0.12 | 2% | 3.8 | 22.2 / 22.8 | 1,126 | 13.4 |
| 257-896 | 1 | 0.02 | 0% | 24.9 | 23.3 / 23.3 | 334 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.2 / 0.6 / 7.2 | 8.1 / 7.0 / 16.0 | 0.2 / 0.2 / 0.4 | 1.0 | 31.3 / 24.2 / 48.3 | 1.0 / 0.8 / 1.7 | 42.8 / 41.7 / 67.3 |

### Session 4

Session: 28.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 920 | 12.27 | 89% | 13.3 | 0.7 / 0.7 | 0 | 51.5 |
| prompt rows 1-256 | 110 | 1.24 | 9% | 11.3 | 22.6 / 24.6 | 3,232 | 60.3 |
| 257-896 | 6 | 0.26 | 2% | 43.4 | 27.2 / 38.6 | 2,645 | 31.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 256 | 9.2 / 2.4 / 33.0 | 15.6 / 11.7 / 33.6 | 0.4 / 0.3 / 0.6 | 1.0 | 60.2 / 51.8 / 134.4 | 1.9 / 1.6 / 3.5 | 87.2 / 68.8 / 209.3 |

### Session 5

Session: 36.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 3965 | 21.69 | 98% | 5.5 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.51 | 2% | 21.2 | 18.6 / 19.2 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.2 | 2.2 / 2.4 / 2.5 | 0.5 / 0.5 / 0.6 | 1.0 | 19.8 / 19.3 / 22.4 | 0.3 / 0.3 / 0.4 | 24.0 / 23.4 / 26.7 |
| miss | 9 | 1.1 / 1.0 / 1.3 | 1.9 / 2.2 / 2.5 | 0.1 / 0.1 / 0.1 | 1.0 | 20.6 / 19.2 / 29.1 | 0.3 / 0.3 / 0.4 | 23.9 / 22.9 / 31.8 |

### Session 6

Session: 22.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1177 | 7.14 | 98% | 6.1 | 0.4 / 0.4 | 0 | 3.5 |
| prompt rows 1-256 | 18 | 0.10 | 1% | 5.6 | 22.8 / 23.3 | 2,295 | 2.8 |
| 257-896 | 3 | 0.05 | 1% | 16.1 | 23.2 / 25.7 | 922 | 2.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 4 | 1.3 / 1.7 / 1.8 | 10.8 / 18.5 / 19.5 | 0.7 / 0.9 / 0.9 | 1.0 | 32.4 / 41.3 / 41.3 | 0.4 / 0.4 / 0.5 | 45.7 / 62.9 / 63.7 |
| miss | 20 | 1.2 / 1.1 / 1.7 | 3.9 / 2.3 / 17.6 | 0.1 / 0.1 / 0.1 | 1.0 | 30.2 / 27.0 / 43.5 | 0.4 / 0.4 / 0.6 | 35.8 / 30.8 / 50.8 |

### Session 7

Session: 22.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 892 | 6.82 | 90% | 7.6 | 0.5 / 0.7 | 0 | 14.0 |
| prompt rows 1-256 | 38 | 0.38 | 5% | 10.1 | 22.8 / 23.8 | 5,777 | 14.4 |
| 257-896 | 10 | 0.27 | 4% | 26.8 | 23.1 / 24.8 | 3,441 | 14.3 |
| 897-2,048 | 1 | 0.10 | 1% | 95.5 | 49.9 / 49.9 | 1,535 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.2 / 1.3 / 11.2 | 8.4 / 3.3 / 20.2 | 1.8 / 0.1 / 0.5 | 1.0 | 62.6 / 41.6 / 145.6 | 0.9 / 0.6 / 2.1 | 76.8 / 49.6 / 176.3 |

### Session 8

Session: 24.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 602 | 7.97 | 82% | 13.2 | 0.7 / 1.1 | 0 | 47.4 |
| prompt rows 1-256 | 76 | 1.22 | 13% | 16.1 | 21.9 / 24.1 | 5,873 | 59.9 |
| 257-896 | 9 | 0.36 | 4% | 39.5 | 25.1 / 70.1 | 3,480 | 54.8 |
| 897-2,048 | 1 | 0.12 | 1% | 119.7 | 54.5 / 54.5 | 1,479 | 57.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 112 | 59.4 / 48.1 / 152.1 | 17.2 / 16.3 / 32.1 | 8.0 / 10.4 / 16.9 | 1.0 | 43.4 / 51.4 / 53.9 | 2.9 / 1.6 / 3.4 | 130.9 / 144.1 / 238.2 |
| miss | 52 | 3.3 / 1.3 / 13.3 | 12.8 / 8.2 / 23.6 | 0.4 / 0.3 / 0.4 | 1.0 | 70.2 / 49.9 / 174.6 | 1.4 / 1.3 / 1.9 | 88.0 / 65.0 / 214.2 |

### Session 9

Session: 46.72 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 5724 | 31.32 | 98% | 5.5 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.54 | 2% | 22.4 | 18.8 / 19.9 | 1,717 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 1.3 / 0.8 / 2.5 | 0.1 / 0.1 / 0.1 | 1.0 | 19.6 / 19.3 / 20.7 | 0.3 / 0.3 / 0.4 | 22.3 / 21.9 / 23.3 |

### Session 10

Session: 22.54 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1005 | 7.40 | 95% | 7.4 | 0.5 / 0.6 | 0 | 15.0 |
| prompt rows 1-256 | 23 | 0.16 | 2% | 6.8 | 23.2 / 25.0 | 1,712 | 13.2 |
| 257-896 | 3 | 0.12 | 2% | 39.3 | 25.9 / 26.3 | 1,852 | 7.3 |
| 897-2,048 | 1 | 0.09 | 1% | 88.9 | 28.3 / 28.3 | 981 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.3 / 3.1 / 7.7 | 10.0 / 10.4 / 19.4 | 0.2 / 0.2 / 0.4 | 1.0 | 65.8 / 64.2 / 117.3 | 1.1 / 1.1 / 1.8 | 80.6 / 82.5 / 137.5 |

### Session 11

Session: 34.26 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2986 | 16.40 | 85% | 5.5 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 2 | 0.02 | 0% | 11.5 | 18.0 / 18.0 | 118 | 0.0 |
| 257-896 | 3 | 0.17 | 1% | 56.6 | 21.9 / 22.5 | 1,612 | 0.0 |
| 897-2,048 | 24 | 2.72 | 14% | 113.3 | 53.9 / 57.7 | 31,284 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 6.6 / 6.4 / 8.6 | 0.9 / 0.9 / 1.0 | 0.6 / 0.5 / 0.7 | 1.2 | 117.6 / 103.3 / 162.3 | 0.6 / 0.6 / 0.6 | 126.4 / 111.6 / 173.0 |
| miss | 6 | 6.2 / 6.0 / 7.3 | 0.9 / 0.9 / 1.0 | 0.1 / 0.1 / 0.1 | 1.2 | 112.2 / 117.5 / 129.3 | 0.6 / 0.6 / 0.9 | 120.0 / 124.9 / 138.2 |

### Session 12

Session: 24.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 479 | 4.92 | 48% | 10.3 | 0.5 / 0.7 | 0 | 14.5 |
| prompt rows 1-256 | 4 | 0.16 | 2% | 40.4 | 52.7 / 64.1 | 679 | 14.2 |
| 257-896 | 1 | 0.08 | 1% | 75.3 | 46.9 / 46.9 | 739 | 15.0 |
| 897-2,048 | 60 | 5.07 | 50% | 84.5 | 60.0 / 112.8 | 78,748 | 12.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 44 | 13.3 / 6.5 / 41.5 | 36.2 / 48.6 / 68.9 | 117.5 / 0.6 / 663.4 | 1.3 | 186.4 / 144.9 / 352.1 | 0.8 / 0.8 / 1.2 | 354.2 / 217.2 / 1086.6 |
| miss | 20 | 18.9 / 9.1 / 68.9 | 34.5 / 41.8 / 75.7 | 222.4 / 0.2 / 1178.7 | 1.4 | 204.4 / 183.9 / 355.1 | 0.9 / 0.8 / 1.4 | 481.2 / 218.5 / 1679.2 |

### Session 13

Session: 48.84 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 6120 | 33.48 | 98% | 5.5 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.57 | 2% | 23.8 | 18.7 / 19.6 | 1,778 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.9 / 0.9 / 1.1 | 0.9 / 0.8 / 0.9 | 0.1 / 0.1 / 0.1 | 1.0 | 19.7 / 19.2 / 20.4 | 0.3 / 0.3 / 0.4 | 21.9 / 21.5 / 22.6 |

### Session 14

Session: 22.36 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 7.22 | 94% | 7.1 | 0.5 / 0.5 | 0 | 16.0 |
| prompt rows 1-256 | 6 | 0.25 | 3% | 41.2 | 22.3 / 23.0 | 790 | 4.3 |
| 257-896 | 3 | 0.13 | 2% | 44.9 | 26.1 / 27.0 | 1,795 | 5.0 |
| 897-2,048 | 2 | 0.12 | 2% | 58.9 | 50.3 / 50.3 | 2,084 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 4.0 / 4.1 / 7.3 | 11.8 / 9.7 / 24.0 | 0.3 / 0.3 / 0.4 | 1.0 | 90.3 / 84.2 / 119.1 | 1.2 / 1.2 / 1.8 | 107.6 / 109.6 / 138.9 |

### Session 15

Session: 15.62 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 124 | 0.73 | 80% | 5.9 | 0.5 / 0.6 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.18 | 20% | 22.1 | 22.2 / 23.0 | 421 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 1.1 / 1.1 / 1.6 | 12.9 / 15.2 / 19.3 | 0.1 / 0.1 / 0.2 | 1.0 | 28.3 / 23.1 / 43.2 | 0.5 / 0.4 / 0.6 | 42.9 / 40.9 / 47.0 |

### Session 16

Session: 48.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 5466 | 33.51 | 98% | 6.1 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 2% | 21.9 | 17.8 / 18.6 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.6 / 0.6 / 0.7 | 1.4 / 0.8 / 3.3 | 0.1 / 0.1 / 0.1 | 1.0 | 19.1 / 19.0 / 19.7 | 0.4 / 0.4 / 0.4 | 21.6 / 20.9 / 23.4 |

### Session 17

Session: 22.26 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 919 | 7.31 | 98% | 8.0 | 0.5 / 0.5 | 0 | 13.2 |
| prompt rows 1-256 | 33 | 0.14 | 2% | 4.2 | 22.5 / 23.4 | 1,131 | 13.5 |
| 257-896 | 1 | 0.03 | 0% | 25.4 | 23.6 / 23.6 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.3 / 1.0 / 7.0 | 9.4 / 11.3 / 17.6 | 0.3 / 0.3 / 0.4 | 1.0 | 31.9 / 24.8 / 49.1 | 0.9 / 0.7 / 1.6 | 44.6 / 42.7 / 71.8 |

### Session 18

Session: 39.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 3994 | 24.53 | 98% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.53 | 2% | 22.1 | 18.9 / 19.2 | 3,012 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 1.1 / 1.1 / 1.4 | 2.4 / 2.8 / 3.1 | 0.1 / 0.1 / 0.1 | 1.0 | 21.1 / 20.2 / 23.4 | 0.4 / 0.4 / 0.4 | 25.1 / 24.5 / 27.8 |

### Session 19

Session: 23.20 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 919 | 7.64 | 91% | 8.3 | 0.5 / 0.6 | 0 | 13.9 |
| prompt rows 1-256 | 39 | 0.42 | 5% | 10.8 | 22.5 / 23.0 | 6,031 | 14.5 |
| 257-896 | 10 | 0.24 | 3% | 24.1 | 22.7 / 23.2 | 3,187 | 14.5 |
| 897-2,048 | 1 | 0.10 | 1% | 97.4 | 48.7 / 48.7 | 1,535 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 2.8 / 1.3 / 8.2 | 7.0 / 4.2 / 16.8 | 1.8 / 0.2 / 0.7 | 1.0 | 62.0 / 40.2 / 146.2 | 0.7 / 0.5 / 1.4 | 74.2 / 46.2 / 169.4 |

### Session 20

Session: 15.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 124 | 0.73 | 82% | 5.9 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.16 | 18% | 20.3 | 20.0 / 20.9 | 133 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 1.1 / 1.1 / 1.7 | 11.6 / 13.4 / 17.5 | 1.0 / 1.1 / 1.2 | 1.0 | 25.7 / 21.1 / 39.4 | 0.4 / 0.4 / 0.6 | 39.8 / 38.1 / 43.7 |

### Session 21

Session: 33.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 3150 | 17.33 | 95% | 5.5 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 23 | 0.66 | 4% | 28.7 | 18.7 / 19.8 | 1,739 | 0.0 |
| 257-896 | 1 | 0.08 | 0% | 77.6 | 32.1 / 32.1 | 647 | 0.0 |
| 897-2,048 | 1 | 0.14 | 1% | 144.2 | 47.5 / 47.5 | 1,536 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 23 | 8.7 / 8.3 / 9.5 | 1.1 / 1.1 / 1.2 | 1.2 / 1.2 / 1.2 | 1.0 | 19.8 / 19.4 / 20.4 | 0.4 / 0.4 / 0.5 | 31.1 / 30.4 / 33.7 |
| miss | 1 | 8.2 / 8.2 / 8.2 | 1.1 / 1.1 / 1.1 | 0.1 / 0.1 / 0.1 | 2.0 | 221.7 / 221.7 / 221.7 | 0.7 / 0.7 / 0.7 | 231.9 / 231.9 / 231.9 |

### Session 22

Session: 21.05 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 569 | 4.62 | 89% | 8.1 | 0.6 / 0.6 | 0 | 13.1 |
| prompt rows 1-256 | 49 | 0.45 | 9% | 9.1 | 22.9 / 23.9 | 3,416 | 14.1 |
| 257-896 | 3 | 0.12 | 2% | 39.6 | 23.4 / 23.5 | 881 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 64 | 20.0 / 8.8 / 64.3 | 9.0 / 4.5 / 19.2 | 1.9 / 1.2 / 4.2 | 1.0 | 40.0 / 26.2 / 73.9 | 0.9 / 0.7 / 1.6 | 71.9 / 53.0 / 162.7 |

### Session 23

Session: 26.38 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 549 | 7.79 | 68% | 14.2 | 1.1 / 1.4 | 0 | 43.0 |
| prompt rows 1-256 | 153 | 3.09 | 27% | 20.2 | 23.7 / 24.9 | 13,045 | 60.9 |
| 257-896 | 11 | 0.59 | 5% | 54.0 | 27.3 / 43.8 | 4,882 | 36.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 256 | 60.3 / 8.3 / 255.6 | 16.8 / 15.0 / 33.6 | 3.7 / 2.3 / 8.5 | 1.0 | 62.4 / 50.9 / 115.8 | 2.2 / 2.1 / 3.8 | 145.5 / 77.7 / 398.7 |

### Session 24

Session: 43.70 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 4708 | 25.95 | 91% | 5.5 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 12 | 0.43 | 2% | 36.2 | 18.5 / 18.7 | 386 | 0.0 |
| 257-896 | 5 | 0.47 | 2% | 93.2 | 23.0 / 23.8 | 3,814 | 0.0 |
| 897-2,048 | 13 | 1.58 | 6% | 121.3 | 46.9 / 63.0 | 18,094 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 18 | 12.1 / 12.2 / 12.6 | 1.1 / 1.1 / 1.2 | 1.3 / 1.3 / 1.4 | 1.0 | 41.0 / 19.3 / 89.4 | 0.5 / 0.4 / 0.7 | 55.9 / 34.2 / 105.0 |
| miss | 6 | 12.3 / 12.4 / 12.9 | 1.1 / 1.1 / 1.3 | 0.3 / 0.3 / 0.3 | 2.0 | 234.0 / 230.8 / 268.5 | 0.7 / 0.7 / 0.7 | 248.4 / 245.3 / 283.6 |

### Session 25

Session: 28.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 802 | 6.91 | 59% | 8.6 | 0.7 / 1.0 | 0 | 14.8 |
| prompt rows 1-256 | 29 | 0.32 | 3% | 11.1 | 23.7 / 25.1 | 1,307 | 14.1 |
| 257-896 | 11 | 0.61 | 5% | 55.7 | 27.6 / 28.3 | 7,207 | 14.5 |
| 897-2,048 | 33 | 3.96 | 34% | 120.0 | 98.6 / 113.9 | 49,438 | 7.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 48 | 16.8 / 14.2 / 30.0 | 17.6 / 11.3 / 41.2 | 1.7 / 1.4 / 2.6 | 1.0 | 60.3 / 50.8 / 134.5 | 1.3 / 0.9 / 2.6 | 97.7 / 81.1 / 177.8 |
| miss | 16 | 89.6 / 93.8 / 155.4 | 47.9 / 41.2 / 105.2 | 1437.6 / 1553.1 / 2759.4 | 2.9 | 457.9 / 477.2 / 483.2 | 0.8 / 0.8 / 0.9 | 2033.8 / 2187.2 / 3516.8 |

### Session 26

Session: 26.01 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 801 | 13.75 | 53% | 17.2 | 1.3 / 1.4 | 0 | 57.2 |
| prompt rows 1-256 | 154 | 2.84 | 11% | 18.4 | 24.8 / 25.8 | 5,626 | 61.8 |
| 897-2,048 | 76 | 9.42 | 36% | 124.0 | 112.1 / 125.1 | 115,102 | 21.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 224 | 89.0 / 14.5 / 448.5 | 21.5 / 15.9 / 39.4 | 1076.5 / 1.8 / 7219.8 | 1.1 | 80.4 / 51.3 / 254.6 | 2.2 / 1.8 / 3.7 | 1269.6 / 82.8 / 7977.0 |
| miss | 32 | 189.3 / 186.1 / 315.4 | 62.1 / 64.0 / 112.9 | 3337.9 / 3371.4 / 6207.9 | 3.0 | 482.2 / 489.6 / 495.4 | 1.0 / 1.0 / 1.2 | 4072.6 / 4134.2 / 7086.8 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q6s | 351.3 | 1.95x | 0.07 | 2.74 | 22.6 | 2.90 | 1892 | Q16:1127 Q10:771 |
| alpaca_c1 | nano_q6sp | 180.6 | - | 5.46 | 5.46 | 21.5 | - | - | - |
| alpaca_c1 | sglang_q6s | 156.2 | - | 6.21 | 6.20 | 49.9 | - | - | - |
| alpaca_c1 | sglang_q6s_nextn | 184.4 | 1.18x | 13.74 | 5.13 | 59.9 | 2.67 | log, 51 lines | - |
| alpaca_c1 | vllm_q6s | 151.6 | - | 6.42 | 6.42 | 45.9 | - | - | - |
| alpaca_c1 | vllm_q6s_df15 | 221.2 | 1.46x | 12.88 | 4.01 | 68.7 | 3.05 | 1802 | 0.74 0.48 0.30 0.19 0.11 0.08 0.05 0.03 |
| alpaca_c1 | vllm_q6s_df7 | 243.8 | 1.61x | 11.33 | 3.73 | 66.1 | 2.97 | 1834 | 0.74 0.47 0.30 0.19 0.12 0.08 0.06 |
| alpaca_c1 | vllm_q6s_mtp1 | 206.7 | 1.36x | 8.26 | 4.54 | 56.3 | 1.79 | 2994 | 0.79 |
| alpaca_c1 | vllm_q6s_mtp2 | 220.6 | 1.46x | 10.03 | 4.27 | 60.1 | 2.34 | 2302 | 0.79 0.55 |
| alpaca_c1 | vllm_q6s_mtp3 | 214.0 | 1.41x | 11.81 | 4.38 | 60.3 | 2.67 | 2020 | 0.77 0.54 0.36 |
| alpaca_c16 | nano_q6s | 2306.8 | 1.23x | 0.06 | 6.14 | 53.8 | 2.56 | 4891 | Q6:42 Q4:3285 Q3:1592 Q2:14 Q1:197 |
| alpaca_c16 | nano_q6sp | 1881.1 | - | 7.01 | 7.36 | 46.6 | - | - | - |
| alpaca_c16 | sglang_q6s | 1401.4 | - | 7.95 | 9.44 | 100.7 | - | - | - |
| alpaca_c16 | sglang_q6s_nextn | 1186.7 | 0.85x | 22.52 | 10.61 | 92.5 | 2.72 | log, 9 lines | - |
| alpaca_c16 | vllm_q6s | 1474.9 | - | 8.09 | 9.28 | 99.9 | - | - | - |
| alpaca_c16 | vllm_q6s_df15 | 1079.6 | 0.73x | 41.52 | 13.12 | 139.0 | 3.35 | 3823 | 0.74 0.48 0.31 0.20 0.14 0.11 0.08 0.06 |
| alpaca_c16 | vllm_q6s_df7 | 1459.8 | 0.99x | 24.93 | 9.55 | 109.8 | 3.17 | 4048 | 0.75 0.50 0.32 0.22 0.16 0.12 0.09 |
| alpaca_c16 | vllm_q6s_mtp1 | 1594.5 | 1.08x | 11.32 | 8.33 | 83.5 | 1.81 | 7023 | 0.81 |
| alpaca_c16 | vllm_q6s_mtp2 | 1760.7 | 1.19x | 14.68 | 7.80 | 82.4 | 2.39 | 5385 | 0.80 0.59 |
| alpaca_c16 | vllm_q6s_mtp3 | 1673.4 | 1.13x | 18.59 | 8.15 | 91.9 | 2.73 | 4683 | 0.79 0.56 0.38 |
| alpaca_c16s | nano_q6s | 2169.6 | 1.29x | 0.06 | 6.39 | 54.6 | 2.53 | 4985 | Q6:146 Q4:3631 Q3:1246 Q2:1 Q1:171 |
| alpaca_c16s | nano_q6sp | 1685.3 | - | 7.69 | 8.03 | 47.4 | - | - | - |
| alpaca_c16s | vllm_q6s | 1406.3 | - | 8.36 | 9.68 | 100.8 | - | - | - |
| alpaca_c16s | vllm_q6s_df15 | 995.5 | 0.71x | 43.56 | 14.39 | 160.0 | 3.19 | 3891 | 0.73 0.47 0.30 0.19 0.14 0.10 0.07 0.05 |
| alpaca_c16s | vllm_q6s_df7 | 1376.7 | 0.98x | 26.18 | 9.73 | 111.7 | 3.15 | 3961 | 0.74 0.49 0.31 0.22 0.16 0.13 0.10 |
| alpaca_c16s | vllm_q6s_mtp3 | 1604.7 | 1.14x | 19.47 | 8.50 | 92.2 | 2.67 | 4770 | 0.77 0.54 0.36 |
| alpaca_c1s | nano_q6s | 327.8 | 2.03x | 0.06 | 2.87 | 22.9 | 2.95 | 1872 | Q16:1877 |
| alpaca_c1s | nano_q6sp | 161.1 | - | 6.13 | 6.13 | 22.6 | - | - | - |
| alpaca_c1s | vllm_q6s | 139.9 | - | 6.51 | 6.51 | 47.7 | - | - | - |
| alpaca_c1s | vllm_q6s_df15 | 220.1 | 1.57x | 13.16 | 4.08 | 70.4 | 3.09 | 1795 | 0.74 0.47 0.30 0.19 0.13 0.09 0.06 0.04 |
| alpaca_c1s | vllm_q6s_df7 | 242.4 | 1.73x | 11.51 | 3.60 | 67.5 | 2.99 | 1880 | 0.73 0.48 0.31 0.19 0.13 0.09 0.07 |
| alpaca_c1s | vllm_q6s_mtp3 | 206.6 | 1.48x | 11.94 | 4.55 | 63.7 | 2.61 | 2066 | 0.75 0.52 0.34 |
| alpaca_c4 | nano_q6s | 1058.6 | 1.77x | 0.06 | 3.44 | 40.1 | 2.59 | 1990 | Q10:31 Q6:66 Q4:1909 Q2:1 Q1:47 |
| alpaca_c4 | nano_q6sp | 596.5 | - | 5.83 | 5.90 | 29.3 | - | - | - |
| alpaca_c4 | sglang_q6s | 495.8 | - | 6.64 | 6.96 | 56.7 | - | - | - |
| alpaca_c4 | sglang_q6s_nextn | 577.5 | 1.16x | 15.20 | 6.26 | 73.0 | 2.70 | log, 14 lines | - |
| alpaca_c4 | vllm_q6s | 494.0 | - | 6.80 | 6.94 | 59.8 | - | - | - |
| alpaca_c4 | vllm_q6s_df15 | 609.9 | 1.23x | 17.61 | 6.26 | 94.0 | 3.16 | 1659 | 0.73 0.47 0.29 0.19 0.13 0.09 0.06 0.05 |
| alpaca_c4 | vllm_q6s_df7 | 748.3 | 1.51x | 13.27 | 4.88 | 88.0 | 3.07 | 1699 | 0.75 0.49 0.31 0.21 0.14 0.10 0.07 |
| alpaca_c4 | vllm_q6s_mtp1 | 645.3 | 1.31x | 8.86 | 5.38 | 74.3 | 1.81 | 2863 | 0.81 |
| alpaca_c4 | vllm_q6s_mtp2 | 682.2 | 1.38x | 10.96 | 5.18 | 75.8 | 2.36 | 2195 | 0.79 0.57 |
| alpaca_c4 | vllm_q6s_mtp3 | 682.1 | 1.38x | 12.83 | 5.30 | 77.9 | 2.69 | 1922 | 0.78 0.54 0.37 |
| alpaca_c64 | nano_q6s | 3909.2 | 0.99x | 14.10 | 15.13 | 78.7 | 1.97 | 11412 | Q10:4 Q6:1 Q4:537 Q3:3671 Q2:7253 Q1:31438 |
| alpaca_c64 | nano_q6sp | 3937.6 | - | 13.99 | 14.71 | 77.3 | - | - | - |
| alpaca_c64 | sglang_q6s | 724.6 | - | 52.32 | 57.31 | 5955.1 | - | - | - |
| alpaca_c64 | sglang_q6s_nextn | 1310.8 | 1.81x | 27.45 | 13.35 | 7347.1 | 2.68 | log, 29 lines | - |
| alpaca_c64 | vllm_q6s | 3145.8 | - | 14.76 | 19.00 | 165.0 | - | - | - |
| alpaca_c64 | vllm_q6s_df15 | 1102.9 | 0.35x | 67.62 | 22.13 | 7159.7 | 3.14 | 17283 | 0.74 0.48 0.30 0.19 0.13 0.09 0.06 0.04 |
| alpaca_c64 | vllm_q6s_df7 | 2093.6 | 0.67x | 72.83 | 24.66 | 913.1 | 3.04 | 17857 | 0.75 0.48 0.31 0.20 0.14 0.10 0.07 |
| alpaca_c64 | vllm_q6s_mtp1 | 3333.8 | 1.06x | 24.95 | 17.75 | 158.5 | 1.80 | 30032 | 0.80 |
| alpaca_c64 | vllm_q6s_mtp2 | 3410.8 | 1.08x | 34.89 | 16.99 | 167.7 | 2.34 | 23063 | 0.79 0.55 |
| alpaca_c64 | vllm_q6s_mtp3 | 3241.4 | 1.03x | 44.21 | 17.70 | 179.4 | 2.69 | 20142 | 0.78 0.55 0.36 |
| docqa_c1 | nano_q6s | 354.6 | 2.14x | 0.06 | 2.15 | 63.1 | 3.67 | 1306 | Q16:1318 |
| docqa_c1 | nano_q6sp | 165.9 | - | 5.51 | 5.52 | 60.0 | - | - | - |
| docqa_c1 | vllm_q6s | 139.9 | - | 6.47 | 6.46 | 96.9 | - | - | - |
| docqa_c1 | vllm_q6s_df15 | 227.4 | 1.63x | 14.34 | 3.57 | 75.4 | 3.83 | 1247 | 0.78 0.55 0.39 0.28 0.21 0.15 0.11 0.10 |
| docqa_c1 | vllm_q6s_df7 | 231.7 | 1.66x | 12.78 | 3.40 | 112.6 | 3.61 | 1311 | 0.80 0.56 0.41 0.31 0.23 0.17 0.13 |
| docqa_c1 | vllm_q6s_mtp3 | 189.7 | 1.36x | 12.97 | 4.45 | 105.0 | 2.87 | 1644 | 0.81 0.61 0.45 |
| docqa_c16 | nano_q6s | 1218.7 | 1.14x | 0.05 | 7.47 | 93.2 | 3.08 | 4004 | Q16:6 Q10:29 Q6:2046 Q4:1813 Q3:122 Q2:22 Q1:354 |
| docqa_c16 | nano_q6sp | 1072.7 | - | 8.16 | 8.84 | 113.8 | - | - | - |
| docqa_c16 | vllm_q6s | 913.9 | - | 9.17 | 11.73 | 164.2 | - | - | - |
| docqa_c16 | vllm_q6s_df15 | 769.2 | 0.84x | 47.07 | 13.60 | 213.8 | 3.77 | 3388 | 0.77 0.54 0.38 0.28 0.21 0.16 0.12 0.09 |
| docqa_c16 | vllm_q6s_df7 | 912.0 | 1.00x | 30.27 | 11.18 | 230.1 | 3.58 | 3575 | 0.78 0.57 0.40 0.30 0.23 0.18 0.13 |
| docqa_c16 | vllm_q6s_mtp3 | 961.0 | 1.05x | 22.59 | 10.43 | 193.3 | 2.85 | 4454 | 0.80 0.60 0.44 |
| docqa_c64 | nano_q6s | 2186.7 | 1.00x | 0.06 | 17.98 | 130.7 | 2.63 | 19529 | Q6:102 Q4:11630 Q3:7060 Q2:815 Q1:5696 |
| docqa_c64 | nano_q6sp | 2192.6 | - | 17.04 | 18.42 | 88.4 | - | - | - |
| docqa_c64 | vllm_q6s | 1703.1 | - | 18.42 | 27.31 | 209.4 | - | - | - |
| docqa_c64 | vllm_q6s_df15 | 474.4 | 0.28x | 161.10 | 39.53 | 20602.8 | 3.55 | 16201 | 0.76 0.52 0.35 0.25 0.18 0.14 0.10 0.07 |
| docqa_c64 | vllm_q6s_df7 | 611.3 | 0.36x | 198.88 | 54.98 | 11169.2 | 3.39 | 16945 | 0.77 0.53 0.37 0.27 0.20 0.15 0.11 |
| docqa_c64 | vllm_q6s_mtp3 | 1605.8 | 0.94x | 66.14 | 27.92 | 321.9 | 2.82 | 20366 | 0.80 0.60 0.42 |
| fewshot_c1 | nano_q6s | 657.7 | 3.80x | 0.05 | 1.14 | 32.5 | 6.89 | 459 | Q16:481 |
| fewshot_c1 | nano_q6sp | 173.0 | - | 5.50 | 5.50 | 32.0 | - | - | - |
| fewshot_c1 | vllm_q6s | 142.9 | - | 6.49 | 6.48 | 63.2 | - | - | - |
| fewshot_c1 | vllm_q6s_df15 | 408.6 | 2.86x | 13.99 | 1.81 | 72.7 | 7.43 | 428 | 0.92 0.82 0.71 0.64 0.55 0.49 0.43 0.38 |
| fewshot_c1 | vllm_q6s_df7 | 355.7 | 2.49x | 12.44 | 2.15 | 70.7 | 5.61 | 594 | 0.93 0.83 0.74 0.64 0.57 0.49 0.41 |
| fewshot_c1 | vllm_q6s_mtp3 | 236.4 | 1.65x | 12.70 | 3.61 | 66.0 | 3.50 | 906 | 0.95 0.83 0.72 |
| fewshot_c16 | nano_q6s | 2449.2 | 1.56x | 0.05 | 5.34 | 66.3 | 4.73 | 1700 | Q16:38 Q10:16 Q6:1685 Q2:1 Q1:189 |
| fewshot_c16 | nano_q6sp | 1573.1 | - | 7.37 | 8.70 | 54.6 | - | - | - |
| fewshot_c16 | vllm_q6s | 1045.2 | - | 8.60 | 13.00 | 117.9 | - | - | - |
| fewshot_c16 | vllm_q6s_df15 | 1364.9 | 1.31x | 44.94 | 8.20 | 231.6 | 6.83 | 1208 | 0.90 0.78 0.68 0.59 0.50 0.44 0.38 0.34 |
| fewshot_c16 | vllm_q6s_df7 | 1232.8 | 1.18x | 28.99 | 9.71 | 248.6 | 5.51 | 1492 | 0.92 0.81 0.72 0.63 0.55 0.48 0.40 |
| fewshot_c16 | vllm_q6s_mtp3 | 1152.8 | 1.10x | 21.33 | 11.41 | 188.5 | 3.47 | 2347 | 0.94 0.83 0.71 |
| fewshot_c64 | nano_q6s | 3418.6 | 1.18x | 0.05 | 16.31 | 148.2 | 4.06 | 8019 | Q16:18 Q6:3728 Q4:4389 Q2:1 Q1:1036 |
| fewshot_c64 | nano_q6sp | 2897.8 | - | 15.65 | 19.45 | 80.9 | - | - | - |
| fewshot_c64 | vllm_q6s | 1477.6 | - | 17.33 | 39.71 | 226.8 | - | - | - |
| fewshot_c64 | vllm_q6s_df15 | 1487.1 | 1.01x | 112.94 | 14.46 | 3551.4 | 6.75 | 4961 | 0.91 0.78 0.67 0.57 0.50 0.43 0.37 0.32 |
| fewshot_c64 | vllm_q6s_df7 | 1577.0 | 1.07x | 154.05 | 28.40 | 1303.9 | 5.47 | 6113 | 0.92 0.81 0.71 0.62 0.54 0.47 0.40 |
| fewshot_c64 | vllm_q6s_mtp3 | 1633.6 | 1.11x | 104.64 | 33.45 | 418.1 | 3.47 | 9547 | 0.93 0.83 0.71 |
| gsm8k_c1 | nano_q6s | 737.8 | 4.10x | 0.05 | 1.25 | 23.6 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q6sp | 180.1 | - | 5.47 | 5.47 | 23.6 | - | - | - |
| gsm8k_c1 | sglang_q6s | 156.0 | - | 6.21 | 6.21 | 54.4 | - | - | - |
| gsm8k_c1 | sglang_q6s_nextn | 233.6 | 1.50x | 13.73 | 3.97 | 64.8 | 3.42 | log, 42 lines | - |
| gsm8k_c1 | vllm_q6s | 151.7 | - | 6.42 | 6.42 | 46.8 | - | - | - |
| gsm8k_c1 | vllm_q6s_df15 | 468.1 | 3.09x | 12.91 | 1.77 | 69.3 | 6.99 | 832 | 0.92 0.80 0.68 0.58 0.50 0.45 0.37 0.33 |
| gsm8k_c1 | vllm_q6s_df7 | 429.4 | 2.83x | 11.36 | 1.99 | 66.6 | 5.53 | 1046 | 0.92 0.82 0.72 0.63 0.55 0.48 0.40 |
| gsm8k_c1 | vllm_q6s_mtp1 | 222.6 | 1.47x | 8.28 | 4.25 | 58.9 | 1.94 | 2949 | 0.94 |
| gsm8k_c1 | vllm_q6s_mtp2 | 258.5 | 1.70x | 10.05 | 3.60 | 60.2 | 2.77 | 2075 | 0.94 0.83 |
| gsm8k_c1 | vllm_q6s_mtp3 | 269.9 | 1.78x | 11.83 | 3.44 | 61.8 | 3.43 | 1682 | 0.93 0.81 0.68 |
| gsm8k_c16 | nano_q6s | 3191.0 | 1.61x | 0.05 | 4.37 | 64.2 | 4.71 | 3208 | Q16:24 Q10:47 Q6:3160 Q4:13 Q3:13 Q2:1 Q1:366 |
| gsm8k_c16 | nano_q6sp | 1983.2 | - | 7.03 | 7.30 | 87.7 | - | - | - |
| gsm8k_c16 | sglang_q6s | 1635.5 | - | 7.95 | 8.92 | 133.9 | - | - | - |
| gsm8k_c16 | sglang_q6s_nextn | 1778.8 | 1.09x | 22.55 | 8.01 | 126.1 | 3.45 | log, 8 lines | - |
| gsm8k_c16 | vllm_q6s | 1623.2 | - | 8.11 | 8.92 | 139.4 | - | - | - |
| gsm8k_c16 | vllm_q6s_df15 | 2097.4 | 1.29x | 41.74 | 6.24 | 187.2 | 7.13 | 2193 | 0.90 0.78 0.67 0.60 0.52 0.45 0.39 0.34 |
| gsm8k_c16 | vllm_q6s_df7 | 2399.3 | 1.48x | 25.14 | 5.48 | 160.9 | 5.57 | 2778 | 0.92 0.81 0.72 0.64 0.56 0.49 0.43 |
| gsm8k_c16 | vllm_q6s_mtp1 | 1943.5 | 1.20x | 11.39 | 7.36 | 135.3 | 1.94 | 7916 | 0.94 |
| gsm8k_c16 | vllm_q6s_mtp2 | 2196.8 | 1.35x | 14.74 | 6.39 | 135.2 | 2.77 | 5564 | 0.93 0.83 |
| gsm8k_c16 | vllm_q6s_mtp3 | 2190.1 | 1.35x | 18.69 | 6.37 | 138.6 | 3.44 | 4462 | 0.93 0.82 0.70 |
| gsm8k_think_c1 | nano_q6s | 772.0 | 4.28x | 0.05 | 1.21 | 23.5 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q6sp | 180.4 | - | 5.47 | 5.47 | 23.1 | - | - | - |
| gsm8k_think_c1 | sglang_q6s | 156.4 | - | 6.21 | 6.21 | 53.9 | - | - | - |
| gsm8k_think_c1 | sglang_q6s_nextn | 236.7 | 1.51x | 13.74 | 3.91 | 64.2 | 3.44 | log, 45 lines | - |
| gsm8k_think_c1 | vllm_q6s | 152.0 | - | 6.42 | 6.42 | 46.5 | - | - | - |
| gsm8k_think_c1 | vllm_q6s_df15 | 489.6 | 3.22x | 12.93 | 1.68 | 69.7 | 7.31 | 853 | 0.88 0.74 0.66 0.58 0.52 0.48 0.42 0.37 |
| gsm8k_think_c1 | vllm_q6s_df7 | 435.4 | 2.86x | 11.36 | 2.01 | 66.8 | 5.55 | 1113 | 0.91 0.78 0.70 0.63 0.57 0.51 0.45 |
| gsm8k_think_c1 | vllm_q6s_mtp1 | 223.4 | 1.47x | 8.29 | 4.25 | 57.5 | 1.94 | 3160 | 0.94 |
| gsm8k_think_c1 | vllm_q6s_mtp2 | 260.6 | 1.71x | 10.05 | 3.60 | 61.2 | 2.78 | 2209 | 0.93 0.84 |
| gsm8k_think_c1 | vllm_q6s_mtp3 | 274.5 | 1.81x | 11.84 | 3.35 | 63.0 | 3.46 | 1775 | 0.93 0.82 0.71 |
| gsm8k_think_c16 | nano_q6s | 3211.8 | 1.52x | 0.05 | 4.33 | 70.3 | 4.72 | 3392 | Q16:51 Q10:68 Q6:3295 Q4:13 Q2:1 Q1:437 |
| gsm8k_think_c16 | nano_q6sp | 2119.0 | - | 7.04 | 7.12 | 115.1 | - | - | - |
| gsm8k_think_c16 | sglang_q6s | 1836.2 | - | 7.97 | 7.99 | 185.7 | - | - | - |
| gsm8k_think_c16 | sglang_q6s_nextn | 1821.9 | 0.99x | 22.58 | 7.84 | 127.9 | 3.49 | log, 8 lines | - |
| gsm8k_think_c16 | vllm_q6s | 1833.6 | - | 8.14 | 8.15 | 147.7 | - | - | - |
| gsm8k_think_c16 | vllm_q6s_df15 | 2233.5 | 1.22x | 41.63 | 5.89 | 160.7 | 7.36 | 2265 | 0.88 0.75 0.66 0.59 0.54 0.49 0.43 0.37 |
| gsm8k_think_c16 | vllm_q6s_df7 | 2391.0 | 1.30x | 25.16 | 5.56 | 156.3 | 5.55 | 2965 | 0.89 0.78 0.70 0.63 0.58 0.52 0.46 |
| gsm8k_think_c16 | vllm_q6s_mtp1 | 2118.1 | 1.16x | 11.44 | 6.86 | 187.9 | 1.94 | 8415 | 0.94 |
| gsm8k_think_c16 | vllm_q6s_mtp2 | 2263.9 | 1.23x | 14.82 | 6.39 | 185.8 | 2.80 | 5858 | 0.94 0.85 |
| gsm8k_think_c16 | vllm_q6s_mtp3 | 2264.3 | 1.23x | 18.76 | 6.23 | 187.0 | 3.50 | 4685 | 0.94 0.84 0.73 |
| humaneval_c1 | nano_q6s | 1110.3 | 6.21x | 0.05 | 0.66 | 27.7 | 11.28 | 355 | Q16:374 Q10:2 |
| humaneval_c1 | nano_q6sp | 178.7 | - | 5.47 | 5.47 | 24.9 | - | - | - |
| humaneval_c1 | sglang_q6s | 153.5 | - | 6.21 | 6.21 | 56.1 | - | - | - |
| humaneval_c1 | sglang_q6s_nextn | 241.6 | 1.57x | 13.74 | 3.70 | 65.7 | 3.66 | log, 27 lines | - |
| humaneval_c1 | vllm_q6s | 150.0 | - | 6.42 | 6.41 | 46.9 | - | - | - |
| humaneval_c1 | vllm_q6s_df15 | 677.0 | 4.51x | 12.94 | 0.94 | 69.6 | 11.97 | 333 | 0.96 0.91 0.88 0.84 0.83 0.80 0.74 0.72 |
| humaneval_c1 | vllm_q6s_df7 | 510.2 | 3.40x | 11.38 | 1.49 | 67.1 | 7.21 | 553 | 0.97 0.94 0.92 0.90 0.87 0.84 0.78 |
| humaneval_c1 | vllm_q6s_mtp1 | 220.4 | 1.47x | 8.30 | 4.18 | 58.7 | 1.97 | 2014 | 0.97 |
| humaneval_c1 | vllm_q6s_mtp2 | 260.0 | 1.73x | 10.07 | 3.46 | 60.4 | 2.87 | 1386 | 0.96 0.91 |
| humaneval_c1 | vllm_q6s_mtp3 | 280.8 | 1.87x | 11.85 | 3.15 | 61.0 | 3.71 | 1080 | 0.96 0.91 0.84 |
| humaneval_c16 | nano_q6s | 3156.2 | 1.81x | 0.10 | 3.97 | 109.2 | 10.86 | 1203 | Q16:1207 Q6:15 Q3:27 Q2:1 Q1:297 |
| humaneval_c16 | nano_q6sp | 1743.6 | - | 7.07 | 8.16 | 51.3 | - | - | - |
| humaneval_c16 | sglang_q6s | 1357.0 | - | 7.99 | 10.72 | 67.8 | - | - | - |
| humaneval_c16 | sglang_q6s_nextn | 1622.8 | 1.20x | 22.63 | 8.66 | 115.0 | 3.71 | log, 6 lines | - |
| humaneval_c16 | vllm_q6s | 1406.4 | - | 8.14 | 10.28 | 101.2 | - | - | - |
| humaneval_c16 | vllm_q6s_df15 | 2686.5 | 1.91x | 42.12 | 4.35 | 198.8 | 11.12 | 1201 | 0.95 0.87 0.82 0.77 0.74 0.70 0.67 0.65 |
| humaneval_c16 | vllm_q6s_df7 | 2512.2 | 1.79x | 25.23 | 5.27 | 162.9 | 6.89 | 1930 | 0.96 0.92 0.87 0.83 0.80 0.77 0.75 |
| humaneval_c16 | vllm_q6s_mtp1 | 1764.9 | 1.25x | 11.46 | 8.00 | 122.9 | 1.97 | 6742 | 0.97 |
| humaneval_c16 | vllm_q6s_mtp2 | 1960.5 | 1.39x | 14.82 | 7.04 | 127.7 | 2.88 | 4617 | 0.96 0.92 |
| humaneval_c16 | vllm_q6s_mtp3 | 2074.4 | 1.47x | 18.66 | 6.49 | 131.8 | 3.71 | 3562 | 0.96 0.91 0.84 |
| humaneval_c16s | nano_q6s | 2872.0 | 1.79x | 0.05 | 4.22 | 118.5 | 10.01 | 1339 | Q16:1359 Q4:28 Q2:1 Q1:345 |
| humaneval_c16s | nano_q6sp | 1602.0 | - | 7.75 | 8.82 | 45.8 | - | - | - |
| humaneval_c16s | vllm_q6s | 1384.6 | - | 8.35 | 10.52 | 66.7 | - | - | - |
| humaneval_c16s | vllm_q6s_df15 | 2438.7 | 1.76x | 43.89 | 4.78 | 208.8 | 10.56 | 1253 | 0.93 0.86 0.79 0.74 0.71 0.67 0.64 0.61 |
| humaneval_c16s | vllm_q6s_df7 | 2400.8 | 1.73x | 26.11 | 5.37 | 159.4 | 6.70 | 1985 | 0.95 0.90 0.84 0.80 0.77 0.74 0.71 |
| humaneval_c16s | vllm_q6s_mtp3 | 2035.0 | 1.47x | 19.46 | 6.56 | 117.1 | 3.67 | 3615 | 0.96 0.89 0.82 |
| humaneval_c1s | nano_q6s | 1022.8 | 6.41x | 0.05 | 0.72 | 28.9 | 11.09 | 362 | Q16:382 |
| humaneval_c1s | nano_q6sp | 159.5 | - | 6.13 | 6.14 | 26.2 | - | - | - |
| humaneval_c1s | vllm_q6s | 148.1 | - | 6.50 | 6.49 | 49.0 | - | - | - |
| humaneval_c1s | vllm_q6s_df15 | 624.7 | 4.22x | 13.17 | 1.07 | 71.7 | 11.01 | 366 | 0.93 0.87 0.83 0.79 0.75 0.70 0.66 0.63 |
| humaneval_c1s | vllm_q6s_df7 | 488.2 | 3.30x | 11.53 | 1.54 | 68.4 | 6.90 | 591 | 0.96 0.91 0.87 0.84 0.81 0.78 0.74 |
| humaneval_c1s | vllm_q6s_mtp3 | 277.5 | 1.87x | 11.96 | 3.17 | 64.0 | 3.69 | 1094 | 0.96 0.90 0.84 |
| humaneval_c4 | nano_q6s | 2054.0 | 3.55x | 0.05 | 1.32 | 55.4 | 10.70 | 395 | Q16:406 Q6:2 Q4:2 Q2:3 Q1:33 |
| humaneval_c4 | nano_q6sp | 578.4 | - | 5.83 | 6.03 | 32.7 | - | - | - |
| humaneval_c4 | sglang_q6s | 465.6 | - | 6.64 | 7.28 | 60.3 | - | - | - |
| humaneval_c4 | sglang_q6s_nextn | 696.1 | 1.50x | 15.23 | 4.69 | 79.9 | 3.70 | log, 9 lines | - |
| humaneval_c4 | vllm_q6s | 474.5 | - | 6.81 | 7.27 | 57.2 | - | - | - |
| humaneval_c4 | vllm_q6s_df15 | 1422.8 | 3.00x | 17.63 | 1.83 | 95.7 | 11.13 | 382 | 0.94 0.88 0.83 0.78 0.75 0.71 0.68 0.65 |
| humaneval_c4 | vllm_q6s_df7 | 1246.0 | 2.63x | 13.30 | 2.30 | 89.7 | 6.92 | 611 | 0.96 0.92 0.88 0.84 0.80 0.77 0.74 |
| humaneval_c4 | vllm_q6s_mtp1 | 645.9 | 1.36x | 8.92 | 5.16 | 76.0 | 1.97 | 2130 | 0.97 |
| humaneval_c4 | vllm_q6s_mtp2 | 751.7 | 1.58x | 11.02 | 4.27 | 77.8 | 2.89 | 1459 | 0.97 0.92 |
| humaneval_c4 | vllm_q6s_mtp3 | 826.1 | 1.74x | 12.89 | 3.84 | 77.9 | 3.72 | 1137 | 0.96 0.91 0.84 |
| humaneval_c64 | nano_q6s | 4616.4 | 1.33x | 0.05 | 11.37 | 164.7 | 5.60 | 5891 | Q16:80 Q10:434 Q6:5217 Q4:233 Q1:847 |
| humaneval_c64 | nano_q6sp | 3479.0 | - | 14.11 | 15.30 | 74.9 | - | - | - |
| humaneval_c64 | sglang_q6s | 735.7 | - | 51.84 | 59.12 | 6245.5 | - | - | - |
| humaneval_c64 | sglang_q6s_nextn | 1594.5 | 2.17x | 28.38 | 10.48 | 5663.9 | 3.70 | log, 14 lines | - |
| humaneval_c64 | vllm_q6s | 2767.9 | - | 14.77 | 20.93 | 138.3 | - | - | - |
| humaneval_c64 | vllm_q6s_df15 | 2851.1 | 1.03x | 76.88 | 6.86 | 2763.7 | 11.24 | 3023 | 0.95 0.88 0.83 0.78 0.75 0.72 0.69 0.66 |
| humaneval_c64 | vllm_q6s_df7 | 3336.2 | 1.21x | 117.30 | 13.94 | 821.9 | 6.93 | 4869 | 0.96 0.92 0.88 0.84 0.81 0.78 0.75 |
| humaneval_c64 | vllm_q6s_mtp1 | 3045.3 | 1.10x | 25.18 | 18.55 | 198.2 | 1.97 | 16971 | 0.97 |
| humaneval_c64 | vllm_q6s_mtp2 | 3255.8 | 1.18x | 35.16 | 17.01 | 238.0 | 2.88 | 11635 | 0.97 0.92 |
| humaneval_c64 | vllm_q6s_mtp3 | 3288.5 | 1.19x | 46.60 | 16.88 | 285.1 | 3.72 | 9062 | 0.96 0.91 0.84 |
| long_c1 | nano_q6s | 238.9 | 1.55x | 0.06 | 3.18 | 117.8 | 2.57 | 1180 | Q16:1204 |
| long_c1 | nano_q6sp | 154.6 | - | 5.49 | 5.49 | 113.3 | - | - | - |
| long_c1 | sglang_q6s | 136.4 | - | 6.24 | 6.23 | 141.7 | - | - | - |
| long_c1 | sglang_q6s_nextn | 146.5 | 1.07x | 13.79 | 5.61 | 157.4 | 2.49 | log, 31 lines | - |
| long_c1 | vllm_q6s | 132.7 | - | 6.44 | 6.43 | 134.1 | - | - | - |
| long_c1 | vllm_q6s_df15 | 153.1 | 1.15x | 13.53 | 5.12 | 190.6 | 2.66 | 1142 | 0.70 0.41 0.24 0.13 0.08 0.04 0.02 0.01 |
| long_c1 | vllm_q6s_df7 | 172.6 | 1.30x | 11.96 | 4.52 | 152.9 | 2.66 | 1139 | 0.71 0.43 0.24 0.13 0.09 0.05 0.03 |
| long_c1 | vllm_q6s_mtp1 | 159.4 | 1.20x | 8.76 | 5.05 | 145.3 | 1.74 | 1711 | 0.74 |
| long_c1 | vllm_q6s_mtp2 | 166.0 | 1.25x | 10.54 | 4.74 | 147.7 | 2.21 | 1346 | 0.73 0.48 |
| long_c1 | vllm_q6s_mtp3 | 158.9 | 1.20x | 12.32 | 5.05 | 147.6 | 2.47 | 1219 | 0.73 0.46 0.28 |
| long_c16 | nano_q6s | 770.4 | 1.02x | 10.25 | 17.23 | 266.5 | 2.14 | 3165 | Q16:11 Q6:8 Q4:61 Q3:3118 Q2:9 Q1:972 |
| long_c16 | nano_q6sp | 758.8 | - | 7.50 | 18.17 | 218.7 | - | - | - |
| long_c16 | sglang_q6s | 658.3 | - | 8.38 | 21.18 | 240.4 | - | - | - |
| long_c16 | sglang_q6s_nextn | 603.0 | 0.92x | 23.30 | 22.66 | 287.1 | 2.46 | log, 5 lines | - |
| long_c16 | vllm_q6s | 648.6 | - | 8.56 | 21.37 | 258.4 | - | - | - |
| long_c16 | vllm_q6s_df15 | 478.2 | 0.74x | 44.39 | 27.42 | 477.4 | 2.64 | 2968 | 0.70 0.41 0.23 0.13 0.07 0.04 0.02 0.01 |
| long_c16 | vllm_q6s_df7 | 583.1 | 0.90x | 27.77 | 22.26 | 408.6 | 2.60 | 3024 | 0.70 0.40 0.23 0.13 0.07 0.04 0.02 |
| long_c16 | vllm_q6s_mtp1 | 654.1 | 1.01x | 12.96 | 20.02 | 387.3 | 1.73 | 4450 | 0.73 |
| long_c16 | vllm_q6s_mtp2 | 669.5 | 1.03x | 16.47 | 18.68 | 393.6 | 2.20 | 3540 | 0.73 0.47 |
| long_c16 | vllm_q6s_mtp3 | 652.6 | 1.01x | 20.60 | 20.51 | 344.7 | 2.46 | 3180 | 0.72 0.46 0.28 |
| w1_c1 | nano_q6 | 179.5 | - | 5.48 | 5.48 | 25.1 | - | - | - |
| w1_c1 | sglang_q6 | 151.0 | - | 6.23 | 6.22 | 104.8 | - | - | - |
| w1_c1 | vllm_q6 | 150.7 | - | 6.43 | 6.43 | 56.8 | - | - | - |
| w1_c16 | nano_q6 | 1586.4 | - | 7.42 | 7.78 | 114.5 | - | - | - |
| w1_c16 | sglang_q6 | 1266.1 | - | 8.31 | 9.16 | 839.4 | - | - | - |
| w1_c16 | vllm_q6 | 1276.8 | - | 8.48 | 10.03 | 507.0 | - | - | - |
| w1_c4 | nano_q6 | 657.6 | - | 5.89 | 5.91 | 46.0 | - | - | - |
| w1_c4 | sglang_q6 | 530.0 | - | 6.72 | 6.72 | 130.5 | - | - | - |
| w1_c4 | vllm_q6 | 526.9 | - | 6.92 | 6.92 | 170.4 | - | - | - |
| w1_c64 | nano_q6 | 2105.7 | - | 15.47 | 32.17 | 490.8 | - | - | - |
| w1_c64 | sglang_q6 | 644.3 | - | 51.75 | 56.49 | 3611.3 | - | - | - |
| w1_c64 | vllm_q6 | 1804.3 | - | 16.46 | 35.32 | 732.6 | - | - | - |
| w1r_r4 | nano_q6 | 966.2 | - | 7.33 | 11.52 | 118.2 | - | - | - |
| w1r_r4 | sglang_q6 | 957.5 | - | 8.56 | 14.49 | 125.0 | - | - | - |
| w1r_r4 | vllm_q6 | 954.4 | - | 9.22 | 15.77 | 225.2 | - | - | - |
| w1s_c1 | nano_q6 | 153.5 | - | 6.14 | 6.15 | 96.3 | - | - | - |
| w1s_c1 | sglang_q6 | 21.1 | - | 6.38 | 6.37 | 105.0 | - | - | - |
| w1s_c1 | vllm_q6 | 142.6 | - | 6.51 | 6.51 | 130.9 | - | - | - |
| w1s_c16 | nano_q6 | 1307.9 | - | 8.10 | 11.02 | 464.1 | - | - | - |
| w1s_c16 | sglang_q6 | 1199.0 | - | 8.56 | 9.42 | 838.7 | - | - | - |
| w1s_c16 | vllm_q6 | 1158.1 | - | 8.75 | 11.69 | 642.2 | - | - | - |
| w1s_c64 | nano_q6 | 2090.0 | - | 15.59 | 32.29 | 491.7 | - | - | - |
| w1s_c64 | sglang_q6 | 649.0 | - | 51.75 | 56.08 | 3599.2 | - | - | - |
| w1s_c64 | vllm_q6 | 1753.6 | - | 17.33 | 36.48 | 596.7 | - | - | - |
| w1u_c1 | nano_q6 | 159.9 | - | 5.48 | 5.48 | 100.9 | - | - | - |
| w1u_c1 | sglang_q6 | 142.1 | - | 6.23 | 6.22 | 108.3 | - | - | - |
| w1u_c1 | vllm_q6 | 134.8 | - | 6.43 | 6.42 | 132.3 | - | - | - |
| w1u_c16 | nano_q6 | 925.7 | - | 7.41 | 13.49 | 473.1 | - | - | - |
| w1u_c16 | sglang_q6 | 828.0 | - | 8.30 | 12.72 | 867.9 | - | - | - |
| w1u_c16 | vllm_q6 | 815.8 | - | 8.47 | 14.56 | 640.5 | - | - | - |
| w2b | nano_q6 | 717.5 | - | 8.54 | 13.93 | 209.3 | - | - | - |
| w2b | sglang_q6 | 559.8 | - | 9.38 | 13.53 | 1156.5 | - | - | - |
| w2b | vllm_q6 | 643.5 | - | 9.59 | 15.55 | 275.4 | - | - | - |
| w3_bg | nano_q6 | 2957.3 | - | 10.07 | 10.46 | 331.6 | - | - | - |
| w3_bg | sglang_q6 | 2658.8 | - | 10.72 | 11.66 | 521.3 | - | - | - |
| w3_bg | vllm_q6 | 2780.6 | - | 10.44 | 11.12 | 383.9 | - | - | - |
| w3_fg | nano_q6 | 2.0 | - | 6.36 | 6.10 | 400.0 | - | - | - |
| w3_fg | sglang_q6 | 2.0 | - | 6.44 | 6.14 | 410.4 | - | - | - |
| w3_fg | vllm_q6 | 2.0 | - | 6.57 | 5.90 | 439.1 | - | - | - |
| warmup | nano_q6 | 583.9 | 0.97x | 7.40 | 19.52 | 473.1 | - | - | - |
| warmup | nano_q6s | 600.5 | - | 0.10 | 3.48 | 45.6 | - | - | - |
| warmup | nano_q6s | 590.7 | 0.98x | 0.06 | 4.63 | 46.6 | - | - | - |
| warmup | nano_q6s | 570.1 | 0.95x | 0.06 | 4.56 | 50.6 | - | - | - |
| warmup | nano_q6sp | 553.7 | 0.92x | 5.80 | 5.81 | 42.3 | - | - | - |
| warmup | nano_q6sp | 562.1 | 0.94x | 5.82 | 5.81 | 43.9 | - | - | - |
| warmup | nano_q6sp | 570.0 | 0.95x | 5.80 | 5.81 | 40.5 | - | - | - |
| warmup | sglang_q6 | 524.8 | 2.29x | 8.28 | 17.14 | 893.1 | - | - | - |
| warmup | sglang_q6s | 229.5 | - | 6.63 | 6.62 | 234.0 | - | - | - |
| warmup | sglang_q6s_nextn | 170.6 | 0.74x | 16.04 | 8.77 | 104.8 | - | - | - |
| warmup | vllm_q6 | 514.6 | 1.23x | 8.45 | 20.50 | 664.6 | - | - | - |
| warmup | vllm_q6s | 418.9 | - | 6.80 | 6.76 | 91.3 | - | - | - |
| warmup | vllm_q6s | 421.3 | 1.01x | 6.81 | 6.76 | 88.5 | - | - | - |
| warmup | vllm_q6s | 418.9 | 1.00x | 6.80 | 6.76 | 92.8 | - | - | - |
| warmup | vllm_q6s_df15 | 375.8 | 0.90x | 17.09 | 5.42 | 94.0 | - | - | - |
| warmup | vllm_q6s_df15 | 380.3 | 0.91x | 16.95 | 5.41 | 93.8 | - | - | - |
| warmup | vllm_q6s_df15 | 377.2 | 0.90x | 17.05 | 5.42 | 94.1 | - | - | - |
| warmup | vllm_q6s_df7 | 352.1 | 0.84x | 12.97 | 5.56 | 146.0 | - | - | - |
| warmup | vllm_q6s_df7 | 359.3 | 0.86x | 12.87 | 5.53 | 136.9 | - | - | - |
| warmup | vllm_q6s_df7 | 357.3 | 0.85x | 13.01 | 5.54 | 136.1 | - | - | - |
| warmup | vllm_q6s_mtp1 | 444.6 | 1.06x | 8.83 | 4.84 | 119.2 | - | - | - |
| warmup | vllm_q6s_mtp2 | 426.1 | 1.02x | 10.93 | 4.79 | 125.9 | - | - | - |
| warmup | vllm_q6s_mtp3 | 419.0 | 1.00x | 12.79 | 5.66 | 125.6 | - | - | - |
| warmup | vllm_q6s_mtp3 | 418.3 | 1.00x | 12.82 | 5.68 | 121.5 | - | - | - |
| warmup | vllm_q6s_mtp3 | 416.0 | 0.99x | 12.80 | 5.70 | 127.1 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q6_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 31 | 231 / 231 |
| nano_q6_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 231 / 231 |
| nano_q6_w1s | 337920 | 71568 | 21.2% | 71 | 201 | 201 | 231 / 231 |
| nano_q6_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 231 / 231 |
| nano_q6_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 231 / 231 |
| nano_q6_w3 | 57344 | 0 | 0.0% | 0 | 128 | 128 | 231 / 231 |
| nano_q6s_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q6s_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q6s_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q6s_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q6s_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q6s_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q6s_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 176 / 176 |
| nano_q6s_docqa_c1 | 68470 | 46176 | 67.4% | 18 | 42 | 42 | 176 / 176 |
| nano_q6s_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 176 / 176 |
| nano_q6s_fewshot_c16 | 140489 | 136192 | 96.9% | 64 | 64 | 64 | 176 / 176 |
| nano_q6s_fewshot_c1 | 52786 | 48864 | 92.6% | 23 | 27 | 27 | 176 / 176 |
| nano_q6s_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 256 | 176 / 176 |
| nano_q6s_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q6s_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q6s_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q6s_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q6s_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q6s_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 66 | 66 | 176 / 176 |
| nano_q6s_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q6s_humaneval_c1s | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q6s_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q6s_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q6s_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q6s_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q6s_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |
| nano_q6s_specpc | 1780917 | 1553376 | 87.2% | 633 | 890 | 890 | 176 / 176 |
| nano_q6s_specs | 16163 | 240 | 1.5% | 15 | 195 | 195 | 176 / 176 |
| nano_q6sp_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 231 |
| nano_q6sp_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 64 | 231 / 231 |
| nano_q6sp_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 231 |
| nano_q6sp_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 24 | 231 / 231 |
| nano_q6sp_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 231 |
| nano_q6sp_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 153 | 231 / 231 |
| nano_q6sp_docqa_c16 | 187712 | 129760 | 69.1% | 48 | 116 | 116 | 231 / 231 |
| nano_q6sp_docqa_c1 | 68470 | 46176 | 67.4% | 18 | 42 | 42 | 231 / 231 |
| nano_q6sp_docqa_c64 | 768344 | 647616 | 84.3% | 224 | 369 | 369 | 231 / 231 |
| nano_q6sp_fewshot_c16 | 140489 | 136192 | 96.9% | 64 | 64 | 64 | 231 / 231 |
| nano_q6sp_fewshot_c1 | 52786 | 48864 | 92.6% | 23 | 27 | 27 | 231 / 231 |
| nano_q6sp_fewshot_c64 | 562695 | 544768 | 96.8% | 256 | 256 | 256 | 231 / 231 |
| nano_q6sp_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 231 / 231 |
| nano_q6sp_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 231 / 231 |
| nano_q6sp_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 231 / 231 |
| nano_q6sp_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 231 / 231 |
| nano_q6sp_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 231 / 231 |
| nano_q6sp_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 64 | 64 | 231 / 231 |
| nano_q6sp_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 231 / 231 |
| nano_q6sp_humaneval_c1s | 3012 | 0 | 0.0% | 0 | 24 | 24 | 231 / 231 |
| nano_q6sp_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 231 / 231 |
| nano_q6sp_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 231 / 231 |
| nano_q6sp_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 231 / 231 |
| nano_q6sp_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 231 / 231 |
| nano_q6sp_spec | 179669 | 17360 | 9.7% | 193 | 908 | 677 | 231 / 231 |
| nano_q6sp_specpc | 1780917 | 1553664 | 87.2% | 649 | 874 | 874 | 231 / 231 |
| nano_q6sp_specs | 16163 | 0 | 0.0% | 0 | 192 | 192 | 231 / 231 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q6_w1 | 387072 | 70272 | 18.2% |
| vllm_q6_w1r | 122880 | 0 | 0.0% |
| vllm_q6_w1s | 337920 | 43200 | 12.8% |
| vllm_q6_w1u | 75776 | 0 | 0.0% |
| vllm_q6_w2b | 835590 | 580608 | 69.5% |
| vllm_q6_w3 | 57344 | 0 | 0.0% |
| vllm_q6s_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_alpaca_c16s | 1460 | 0 | 0.0% |
| vllm_q6s_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_alpaca_c1s | 517 | 0 | 0.0% |
| vllm_q6s_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c16s | 1460 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c1s | 517 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_df15_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_df15_docqa_c16 | 187712 | 128640 | 68.5% |
| vllm_q6s_df15_docqa_c1 | 68470 | 46080 | 67.3% |
| vllm_q6s_df15_docqa_c64 | 768344 | 5120 | 0.7% |
| vllm_q6s_df15_fewshot_c16 | 140489 | 122880 | 87.5% |
| vllm_q6s_df15_fewshot_c1 | 52786 | 44160 | 83.7% |
| vllm_q6s_df15_fewshot_c64 | 562695 | 491520 | 87.4% |
| vllm_q6s_df15_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_df15_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_df15_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_df15_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c16s | 10753 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c1s | 3012 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_df15_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_df15_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_df15_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_df15_spec | 179669 | 0 | 0.0% |
| vllm_q6s_df15_specpc | 1780917 | 838400 | 47.1% |
| vllm_q6s_df15_specs | 16163 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c16s | 1460 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c1s | 517 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_df7_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_df7_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q6s_df7_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q6s_df7_docqa_c64 | 768344 | 64512 | 8.4% |
| vllm_q6s_df7_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q6s_df7_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q6s_df7_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q6s_df7_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_df7_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_df7_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_df7_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c16s | 10753 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c1s | 3012 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_df7_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_df7_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_df7_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_df7_spec | 179669 | 0 | 0.0% |
| vllm_q6s_df7_specpc | 1780917 | 820800 | 46.1% |
| vllm_q6s_df7_specs | 16163 | 0 | 0.0% |
| vllm_q6s_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q6s_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q6s_docqa_c64 | 768344 | 604800 | 78.7% |
| vllm_q6s_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q6s_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q6s_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q6s_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_humaneval_c16s | 10753 | 0 | 0.0% |
| vllm_q6s_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_humaneval_c1s | 3012 | 0 | 0.0% |
| vllm_q6s_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_mtp1_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_mtp1_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_mtp1_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_mtp1_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_mtp1_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_mtp1_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_mtp1_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_mtp1_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_mtp1_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_mtp1_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_mtp1_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_mtp1_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_mtp1_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_mtp1_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_mtp1_spec | 179669 | 0 | 0.0% |
| vllm_q6s_mtp2_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_mtp2_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_mtp2_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_mtp2_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_mtp2_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_mtp2_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_mtp2_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_mtp2_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_mtp2_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_mtp2_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_mtp2_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_mtp2_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_mtp2_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_mtp2_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_mtp2_spec | 179669 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c16 | 1460 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c16s | 1460 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c1 | 517 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c1s | 517 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c4 | 571 | 0 | 0.0% |
| vllm_q6s_mtp3_alpaca_c64 | 5877 | 0 | 0.0% |
| vllm_q6s_mtp3_docqa_c16 | 187712 | 122688 | 65.4% |
| vllm_q6s_mtp3_docqa_c1 | 68470 | 40896 | 59.7% |
| vllm_q6s_mtp3_docqa_c64 | 768344 | 604800 | 78.7% |
| vllm_q6s_mtp3_fewshot_c16 | 140489 | 110592 | 78.7% |
| vllm_q6s_mtp3_fewshot_c1 | 52786 | 39744 | 75.3% |
| vllm_q6s_mtp3_fewshot_c64 | 562695 | 442368 | 78.6% |
| vllm_q6s_mtp3_gsm8k_c16 | 4545 | 0 | 0.0% |
| vllm_q6s_mtp3_gsm8k_c1 | 1717 | 0 | 0.0% |
| vllm_q6s_mtp3_gsm8k_think_c16 | 4669 | 0 | 0.0% |
| vllm_q6s_mtp3_gsm8k_think_c1 | 1778 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c16 | 10753 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c16s | 10753 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c1 | 3012 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c1s | 3012 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c4 | 3281 | 0 | 0.0% |
| vllm_q6s_mtp3_humaneval_c64 | 26896 | 0 | 0.0% |
| vllm_q6s_mtp3_long_c16 | 80870 | 0 | 0.0% |
| vllm_q6s_mtp3_long_c1 | 33302 | 0 | 0.0% |
| vllm_q6s_mtp3_spec | 179669 | 0 | 0.0% |
| vllm_q6s_mtp3_specpc | 1780917 | 1361088 | 76.4% |
| vllm_q6s_mtp3_specs | 16163 | 0 | 0.0% |
| vllm_q6s_spec | 179669 | 0 | 0.0% |
| vllm_q6s_specpc | 1780917 | 1361088 | 76.4% |
| vllm_q6s_specs | 16163 | 0 | 0.0% |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 8.692 | reference |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.698 | 98.68% vs nano_w4a |

## What each server logged

### nano_q6

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q6s

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 98.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 55.8 s
```

### nano_q6sp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### sglang_q6

```text
[2026-11-28 13:31:46] Attention backend not specified. Use flashinfer backend by default.
[2026-11-28 13:31:48] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-28 13:32:06] Multimodal attention backend not set. Use triton_attn.
[2026-11-28 13:32:06] Using triton_attn as multimodal attention backend.
[2026-11-28 13:32:06] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-28 13:32:10] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-28 13:32:10] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-28 13:32:12] Warmed fused Mamba slot copy kernel in 1462.167 ms
[2026-11-28 13:32:12] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-28 13:32:12] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-28 13:32:12] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-28 13:32:12] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-28 13:32:29] Capture target prefill CUDA graph end. elapsed=17.06 s, mem usage=1.12 GB, avail mem=7.86 GB.
[2026-11-28 13:32:29] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.86 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.86 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-28 13:32:30] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-28 13:32:32] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=2.45 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-28 13:32:32] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-28 13:32:32] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
```

### sglang_q6s

```text
[2026-11-28 12:45:48] Attention backend not specified. Use flashinfer backend by default.
[2026-11-28 12:45:56] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-28 12:46:13] Multimodal attention backend not set. Use triton_attn.
[2026-11-28 12:46:13] Using triton_attn as multimodal attention backend.
[2026-11-28 12:46:13] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-28 12:46:28] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-28 12:46:28] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-28 12:46:30] Warmed fused Mamba slot copy kernel in 2239.838 ms
[2026-11-28 12:46:30] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-28 12:46:30] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-28 12:46:30] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-28 12:46:30] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-28 12:54:08] Capture target prefill CUDA graph end. elapsed=458.17 s, mem usage=1.13 GB, avail mem=7.85 GB.
[2026-11-28 12:54:08] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.85 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.85 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-28 12:54:09] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-28 12:54:13] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=4.88 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-28 12:54:13] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-28 12:54:13] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
```

### sglang_q6s_nextn

```text
[2026-11-28 13:04:28] Attention backend not specified. Use flashinfer backend by default.
[2026-11-28 13:04:28] Max running requests is reset to 48 for speculative decoding. You can override this by explicitly setting --max-running-requests.
[2026-11-28 13:04:30] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-28 13:04:48] Multimodal attention backend not set. Use triton_attn.
[2026-11-28 13:04:48] Using triton_attn as multimodal attention backend.
[2026-11-28 13:04:48] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-28 13:04:54] max_running_requests is capped to 18 by the mamba state cache (max_mamba_cache_size=91, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-28 13:04:54] Mamba Cache is allocated. max_mamba_cache_size: 91, conv_state size: 0.10GB, ssm_state size: 4.31GB intermediate_ssm_state_cache size: 3.56GB intermediate_conv_window_cache size: 0.04GB 
[2026-11-28 13:04:55] Warmed fused Mamba slot copy kernel in 1457.430 ms
[2026-11-28 13:04:58] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 297715, K size: 4.54 GB, V size: 4.54 GB
[2026-11-28 13:04:58] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 297715, K size: 0.57 GB, V size: 0.57 GB
[2026-11-28 13:04:58] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-28 13:04:58] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-28 13:04:58] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=11.57 GB
[2026-11-28 13:05:16] Capture target prefill CUDA graph end. elapsed=17.84 s, mem usage=1.14 GB, avail mem=10.43 GB.
[2026-11-28 13:05:16] Capture target verify CUDA graph begin. backend=full, num_tokens_per_req=4, avail mem=10.43 GB
[2026-11-28 13:05:43] Capture target verify CUDA graph end. bs=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18], elapsed=27.24 s, mem usage=0.18 GB, avail mem=10.25 GB.
[2026-11-28 13:05:43] Capture draft prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304
```

### vllm_q6

```text
(APIServer pid=74998) INFO 11-28 13:22:34 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=74998) INFO 11-28 13:22:38 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=74998) INFO 11-28 13:22:38 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=74998) INFO 11-28 13:22:38 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=75149) INFO 11-28 13:22:54 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=75149) INFO 11-28 13:22:58 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=75149) INFO 11-28 13:22:58 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=75149) INFO 11-28 13:22:58 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=75149) INFO 11-28 13:22:58 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=75149) INFO 11-28 13:22:58 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=75149) INFO 11-28 13:23:03 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=75149) INFO 11-28 13:23:03 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=75149) INFO 11-28 13:23:03 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=75149) INFO 11-28 13:23:07 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=75149) INFO 11-28 13:23:07 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=75149) INFO 11-28 13:23:07 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=75149) INFO 11-28 13:23:07 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=75149) INFO 11-28 13:23:07 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=75149) INFO 11-28 13:23:08 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.34it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.60it/s]
C
```

### vllm_q6s_df15

```text
(APIServer pid=55866) INFO 11-28 12:30:14 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=55866) INFO 11-28 12:30:14 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=55866) INFO 11-28 12:30:18 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=55866) INFO 11-28 12:30:18 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=55866) INFO 11-28 12:30:18 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=55866) INFO 11-28 12:30:18 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=55866) WARNING 11-28 12:30:18 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(APIServer pid=55866) WARNING 11-28 12:30:18 [vllm.py:2310] The dflash draft pass fits at most 128 requests within max_num_batched_tokens=2048. Overriding max_num_active_seqs from 256 to 128.
(EngineCore pid=56017) INFO 11-28 12:30:35 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=15), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=N
(EngineCore pid=56017) INFO 11-28 12:30:38 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=56017) INFO 11-28 12:30:38 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=56017) INFO 11-28 12:30:38 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=56017) INFO 11-28 12:30:38 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=56017) INFO 11-28 12:30:39 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=56017) INFO 11-28 12:30:39 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=56017) INFO 11-28 12:30:42 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=56017) W
```

### vllm_q6s_df7

```text
(APIServer pid=50347) INFO 11-28 12:15:49 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=50347) INFO 11-28 12:15:49 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=50347) INFO 11-28 12:15:53 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=50347) INFO 11-28 12:16:06 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=50347) INFO 11-28 12:16:06 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=50347) INFO 11-28 12:16:06 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=50347) WARNING 11-28 12:16:06 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=50595) INFO 11-28 12:16:22 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=7), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=50595) INFO 11-28 12:16:26 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=50595) INFO 11-28 12:16:26 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=50595) INFO 11-28 12:16:26 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=50595) INFO 11-28 12:16:26 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=50595) INFO 11-28 12:16:26 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=50595) INFO 11-28 12:16:26 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=50595) INFO 11-28 12:16:30 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=50595) WARNING 11-28 12:16:30 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_ba
```

### vllm_q6s

```text
(APIServer pid=32718) INFO 11-28 11:29:34 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=32718) INFO 11-28 11:29:37 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=32718) INFO 11-28 11:29:38 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=32718) INFO 11-28 11:29:38 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=32866) INFO 11-28 11:29:54 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=32866) INFO 11-28 11:29:58 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=32866) INFO 11-28 11:29:58 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=32866) INFO 11-28 11:29:58 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=32866) INFO 11-28 11:29:58 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=32866) INFO 11-28 11:29:58 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=32866) INFO 11-28 11:30:02 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=32866) INFO 11-28 11:30:02 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=32866) INFO 11-28 11:30:02 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=32866) INFO 11-28 11:30:06 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=32866) INFO 11-28 11:30:06 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=32866) INFO 11-28 11:30:06 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=32866) INFO 11-28 11:30:06 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=32866) INFO 11-28 11:30:06 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=32866) INFO 11-28 11:30:08 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.54it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.70it/s]
C
```

### vllm_q6s_mtp1

```text
(APIServer pid=38510) INFO 11-28 11:45:21 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=38510) INFO 11-28 11:45:21 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=38510) INFO 11-28 11:45:25 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=38510) INFO 11-28 11:45:39 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=38510) INFO 11-28 11:45:39 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=38510) INFO 11-28 11:45:39 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=38510) WARNING 11-28 11:45:39 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=38765) INFO 11-28 11:45:56 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=1), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=38765) INFO 11-28 11:46:00 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=38765) INFO 11-28 11:46:00 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=38765) INFO 11-28 11:46:00 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=38765) INFO 11-28 11:46:00 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=38765) INFO 11-28 11:46:00 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=38765) INFO 11-28 11:46:00 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=38765) INFO 11-28 11:46:07 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=38765) INFO 11-28 11:46:07 [interface.py:1144] Padding mamba page size by 9.09% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=38765) INFO 11-2
```

### vllm_q6s_mtp2

```text
(APIServer pid=41907) INFO 11-28 11:54:02 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=41907) INFO 11-28 11:54:02 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=41907) INFO 11-28 11:54:05 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=41907) WARNING 11-28 11:54:06 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=41907) INFO 11-28 11:54:06 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=41907) INFO 11-28 11:54:06 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=41907) INFO 11-28 11:54:06 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=41907) WARNING 11-28 11:54:06 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=42058) INFO 11-28 11:54:22 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=2), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=42058) INFO 11-28 11:54:26 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=42058) INFO 11-28 11:54:26 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=42058) INFO 11-28 11:54:26 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=42058) INFO 11-28 11:54:26 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=42058) INFO 11-28 11:54:26 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=42058) INFO 11-28 11:54:26 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=42058) INFO 11-28 11:54:33 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore
```

### vllm_q6s_mtp3

```text
(APIServer pid=45027) INFO 11-28 12:01:59 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=45027) INFO 11-28 12:01:59 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=45027) INFO 11-28 12:02:03 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=45027) WARNING 11-28 12:02:03 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=45027) INFO 11-28 12:02:03 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=45027) INFO 11-28 12:02:03 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=45027) INFO 11-28 12:02:03 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=45027) WARNING 11-28 12:02:03 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=45179) INFO 11-28 12:02:19 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=3), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=45179) INFO 11-28 12:02:23 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=45179) INFO 11-28 12:02:23 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=45179) INFO 11-28 12:02:23 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=45179) INFO 11-28 12:02:23 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=45179) INFO 11-28 12:02:23 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=45179) INFO 11-28 12:02:23 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=45179) INFO 11-28 12:02:30 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore
```


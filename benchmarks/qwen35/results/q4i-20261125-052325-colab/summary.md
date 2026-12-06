# Run q4i-20261125-052325-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 67 |
| install_venv | 0 | 101 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 15 |
| tests | 0 | 417 |
| serve | 0 | 2130 |
| environment | 0 | 6 |

## Tests on the GPU

```text
26 passed in 414.65s (0:06:54)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4i | warmup | True | 569.2 | 475.28 | 1421.56 | 7.40 | 120.02 | 19.56 | 1762.48 |
| nano_q4i | w1_c1 | True | 178.0 | 33.77 | 47.60 | 5.48 | 6.06 | 5.49 | 1433.79 |
| nano_q4i | w1_c4 | True | 649.6 | 62.11 | 74.80 | 5.90 | 6.67 | 5.91 | 1568.91 |
| nano_q4i | w1_c16 | True | 1574.3 | 150.52 | 1224.72 | 7.42 | 116.86 | 7.64 | 2173.06 |
| nano_q4i | w1_c64 | True | 2093.3 | 498.76 | 4233.98 | 15.47 | 125.34 | 32.28 | 8722.24 |
| nano_q4i | w1u_c1 | True | 159.7 | 101.92 | 119.40 | 5.48 | 5.90 | 5.48 | 799.37 |
| nano_q4i | w1u_c16 | True | 925.5 | 477.56 | 1323.94 | 7.41 | 119.73 | 13.51 | 2193.67 |
| nano_q4i | w1s_c1 | True | 153.4 | 96.40 | 114.64 | 6.15 | 6.53 | 6.15 | 1665.52 |
| nano_q4i | w1s_c16 | True | 1311.5 | 468.10 | 974.75 | 8.11 | 117.02 | 10.80 | 3255.85 |
| nano_q4i | w1s_c64 | True | 2080.4 | 500.40 | 4532.43 | 15.59 | 125.62 | 32.52 | 8777.42 |
| nano_q4i | w2b | True | 715.5 | 204.08 | 4417.08 | 8.54 | 131.83 | 13.85 | 2060.92 |
| nano_q4i | w1r_r4 | True | 966.1 | 126.45 | 375.95 | 7.34 | 74.93 | 11.55 | 3139.93 |
| nano_q4i0 | warmup | True | 568.9 | 475.01 | 1357.80 | 8.02 | 119.16 | 20.00 | 1760.11 |
| nano_q4i0 | w1_c1 | True | 160.2 | 32.45 | 48.84 | 6.12 | 6.67 | 6.12 | 1594.05 |
| nano_q4i0 | w1_c4 | True | 589.8 | 67.62 | 74.29 | 6.53 | 7.06 | 6.54 | 1733.21 |
| nano_q4i0 | w1_c16 | True | 1492.1 | 131.62 | 1218.91 | 8.05 | 116.15 | 8.25 | 2322.68 |
| nano_q4i0 | w1_c64 | True | 2093.6 | 498.59 | 4349.83 | 15.47 | 125.46 | 32.30 | 8723.78 |
| nano_q4i0 | w1u_c1 | True | 145.3 | 101.39 | 118.07 | 6.12 | 6.40 | 6.12 | 878.98 |
| nano_q4i0 | w1u_c16 | True | 900.1 | 474.19 | 1312.86 | 8.03 | 119.04 | 14.02 | 2254.13 |
| nano_q4i0 | w1s_c1 | True | 154.8 | 95.79 | 113.43 | 6.14 | 6.51 | 6.15 | 1662.94 |
| nano_q4i0 | w1s_c16 | True | 1314.3 | 467.06 | 1049.69 | 8.09 | 116.52 | 10.59 | 3221.32 |
| nano_q4i0 | w1s_c64 | True | 2081.5 | 500.15 | 4239.16 | 15.60 | 125.42 | 32.47 | 8762.98 |
| nano_q4i0 | w2b | True | 697.4 | 189.10 | 4400.33 | 9.17 | 129.83 | 14.45 | 2126.14 |
| nano_q4i0 | w1r_r4 | True | 961.4 | 127.40 | 375.42 | 8.02 | 79.47 | 12.62 | 3364.44 |
| nano_q4is | warmup | True | 502.4 | 61.98 | 137.23 | 0.05 | 51.74 | 4.14 | 224.61 |
| nano_q4is | alpaca_c1 | True | 345.6 | 33.50 | 40.92 | 0.06 | 8.27 | 2.75 | 712.78 |
| nano_q4is | alpaca_c4 | True | 979.3 | 58.34 | 94.37 | 0.06 | 42.19 | 3.65 | 905.39 |
| nano_q4is | alpaca_c16 | True | 1958.0 | 74.45 | 117.79 | 0.05 | 56.62 | 7.06 | 1630.49 |
| nano_q4is | alpaca_c64 | True | 3505.6 | 104.70 | 293.95 | 9.06 | 73.83 | 17.00 | 4265.24 |
| nano_q4is | humaneval_c1 | True | 1033.4 | 39.47 | 44.58 | 0.05 | 8.12 | 0.66 | 141.03 |
| nano_q4is | humaneval_c4 | True | 1836.2 | 66.09 | 93.23 | 0.08 | 47.28 | 1.49 | 305.37 |
| nano_q4is | humaneval_c16 | True | 3050.3 | 164.62 | 296.17 | 0.05 | 92.99 | 3.85 | 979.22 |
| nano_q4is | humaneval_c64 | True | 4579.5 | 221.97 | 419.73 | 0.05 | 139.93 | 11.32 | 2625.78 |
| nano_q4is | gsm8k_c1 | True | 711.4 | 36.29 | 39.45 | 0.05 | 8.06 | 1.25 | 338.16 |
| nano_q4is | gsm8k_c16 | True | 2853.7 | 93.44 | 179.20 | 0.06 | 63.14 | 4.84 | 1309.74 |
| nano_q4is | long_c1 | True | 238.2 | 116.97 | 218.20 | 0.06 | 8.47 | 3.19 | 517.56 |
| nano_q4is | long_c16 | True | 741.4 | 259.62 | 1851.07 | 0.12 | 145.41 | 18.42 | 2516.58 |
| nano_q4is | gsm8k_think_c1 | True | 745.1 | 35.75 | 37.68 | 0.06 | 8.16 | 1.21 | 344.51 |
| nano_q4is | gsm8k_think_c16 | True | 2923.3 | 98.35 | 172.04 | 0.05 | 61.82 | 4.70 | 1309.17 |
| nano_q4is0 | warmup | True | 494.6 | 62.21 | 101.34 | 0.05 | 53.29 | 4.59 | 206.59 |
| nano_q4is0 | alpaca_c1 | True | 322.7 | 34.25 | 39.99 | 0.06 | 8.83 | 2.95 | 767.06 |
| nano_q4is0 | alpaca_c4 | True | 919.8 | 59.42 | 85.48 | 0.05 | 40.27 | 4.03 | 990.87 |
| nano_q4is0 | alpaca_c16 | True | 1955.7 | 73.81 | 104.27 | 0.05 | 56.00 | 7.22 | 1624.43 |
| nano_q4is0 | alpaca_c64 | True | 3551.3 | 94.81 | 301.12 | 13.68 | 76.02 | 16.70 | 4142.54 |
| nano_q4is0 | humaneval_c1 | True | 973.0 | 40.34 | 43.10 | 0.05 | 8.71 | 0.71 | 149.40 |
| nano_q4is0 | humaneval_c4 | True | 1807.8 | 73.27 | 105.73 | 0.05 | 55.24 | 1.47 | 330.09 |
| nano_q4is0 | humaneval_c16 | True | 3067.8 | 156.18 | 395.37 | 0.05 | 89.22 | 3.80 | 973.60 |
| nano_q4is0 | humaneval_c64 | True | 4581.1 | 193.53 | 286.90 | 0.05 | 144.51 | 11.44 | 2630.71 |
| nano_q4is0 | gsm8k_c1 | True | 663.4 | 36.49 | 43.50 | 0.05 | 8.73 | 1.35 | 362.45 |
| nano_q4is0 | gsm8k_c16 | True | 2863.2 | 86.39 | 176.56 | 0.05 | 61.33 | 4.85 | 1290.77 |
| nano_q4is0 | long_c1 | True | 225.2 | 117.05 | 218.28 | 0.07 | 8.99 | 3.43 | 548.15 |
| nano_q4is0 | long_c16 | True | 745.9 | 239.11 | 1858.39 | 0.06 | 136.20 | 18.16 | 2477.98 |
| nano_q4is0 | gsm8k_think_c1 | True | 695.5 | 35.68 | 41.51 | 0.05 | 8.83 | 1.30 | 368.27 |
| nano_q4is0 | gsm8k_think_c16 | True | 2962.9 | 88.61 | 180.04 | 0.05 | 59.28 | 4.65 | 1283.87 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4is | 345.6 | - | 0.06 | 2.75 | 33.5 | 2.89 | 1896 | Q16:968 Q10:934 |
| alpaca_c1 | nano_q4is0 | 322.7 | - | 0.06 | 2.95 | 34.2 | 2.90 | 1888 | Q16:867 Q10:1027 |
| alpaca_c16 | nano_q4is | 1958.0 | - | 0.05 | 7.06 | 74.5 | 2.49 | 5017 | Q10:4 Q6:55 Q4:2241 Q3:2754 Q1:217 |
| alpaca_c16 | nano_q4is0 | 1955.7 | - | 0.05 | 7.22 | 73.8 | 2.49 | 5030 | Q10:10 Q6:68 Q4:2199 Q3:2788 Q1:216 |
| alpaca_c4 | nano_q4is | 979.3 | - | 0.06 | 3.65 | 58.3 | 2.59 | 2000 | Q10:29 Q6:39 Q4:1948 Q1:25 |
| alpaca_c4 | nano_q4is0 | 919.8 | - | 0.05 | 4.03 | 59.4 | 2.82 | 1843 | Q16:1 Q10:53 Q6:1398 Q4:409 Q1:24 |
| alpaca_c64 | nano_q4is | 3505.6 | - | 9.06 | 17.00 | 104.7 | 1.85 | 25507 | Q10:2 Q6:35 Q4:409 Q3:2845 Q2:22279 Q1:6896 |
| alpaca_c64 | nano_q4is0 | 3551.3 | - | 13.68 | 16.70 | 94.8 | 2.00 | 15687 | Q10:5 Q6:11 Q4:659 Q3:5597 Q2:9460 Q1:22505 |
| gsm8k_c1 | nano_q4is | 711.4 | - | 0.05 | 1.25 | 36.3 | 6.49 | 893 | Q16:900 |
| gsm8k_c1 | nano_q4is0 | 663.4 | - | 0.05 | 1.35 | 36.5 | 6.49 | 893 | Q16:900 |
| gsm8k_c16 | nano_q4is | 2853.7 | - | 0.06 | 4.84 | 93.4 | 4.74 | 3264 | Q16:52 Q10:47 Q6:3191 Q1:28 |
| gsm8k_c16 | nano_q4is0 | 2863.2 | - | 0.05 | 4.85 | 86.4 | 4.70 | 3263 | Q16:25 Q10:32 Q6:3240 Q1:46 |
| gsm8k_think_c1 | nano_q4is | 745.1 | - | 0.06 | 1.21 | 35.8 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c1 | nano_q4is0 | 695.5 | - | 0.05 | 1.30 | 35.7 | 6.79 | 920 | Q16:920 |
| gsm8k_think_c16 | nano_q4is | 2923.3 | - | 0.05 | 4.70 | 98.3 | 4.65 | 3531 | Q16:25 Q10:46 Q6:3487 Q1:25 |
| gsm8k_think_c16 | nano_q4is0 | 2962.9 | - | 0.05 | 4.65 | 88.6 | 4.74 | 3471 | Q16:57 Q10:43 Q6:3407 Q1:30 |
| humaneval_c1 | nano_q4is | 1033.4 | - | 0.05 | 0.66 | 39.5 | 11.26 | 356 | Q16:372 Q10:5 |
| humaneval_c1 | nano_q4is0 | 973.0 | - | 0.05 | 0.71 | 40.3 | 11.28 | 355 | Q16:374 Q10:2 |
| humaneval_c16 | nano_q4is | 3050.3 | - | 0.05 | 3.85 | 164.6 | 11.03 | 1211 | Q16:1244 Q1:28 |
| humaneval_c16 | nano_q4is0 | 3067.8 | - | 0.05 | 3.80 | 156.2 | 10.97 | 1217 | Q16:1246 Q1:26 |
| humaneval_c4 | nano_q4is | 1836.2 | - | 0.08 | 1.49 | 66.1 | 10.62 | 399 | Q16:417 Q1:33 |
| humaneval_c4 | nano_q4is0 | 1807.8 | - | 0.05 | 1.47 | 73.3 | 10.81 | 394 | Q16:409 Q1:3 |
| humaneval_c64 | nano_q4is | 4579.5 | - | 0.05 | 11.32 | 222.0 | 5.59 | 6005 | Q16:125 Q10:64 Q6:5881 Q1:257 |
| humaneval_c64 | nano_q4is0 | 4581.1 | - | 0.05 | 11.44 | 193.5 | 5.49 | 6118 | Q16:42 Q6:6137 Q1:320 |
| long_c1 | nano_q4is | 238.2 | - | 0.06 | 3.19 | 117.0 | 2.58 | 1178 | Q16:1202 Q1:4 |
| long_c1 | nano_q4is0 | 225.2 | - | 0.07 | 3.43 | 117.0 | 2.57 | 1180 | Q16:1204 |
| long_c16 | nano_q4is | 741.4 | - | 0.12 | 18.42 | 259.6 | 2.12 | 3180 | Q16:3 Q6:12 Q4:81 Q3:3107 Q2:16 Q1:967 |
| long_c16 | nano_q4is0 | 745.9 | - | 0.06 | 18.16 | 239.1 | 2.14 | 3519 | Q16:12 Q6:2 Q4:230 Q3:3308 Q1:172 |
| w1_c1 | nano_q4i | 178.0 | - | 5.48 | 5.49 | 33.8 | - | - | - |
| w1_c1 | nano_q4i0 | 160.2 | 0.90x | 6.12 | 6.12 | 32.5 | - | - | - |
| w1_c16 | nano_q4i | 1574.3 | - | 7.42 | 7.64 | 150.5 | - | - | - |
| w1_c16 | nano_q4i0 | 1492.1 | 0.95x | 8.05 | 8.25 | 131.6 | - | - | - |
| w1_c4 | nano_q4i | 649.6 | - | 5.90 | 5.91 | 62.1 | - | - | - |
| w1_c4 | nano_q4i0 | 589.8 | 0.91x | 6.53 | 6.54 | 67.6 | - | - | - |
| w1_c64 | nano_q4i | 2093.3 | - | 15.47 | 32.28 | 498.8 | - | - | - |
| w1_c64 | nano_q4i0 | 2093.6 | 1.00x | 15.47 | 32.30 | 498.6 | - | - | - |
| w1r_r4 | nano_q4i | 966.1 | - | 7.34 | 11.55 | 126.5 | - | - | - |
| w1r_r4 | nano_q4i0 | 961.4 | 1.00x | 8.02 | 12.62 | 127.4 | - | - | - |
| w1s_c1 | nano_q4i | 153.4 | - | 6.15 | 6.15 | 96.4 | - | - | - |
| w1s_c1 | nano_q4i0 | 154.8 | 1.01x | 6.14 | 6.15 | 95.8 | - | - | - |
| w1s_c16 | nano_q4i | 1311.5 | - | 8.11 | 10.80 | 468.1 | - | - | - |
| w1s_c16 | nano_q4i0 | 1314.3 | 1.00x | 8.09 | 10.59 | 467.1 | - | - | - |
| w1s_c64 | nano_q4i | 2080.4 | - | 15.59 | 32.52 | 500.4 | - | - | - |
| w1s_c64 | nano_q4i0 | 2081.5 | 1.00x | 15.60 | 32.47 | 500.1 | - | - | - |
| w1u_c1 | nano_q4i | 159.7 | - | 5.48 | 5.48 | 101.9 | - | - | - |
| w1u_c1 | nano_q4i0 | 145.3 | 0.91x | 6.12 | 6.12 | 101.4 | - | - | - |
| w1u_c16 | nano_q4i | 925.5 | - | 7.41 | 13.51 | 477.6 | - | - | - |
| w1u_c16 | nano_q4i0 | 900.1 | 0.97x | 8.03 | 14.02 | 474.2 | - | - | - |
| w2b | nano_q4i | 715.5 | - | 8.54 | 13.85 | 204.1 | - | - | - |
| w2b | nano_q4i0 | 697.4 | 0.97x | 9.17 | 14.45 | 189.1 | - | - | - |
| warmup | nano_q4i | 569.2 | - | 7.40 | 19.56 | 475.3 | - | - | - |
| warmup | nano_q4i0 | 568.9 | 1.00x | 8.02 | 20.00 | 475.0 | - | - | - |
| warmup | nano_q4is | 502.4 | 0.88x | 0.05 | 4.14 | 62.0 | - | - | - |
| warmup | nano_q4is0 | 494.6 | 0.87x | 0.05 | 4.59 | 62.2 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4i0_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_q4i0_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 241 / 241 |
| nano_q4i0_w1s | 337920 | 74592 | 22.1% | 74 | 201 | 201 | 241 / 241 |
| nano_q4i0_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_q4i0_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 241 / 241 |
| nano_q4i_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 30 | 232 / 232 |
| nano_q4i_w1r | 122880 | 0 | 0.0% | 0 | 120 | 120 | 232 / 232 |
| nano_q4i_w1s | 337920 | 72576 | 21.5% | 72 | 201 | 201 | 232 / 232 |
| nano_q4i_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 232 / 232 |
| nano_q4i_w2b | 835590 | 582656 | 69.7% | 143 | 392 | 392 | 232 / 232 |
| nano_q4is0_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4is0_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4is0_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4is0_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4is0_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4is0_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4is0_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4is0_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4is0_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4is0_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4is0_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4is0_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4is0_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4is0_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4is0_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4is_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 176 |
| nano_q4is_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4is_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 176 |
| nano_q4is_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 208 | 176 / 176 |
| nano_q4is_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4is_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4is_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 176 / 176 |
| nano_q4is_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 176 / 176 |
| nano_q4is_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 176 / 176 |
| nano_q4is_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 176 / 176 |
| nano_q4is_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 176 / 176 |
| nano_q4is_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 176 / 176 |
| nano_q4is_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 176 / 176 |
| nano_q4is_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 176 / 176 |
| nano_q4is_spec | 179669 | 17360 | 9.7% | 193 | 908 | 732 | 176 / 176 |

## What each server logged

### nano_q4i0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q4i

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22842 blocks (365472 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.31 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_q4is0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4is

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 102.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 48.0 s
```


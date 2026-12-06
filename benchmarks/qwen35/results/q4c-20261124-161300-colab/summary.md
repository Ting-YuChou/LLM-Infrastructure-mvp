# Run q4c-20261124-161300-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 64 |
| install_venv | 0 | 97 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 13 |
| tests | 1 | 437 |
| kbench | 0 | 14 |
| serve | 0 | 1765 |
| environment | 0 | 4 |

## Tests on the GPU

```text
SKIPPED [5] tests/gpu/test_nano_vllm_qwen35_spec_gpu.py:153: only the head has an 8-bit copy
6 failed, 81 passed, 5 skipped, 1 warning in 434.64s (0:07:14)
```

## The DFlash drafter's products alone (us; six layers' projections, fc, the head; CUDA graphs)

x: the quantized copy's time over the dense weight's (below 1: the copy is faster). A draft of B sequences and Q tokens runs its layers at B x Q rows and its head at B x (Q - 1); fc runs on the tokens a step verified.

| rows | layers bf16 | layers 4-bit | x | fc bf16 | fc 4-bit | x | head bf16 | head 8-bit | x | head 4-bit | x |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1833 | 681 | 0.37 | 198 | 60 | 0.30 | 1370 | 706 | 0.51 | 388 | 0.28 |
| 2 | 1838 | 691 | 0.38 | 198 | 60 | 0.30 | 1377 | 710 | 0.52 | 392 | 0.28 |
| 4 | 1841 | 696 | 0.38 | 199 | 60 | 0.30 | 1386 | 717 | 0.52 | 395 | 0.28 |
| 8 | 1839 | 703 | 0.38 | 200 | 61 | 0.31 | 1404 | 724 | 0.52 | 399 | 0.28 |
| 15 | 1841 | 718 | 0.39 | 200 | 62 | 0.31 | 1420 | 737 | 0.52 | 408 | 0.29 |
| 16 | 1846 | 721 | 0.39 | 200 | 62 | 0.31 | 1422 | 738 | 0.52 | 408 | 0.29 |
| 30 | 1915 | 838 | 0.44 | 210 | 66 | 0.32 | 1482 | 891 | 0.60 | 435 | 0.29 |
| 32 | 1927 | 846 | 0.44 | 210 | 67 | 0.32 | 1485 | 885 | 0.60 | 436 | 0.29 |
| 48 | 1952 | 1082 | 0.55 | 215 | 87 | 0.40 | 1501 | 893 | 0.59 | 534 | 0.36 |
| 64 | 1942 | 1271 | 0.65 | 218 | 103 | 0.47 | 1516 | 914 | 0.60 | 672 | 0.44 |
| 96 | 2197 | 1594 | 0.73 | 225 | 153 | 0.68 | 1556 | 1953 | 1.25 | 1042 | 0.67 |
| 128 | 2217 | 1927 | 0.87 | 243 | 182 | 0.75 | 1567 | 2064 | 1.32 | 1287 | 0.82 |
| 192 | 2868 | 2703 | 0.94 | 293 | 253 | 0.86 | 2019 | 3977 | 1.97 | 1910 | 0.95 |
| 256 | 2962 | 3367 | 1.14 | 302 | 335 | 1.11 | 2111 | 4108 | 1.95 | 2540 | 1.20 |
| 512 | 5513 | 6345 | 1.15 | 555 | 716 | 1.29 | 4121 | 8040 | 1.95 | 5230 | 1.27 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_df15 | warmup | True | 426.0 | 74.58 | 169.48 | 0.05 | 53.20 | 4.87 | 257.63 |
| nano_df15 | alpaca_c1 | True | 238.7 | 33.40 | 41.47 | 0.07 | 12.72 | 3.88 | 1012.49 |
| nano_df15 | alpaca_c4 | True | 785.2 | 64.31 | 75.09 | 0.06 | 45.84 | 4.60 | 1147.49 |
| nano_df15 | alpaca_c16 | True | 1794.7 | 78.43 | 111.99 | 0.05 | 58.00 | 7.57 | 1776.55 |
| nano_df15 | alpaca_c64 | True | 3630.6 | 116.04 | 279.15 | 11.03 | 80.91 | 16.06 | 4137.27 |
| nano_df15 | humaneval_c1 | True | 668.0 | 44.88 | 45.99 | 0.05 | 14.17 | 1.14 | 223.13 |
| nano_df15 | humaneval_c4 | True | 1591.9 | 78.24 | 116.49 | 0.05 | 51.12 | 1.69 | 386.47 |
| nano_df15 | humaneval_c16 | True | 2939.5 | 156.97 | 291.64 | 0.05 | 93.25 | 4.06 | 1018.64 |
| nano_df15 | humaneval_c64 | True | 4519.4 | 240.69 | 377.13 | 0.05 | 152.38 | 11.57 | 2701.35 |
| nano_df15 | gsm8k_c1 | True | 462.0 | 35.95 | 44.80 | 0.05 | 14.27 | 1.99 | 505.20 |
| nano_df15 | gsm8k_c16 | True | 2727.1 | 88.27 | 181.59 | 0.05 | 61.83 | 5.04 | 1313.12 |
| nano_df15 | long_c1 | True | 175.5 | 120.29 | 218.44 | 0.07 | 13.43 | 4.72 | 689.83 |
| nano_df15 | long_c16 | True | 705.6 | 280.15 | 1897.84 | 7.95 | 152.09 | 19.45 | 2696.89 |
| nano_df15 | gsm8k_think_c1 | True | 469.7 | 36.08 | 36.77 | 0.05 | 14.36 | 1.90 | 521.06 |
| nano_df15 | gsm8k_think_c16 | True | 2828.1 | 88.16 | 180.67 | 0.05 | 61.15 | 4.85 | 1338.14 |
| nano_df15q | warmup | True | 514.6 | 59.12 | 95.31 | 0.05 | 48.45 | 4.48 | 199.40 |
| nano_df15q | alpaca_c1 | True | 295.9 | 32.66 | 40.94 | 0.06 | 10.38 | 3.13 | 822.61 |
| nano_df15q | alpaca_c4 | True | 913.9 | 59.05 | 82.58 | 0.06 | 42.77 | 3.93 | 1022.51 |
| nano_df15q | alpaca_c16 | True | 2002.4 | 73.36 | 115.38 | 0.06 | 54.28 | 7.05 | 1635.95 |
| nano_df15q | alpaca_c64 | True | 3566.4 | 118.45 | 302.39 | 0.07 | 82.39 | 16.47 | 4126.16 |
| nano_df15q | humaneval_c1 | True | 755.2 | 41.38 | 42.63 | 0.05 | 11.85 | 0.99 | 198.21 |
| nano_df15q | humaneval_c4 | True | 1673.3 | 73.48 | 102.62 | 0.05 | 53.07 | 1.60 | 342.79 |
| nano_df15q | humaneval_c16 | True | 2890.8 | 170.54 | 284.91 | 0.05 | 93.31 | 4.02 | 1021.66 |
| nano_df15q | humaneval_c64 | True | 4522.6 | 234.64 | 301.29 | 0.05 | 142.15 | 11.41 | 2624.95 |
| nano_df15q | gsm8k_c1 | True | 526.5 | 35.46 | 42.82 | 0.05 | 12.04 | 1.76 | 461.27 |
| nano_df15q | gsm8k_c16 | True | 2743.1 | 87.39 | 177.80 | 0.05 | 61.99 | 4.95 | 1334.43 |
| nano_df15q | long_c1 | True | 209.0 | 118.74 | 219.83 | 0.06 | 10.98 | 3.67 | 581.39 |
| nano_df15q | long_c16 | True | 746.2 | 284.54 | 1843.62 | 0.06 | 141.33 | 18.32 | 2498.39 |
| nano_df15q | gsm8k_think_c1 | True | 550.4 | 35.21 | 37.15 | 0.05 | 11.99 | 1.62 | 447.94 |
| nano_df15q | gsm8k_think_c16 | True | 2843.7 | 94.27 | 176.59 | 0.09 | 60.72 | 4.78 | 1341.06 |
| nano_df15q8 | warmup | True | 486.6 | 60.30 | 95.19 | 0.08 | 49.47 | 4.98 | 221.37 |
| nano_df15q8 | alpaca_c1 | True | 286.0 | 33.16 | 39.24 | 0.06 | 10.79 | 3.25 | 859.30 |
| nano_df15q8 | humaneval_c1 | True | 734.1 | 41.61 | 44.95 | 0.05 | 12.20 | 1.00 | 196.24 |
| nano_df15q8 | gsm8k_c1 | True | 513.9 | 34.64 | 42.66 | 0.05 | 12.31 | 1.80 | 473.37 |
| nano_df15q8 | long_c1 | True | 204.4 | 117.88 | 217.84 | 0.08 | 11.29 | 3.91 | 599.87 |
| nano_df15q8 | gsm8k_think_c1 | True | 539.9 | 34.58 | 38.28 | 0.05 | 12.32 | 1.68 | 463.98 |
| nano_plain | warmup | True | 468.3 | 63.72 | 87.92 | 6.45 | 7.34 | 6.45 | 262.79 |
| nano_plain | alpaca_c16 | True | 1655.3 | 67.04 | 95.23 | 7.64 | 34.50 | 8.35 | 2188.19 |
| nano_plain | alpaca_c64 | True | 3691.3 | 106.16 | 287.31 | 13.97 | 36.43 | 15.77 | 4061.56 |
| nano_plain | humaneval_c16 | True | 1580.8 | 59.52 | 228.82 | 7.69 | 36.74 | 9.10 | 2028.13 |
| nano_plain | humaneval_c64 | True | 3229.2 | 97.91 | 744.92 | 14.05 | 39.80 | 16.89 | 3606.26 |
| nano_plain | gsm8k_c16 | True | 1779.2 | 100.45 | 164.47 | 7.66 | 35.52 | 8.18 | 2208.05 |
| nano_plain | long_c16 | True | 720.9 | 220.15 | 1774.09 | 8.14 | 116.28 | 19.40 | 2560.19 |
| nano_plain | gsm8k_think_c16 | True | 1943.7 | 135.96 | 170.34 | 7.68 | 8.24 | 7.69 | 2097.36 |
| nano_df15n | warmup | True | 413.2 | 74.44 | 95.72 | 0.09 | 56.36 | 5.32 | 239.18 |
| nano_df15n | humaneval_c1 | True | 629.7 | 52.31 | 55.08 | 0.05 | 14.49 | 1.15 | 235.43 |

## nano's step trace: nano_df15n (2 sessions, one per workload)

### Session 0

Session: 1.22 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 43 | 0.71 | 58% | 16.5 | 0.5 / 0.7 | 0 | 2.9 |
| prompt rows 1-256 | 13 | 0.51 | 42% | 39.0 | 38.8 / 40.9 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 3.4 / 0.6 / 14.5 | 21.5 / 14.2 / 50.7 | 9.9 / 14.4 / 17.3 | 1.0 | 39.2 / 39.2 / 41.0 | 1.6 / 1.3 / 2.8 | 75.7 / 73.3 / 90.9 |

### Session 1

Session: 6.30 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 362 | 5.37 | 85% | 14.8 | 1.2 / 1.7 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.94 | 15% | 39.0 | 39.6 / 40.5 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.4 | 8.8 / 9.4 / 9.6 | 0.7 / 0.7 / 0.7 | 1.0 | 37.8 / 39.8 / 40.8 | 0.4 / 0.4 / 0.4 | 48.7 / 51.1 / 52.5 |
| miss | 9 | 1.1 / 1.0 / 1.3 | 6.4 / 9.0 / 10.1 | 0.1 / 0.1 / 0.1 | 1.0 | 37.8 / 39.5 / 40.7 | 0.4 / 0.4 / 0.5 | 45.7 / 50.3 / 51.3 |

## nsys: GPU idle and host launches: nano_df15n.sqlite 
Window: steps 211-465 (255), 4775.8 ms; GPU busy 1055.7 ms (22.1%), idle 3720.1 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 22121 | 7.2 |
| 20-100 us | 1247 | 64.5 |
| 0.1-1 ms | 223 | 35.7 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 3612.7 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 2 | 3612.7 |
| prompt rows 1-256 | forward | 1498 | 88.0 |
| - | gaps < 10 us (kernel to kernel) | 21978 | 5.2 |
| decode only | spec_replay | 16 | 4.4 |
| decode only | between steps | 4 | 2.9 |
| prompt rows 1-256 | schedule | 6 | 2.6 |
| prompt rows 1-256 | in a step, no phase | 5 | 1.4 |
| prompt rows 1-256 | prepare | 7 | 1.2 |
| prompt rows 1-256 | sample | 12 | 0.8 |
| decode only | collect | 58 | 0.7 |
| decode only | in a step, no phase | 6 | 0.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 225 | 14.3 / 14.4 | 1.5 / 1.8 | 0.0 / 1.0 | 0 / 1 | 0 / 1013 | 0 / 1 | 0.00 / 12.32 | 0.0 / 14.4 | 1.3 / 1.7 (219) |
| prompt rows 1-256 | 15 | 40.5 / 41.6 | 40.4 / 41.4 | 0.0 / 5.8 | 0 / 615 | 0 / 37 | 0 / 12 | 0.00 / 0.02 | 0.0 / 16.6 | 39.7 / 40.7 (538) |
| no launch | 15 | 13.1 / 14.4 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 12.77 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 11.59 | | collect: cudaEventSynchronize | 3.531 | | _gemv_kernel | 1.549 |
| spec_replay | 1.38 | |  |  | | gemm_w4g32_kernel | 1.242 |
| postprocess | 0.04 | |  |  | | _gdn_verify_kernel | 0.844 |
| schedule | 0.02 | |  |  | | _gdn_commit_kernel | 0.356 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.064 |
|  |  | |  |  | | _paged_block_split_kernel | 0.058 |
|  |  | |  |  | | _dense_gemm_kernel | 0.045 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.031 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 37.51 | | collect: cudaEventSynchronize | 0.004 | | gemm_w4g32_kernel | 2.877 |
| observe | 1.53 | | launch: cudaHostAlloc | 0.003 | | gdn_rule_kernel | 0.612 |
| prepare | 0.44 | |  |  | | _gemv_kernel | 0.367 |
| schedule | 0.41 | |  |  | | index_elementwise_kernel | 0.088 |
| sample | 0.33 | |  |  | | _gdn_prefill_inputs_kernel | 0.085 |
| collect | 0.05 | |  |  | | _add_scaled_rms_norm_kernel | 0.080 |
| postprocess | 0.04 | |  |  | | indexSelectSmallIndex | 0.071 |
|  |  | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 0.068 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 13.01 | | collect: cudaEventSynchronize | 3.405 | |  |  |
| postprocess | 0.16 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 74 | 845.6 | 12.85 |
| cudaGraphLaunch | 70 | 64.7 | 1.32 |
| cudaLaunchKernel | 1326 | 12.7 | 0.04 |
| cuLaunchKernelEx | 900 | 8.4 | 0.04 |
| cudaMemcpyAsync | 451 | 6.0 | 0.04 |
| cudaLaunchKernelExC | 121 | 1.0 | 0.03 |
| cuLaunchKernel | 96 | 1.0 | 0.03 |
| cudaStreamIsCapturing | 544 | 0.7 | 0.00 |
| cudaEventRecordWithFlags | 93 | 0.4 | 0.02 |
| cuKernelGetName | 1326 | 0.3 | 0.00 |
| cudaEventQuery | 19 | 0.2 | 0.01 |
| cuKernelGetFunction | 96 | 0.1 | 0.00 |
| cudaMemsetAsync | 3 | 0.1 | 0.03 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_df15 | 238.7 | - | 0.07 | 3.88 | 33.4 | 2.95 | 1852 | Q16:15 Q10:1157 Q6:685 Q1:36 |
| alpaca_c1 | nano_df15q | 295.9 | - | 0.06 | 3.13 | 32.7 | 2.86 | 1918 | Q16:8 Q10:554 Q6:1361 |
| alpaca_c1 | nano_df15q8 | 286.0 | - | 0.06 | 3.25 | 33.2 | 2.88 | 1906 | Q16:10 Q10:640 Q6:1261 Q1:4 |
| alpaca_c16 | nano_df15 | 1794.7 | 1.08x | 0.05 | 7.57 | 78.4 | 2.69 | 4658 | Q6:115 Q4:4584 Q1:215 |
| alpaca_c16 | nano_df15q | 2002.4 | 1.21x | 0.06 | 7.05 | 73.4 | 2.50 | 4970 | Q10:2 Q6:69 Q4:2147 Q3:2790 Q1:217 |
| alpaca_c16 | nano_plain | 1655.3 | - | 7.64 | 8.35 | 67.0 | - | - | - |
| alpaca_c4 | nano_df15 | 785.2 | - | 0.06 | 4.60 | 64.3 | 2.91 | 1771 | Q10:24 Q6:1744 Q4:20 Q1:46 |
| alpaca_c4 | nano_df15q | 913.9 | - | 0.06 | 3.93 | 59.0 | 2.75 | 1907 | Q10:13 Q6:1254 Q4:655 Q1:23 |
| alpaca_c64 | nano_df15 | 3630.6 | 0.98x | 11.03 | 16.06 | 116.0 | 2.28 | 15567 | Q10:1 Q6:46 Q4:409 Q3:14723 Q2:432 Q1:18616 |
| alpaca_c64 | nano_df15q | 3566.4 | 0.97x | 0.07 | 16.47 | 118.5 | 2.11 | 22574 | Q6:11 Q4:1350 Q3:12122 Q2:9155 Q1:6442 |
| alpaca_c64 | nano_plain | 3691.3 | - | 13.97 | 15.77 | 106.2 | - | - | - |
| gsm8k_c1 | nano_df15 | 462.0 | - | 0.05 | 1.99 | 36.0 | 6.89 | 837 | Q16:845 |
| gsm8k_c1 | nano_df15q | 526.5 | - | 0.05 | 1.76 | 35.5 | 6.56 | 878 | Q16:886 |
| gsm8k_c1 | nano_df15q8 | 513.9 | - | 0.05 | 1.80 | 34.6 | 6.55 | 879 | Q16:887 |
| gsm8k_c16 | nano_df15 | 2727.1 | 1.53x | 0.05 | 5.04 | 88.3 | 4.81 | 3193 | Q16:70 Q10:31 Q6:3123 Q1:92 |
| gsm8k_c16 | nano_df15q | 2743.1 | 1.54x | 0.05 | 4.95 | 87.4 | 4.69 | 3297 | Q16:43 Q10:46 Q6:3013 Q4:224 Q1:27 |
| gsm8k_c16 | nano_plain | 1779.2 | - | 7.66 | 8.18 | 100.5 | - | - | - |
| gsm8k_think_c1 | nano_df15 | 469.7 | - | 0.05 | 1.90 | 36.1 | 6.91 | 900 | Q16:867 Q10:28 Q6:5 |
| gsm8k_think_c1 | nano_df15q | 550.4 | - | 0.05 | 1.62 | 35.2 | 6.70 | 925 | Q16:827 Q10:76 Q6:22 |
| gsm8k_think_c1 | nano_df15q8 | 539.9 | - | 0.05 | 1.68 | 34.6 | 6.77 | 918 | Q16:818 Q10:80 Q6:20 |
| gsm8k_think_c16 | nano_df15 | 2828.1 | 1.46x | 0.05 | 4.85 | 88.2 | 4.77 | 3447 | Q16:65 Q10:45 Q6:3368 Q1:29 |
| gsm8k_think_c16 | nano_df15q | 2843.7 | 1.46x | 0.09 | 4.78 | 94.3 | 4.72 | 3480 | Q16:38 Q10:64 Q6:3394 Q4:16 Q1:28 |
| gsm8k_think_c16 | nano_plain | 1943.7 | - | 7.68 | 7.69 | 136.0 | - | - | - |
| humaneval_c1 | nano_df15 | 668.0 | - | 0.05 | 1.14 | 44.9 | 11.40 | 351 | Q16:300 Q10:72 |
| humaneval_c1 | nano_df15n | 629.7 | - | 0.05 | 1.15 | 52.3 | 11.75 | 341 | Q16:362 |
| humaneval_c1 | nano_df15q | 755.2 | - | 0.05 | 0.99 | 41.4 | 10.78 | 371 | Q16:300 Q10:89 Q6:3 |
| humaneval_c1 | nano_df15q8 | 734.1 | - | 0.05 | 1.00 | 41.6 | 10.76 | 371 | Q16:307 Q10:85 |
| humaneval_c16 | nano_df15 | 2939.5 | 1.86x | 0.05 | 4.06 | 157.0 | 11.09 | 1215 | Q16:1245 Q1:27 |
| humaneval_c16 | nano_df15q | 2890.8 | 1.83x | 0.05 | 4.02 | 170.5 | 10.98 | 1216 | Q16:1244 Q1:28 |
| humaneval_c16 | nano_plain | 1580.8 | - | 7.69 | 9.10 | 59.5 | - | - | - |
| humaneval_c4 | nano_df15 | 1591.9 | - | 0.05 | 1.69 | 78.2 | 11.08 | 385 | Q16:401 Q1:7 |
| humaneval_c4 | nano_df15q | 1673.3 | - | 0.05 | 1.60 | 73.5 | 10.80 | 394 | Q16:409 Q1:6 |
| humaneval_c64 | nano_df15 | 4519.4 | 1.40x | 0.05 | 11.57 | 240.7 | 5.65 | 5949 | Q16:71 Q10:371 Q6:5572 Q1:350 |
| humaneval_c64 | nano_df15q | 4522.6 | 1.40x | 0.05 | 11.41 | 234.6 | 5.66 | 5963 | Q16:89 Q10:377 Q6:5572 Q1:178 |
| humaneval_c64 | nano_plain | 3229.2 | - | 14.05 | 16.89 | 97.9 | - | - | - |
| long_c1 | nano_df15 | 175.5 | - | 0.07 | 4.72 | 120.3 | 2.66 | 1104 | Q16:223 Q10:533 Q6:372 Q1:32 |
| long_c1 | nano_df15q | 209.0 | - | 0.06 | 3.67 | 118.7 | 2.60 | 1144 | Q16:167 Q10:394 Q6:607 Q1:4 |
| long_c1 | nano_df15q8 | 204.4 | - | 0.08 | 3.91 | 117.9 | 2.62 | 1136 | Q16:138 Q10:480 Q6:542 Q1:8 |
| long_c16 | nano_df15 | 705.6 | 0.98x | 7.95 | 19.45 | 280.1 | 2.39 | 2415 | Q6:39 Q4:2397 Q2:16 Q1:1965 |
| long_c16 | nano_df15q | 746.2 | 1.04x | 0.06 | 18.32 | 284.5 | 2.12 | 3574 | Q6:19 Q4:124 Q3:3469 Q1:158 |
| long_c16 | nano_plain | 720.9 | - | 8.14 | 19.40 | 220.2 | - | - | - |
| warmup | nano_df15 | 426.0 | - | 0.05 | 4.87 | 74.6 | - | - | - |
| warmup | nano_df15n | 413.2 | 0.97x | 0.09 | 5.32 | 74.4 | - | - | - |
| warmup | nano_df15q | 514.6 | 1.21x | 0.05 | 4.48 | 59.1 | - | - | - |
| warmup | nano_df15q8 | 486.6 | 1.14x | 0.08 | 4.98 | 60.3 | - | - | - |
| warmup | nano_plain | 468.3 | 1.10x | 6.45 | 6.45 | 63.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_df15_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 199 |
| nano_df15_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 199 |
| nano_df15_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 199 |
| nano_df15_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 185 | 199 / 199 |
| nano_df15_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 199 / 199 |
| nano_df15_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 199 / 199 |
| nano_df15_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 199 / 199 |
| nano_df15_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 199 / 199 |
| nano_df15_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 199 / 199 |
| nano_df15_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 199 / 199 |
| nano_df15_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 199 / 199 |
| nano_df15_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 199 / 199 |
| nano_df15_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 199 / 199 |
| nano_df15_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 199 / 199 |
| nano_df15_spec | 179669 | 17360 | 9.7% | 193 | 908 | 709 | 199 / 199 |
| nano_df15n_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 198 |
| nano_df15n_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 198 |
| nano_df15q8_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 182 |
| nano_df15q8_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 0 | 89 / 182 |
| nano_df15q8_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 0 | 163 / 182 |
| nano_df15q8_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 65 / 182 |
| nano_df15q8_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 0 | 139 / 182 |
| nano_df15q8_spec1 | 40747 | 528 | 1.3% | 33 | 163 | 0 | 163 / 182 |
| nano_df15q_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_df15q_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_df15q_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_df15q_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_df15q_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_df15q_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_df15q_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_df15q_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_df15q_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_df15q_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_df15q_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_df15q_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_df15q_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_df15q_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_df15q_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_plain_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 80 / 241 |
| nano_plain_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 95 | 241 / 241 |
| nano_plain_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 241 / 241 |
| nano_plain_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 241 / 241 |
| nano_plain_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 64 | 64 | 241 / 241 |
| nano_plain_humaneval_c64 | 26896 | 10320 | 38.4% | 70 | 104 | 104 | 241 / 241 |
| nano_plain_long_c16 | 80870 | 656 | 0.8% | 41 | 130 | 130 | 241 / 241 |
| nano_plain_spechi | 135491 | 10976 | 8.1% | 111 | 762 | 521 | 241 / 241 |

## What each server logged

### nano_df15

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 199 state checkpoints, 9.55 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 11175 blocks (178800 tokens, 9.55 GiB); 10.47 GiB already on the GPU of 39.49 GiB (PyTorch reserved 9.94, allocated 9.88), activation peak 1.17 GiB for 1536 tokens (allocated before: 9.87 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 87.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 48.7 s
```

### nano_df15n

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 198 state checkpoints, 9.50 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 11217 blocks (179472 tokens, 9.58 GiB); 10.48 GiB already on the GPU of 39.49 GiB (PyTorch reserved 9.94, allocated 9.88), activation peak 1.17 GiB for 1536 tokens (allocated before: 9.87 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.0 s
```

### nano_df15q8

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 182 state checkpoints, 8.73 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10280 blocks (164480 tokens, 8.78 GiB); 12.05 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.52, allocated 11.47), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.1 s
```

### nano_df15q

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 15.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.0 s
```

### nano_plain

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```


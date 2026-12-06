# Run q4d-20261124-181357-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 68 |
| install_venv | 0 | 98 |
| download_w4a | 0 | 106 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 14 |
| tests | 1 | 507 |
| kbench | 0 | 109 |
| serve | 0 | 1542 |
| environment | 0 | 4 |

## Tests on the GPU

```text
SKIPPED [5] tests/gpu/test_nano_vllm_qwen35_spec_gpu.py:160: only the head has an 8-bit copy
509 passed, 5 skipped, 1 warning in 505.67s (0:08:25)
```

## Gated DeltaNet verify and commit (us a layer; 24 layers' launches as one CUDA graph)

Builds: value columns a program (whole: a program per key head) : warps. Each cell verify / commit.

| sequences | block | whole:4 | 16:4 | 32:4 | 64:4 | 16:2 | 32:2 |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 25.5 / 21.0 | 17.4 / 14.0 | 16.5 / 14.4 | 16.6 / 15.2 | 16.8 / 13.1 | 16.3 / 14.5 |
| 1 | 6 | 67.1 / 40.5 | 35.2 / 25.3 | 34.0 / 25.7 | 36.0 / 24.8 | 34.9 / 23.1 | 37.0 / 24.7 |
| 1 | 16 | 170.1 / 88.3 | 79.2 / 52.9 | 75.9 / 52.8 | 82.9 / 49.5 | 79.4 / 47.1 | 82.6 / 50.0 |
| 2 | 16 | 170.7 / 90.0 | 136.2 / 59.9 | 68.7 / 48.1 | 71.5 / 45.3 | 71.5 / 43.9 | 71.1 / 46.0 |
| 4 | 16 | 140.7 / 78.4 | 170.4 / 91.5 | 125.4 / 85.0 | 128.3 / 79.9 | 130.2 / 78.1 | 126.4 / 59.6 |
| 8 | 16 | 172.1 / 107.2 | 290.2 / 161.8 | 221.2 / 132.6 | 191.5 / 123.6 | 237.5 / 121.5 | 195.1 / 105.1 |
| 16 | 4 | 109.5 / 94.5 | 198.6 / 129.6 | 124.9 / 107.6 | 126.1 / 103.6 | 159.3 / 100.4 | 118.7 / 93.8 |
| 16 | 16 | 362.2 / 205.6 | 559.7 / 293.6 | 396.1 / 224.5 | 326.1 / 213.8 | 427.6 / 215.4 | 324.5 / 184.5 |
| 32 | 4 | 166.5 / 152.1 | 326.2 / 211.1 | 223.9 / 173.3 | 197.9 / 167.5 | 258.4 / 161.2 | 198.3 / 146.8 |
| 64 | 3 | 227.1 / 241.9 | 518.4 / 321.7 | 294.2 / 261.9 | 249.4 / 245.9 | 372.2 / 278.6 | 291.9 / 243.5 |
| 64 | 6 | 411.7 / 277.3 | 974.3 / 520.2 | 638.3 / 389.4 | 515.9 / 371.0 | 755.2 / 387.0 | 536.6 / 320.0 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4c | warmup | True | 449.8 | 62.53 | 184.63 | 0.05 | 51.03 | 4.96 | 236.05 |
| nano_q4c | alpaca_c1 | True | 295.4 | 33.84 | 39.75 | 0.06 | 10.32 | 3.13 | 823.71 |
| nano_q4c | alpaca_c4 | True | 921.6 | 59.97 | 78.92 | 0.06 | 43.90 | 3.91 | 971.44 |
| nano_q4c | alpaca_c16 | True | 1942.8 | 75.05 | 104.65 | 0.06 | 57.31 | 7.15 | 1674.64 |
| nano_q4c | alpaca_c64 | True | 3512.7 | 111.12 | 274.67 | 0.08 | 79.76 | 16.87 | 4229.27 |
| nano_q4c | humaneval_c1 | True | 752.3 | 42.02 | 44.64 | 0.05 | 11.91 | 0.99 | 199.14 |
| nano_q4c | humaneval_c4 | True | 1656.5 | 75.38 | 111.01 | 0.05 | 53.83 | 1.56 | 360.62 |
| nano_q4c | humaneval_c16 | True | 2888.8 | 174.92 | 290.40 | 0.05 | 92.12 | 3.99 | 1048.97 |
| nano_q4c | humaneval_c64 | True | 4545.5 | 228.74 | 252.72 | 0.05 | 138.75 | 11.47 | 2635.98 |
| nano_q4c | gsm8k_c1 | True | 525.2 | 36.28 | 43.21 | 0.05 | 12.05 | 1.77 | 462.58 |
| nano_q4c | gsm8k_c16 | True | 2751.0 | 88.40 | 176.82 | 0.05 | 62.48 | 5.01 | 1343.92 |
| nano_q4c | long_c1 | True | 208.5 | 119.91 | 218.90 | 0.08 | 11.01 | 3.67 | 580.84 |
| nano_q4c | long_c16 | True | 743.5 | 252.81 | 1871.59 | 0.07 | 137.19 | 18.20 | 2454.05 |
| nano_q4c | gsm8k_think_c1 | True | 549.3 | 35.84 | 39.35 | 0.05 | 12.00 | 1.62 | 449.10 |
| nano_q4c | gsm8k_think_c16 | True | 2831.4 | 88.06 | 176.70 | 0.05 | 62.29 | 4.84 | 1342.28 |
| nano_q4d | warmup | True | 494.0 | 62.11 | 103.51 | 0.08 | 52.64 | 4.97 | 226.00 |
| nano_q4d | alpaca_c1 | True | 320.3 | 33.53 | 40.64 | 0.06 | 9.23 | 2.99 | 776.68 |
| nano_q4d | alpaca_c4 | True | 923.7 | 62.55 | 96.79 | 0.06 | 12.41 | 3.93 | 947.20 |
| nano_q4d | alpaca_c16 | True | 1905.0 | 77.51 | 105.62 | 0.07 | 57.72 | 7.30 | 1718.76 |
| nano_q4d | alpaca_c64 | True | 3360.6 | 110.64 | 291.70 | 13.21 | 75.20 | 17.83 | 4519.58 |
| nano_q4d | humaneval_c1 | True | 879.3 | 40.49 | 42.44 | 0.05 | 9.83 | 0.82 | 164.54 |
| nano_q4d | humaneval_c4 | True | 1738.5 | 74.42 | 104.77 | 0.05 | 39.83 | 1.52 | 336.69 |
| nano_q4d | humaneval_c16 | True | 2739.2 | 175.02 | 260.88 | 0.05 | 94.68 | 4.34 | 1090.50 |
| nano_q4d | humaneval_c64 | True | 4086.7 | 224.91 | 423.45 | 0.05 | 162.08 | 12.94 | 3022.13 |
| nano_q4d | gsm8k_c1 | True | 613.7 | 36.25 | 41.26 | 0.05 | 9.88 | 1.48 | 399.41 |
| nano_q4d | gsm8k_c16 | True | 2733.1 | 94.34 | 182.52 | 0.06 | 63.80 | 5.08 | 1363.58 |
| nano_q4d | long_c1 | True | 223.4 | 118.90 | 217.98 | 0.07 | 9.48 | 3.50 | 553.99 |
| nano_q4d | long_c16 | True | 743.8 | 269.23 | 1872.71 | 0.06 | 136.44 | 18.61 | 2517.23 |
| nano_q4d | gsm8k_think_c1 | True | 637.8 | 35.59 | 38.80 | 0.05 | 9.91 | 1.43 | 401.22 |
| nano_q4d | gsm8k_think_c16 | True | 2800.3 | 91.08 | 173.95 | 0.05 | 63.48 | 4.92 | 1344.65 |
| nano_q4d128 | warmup | True | 498.3 | 61.14 | 100.85 | 0.05 | 51.07 | 4.94 | 222.80 |
| nano_q4d128 | alpaca_c16 | True | 1932.3 | 72.80 | 102.67 | 0.06 | 56.89 | 7.25 | 1713.58 |
| nano_q4d128 | alpaca_c64 | True | 3433.9 | 112.33 | 293.90 | 13.98 | 73.72 | 17.41 | 4268.67 |
| nano_q4d128 | humaneval_c16 | True | 2733.8 | 113.77 | 258.91 | 0.05 | 67.19 | 4.91 | 1097.59 |
| nano_q4d128 | humaneval_c64 | True | 3923.1 | 288.62 | 659.70 | 0.05 | 156.95 | 13.39 | 3016.77 |
| nano_q4d128 | gsm8k_c16 | True | 2782.2 | 93.56 | 170.71 | 0.06 | 62.18 | 4.90 | 1311.61 |
| nano_q4d128 | long_c16 | True | 750.3 | 255.76 | 1870.02 | 0.06 | 138.59 | 18.68 | 2535.39 |
| nano_q4d128 | gsm8k_think_c16 | True | 2782.9 | 89.55 | 175.35 | 0.05 | 64.05 | 4.92 | 1377.52 |
| nano_q4dn | warmup | True | 431.8 | 71.37 | 97.82 | 0.06 | 55.98 | 5.22 | 239.45 |
| nano_q4dn | humaneval_c1 | True | 811.8 | 48.35 | 51.88 | 0.05 | 10.11 | 0.83 | 184.79 |

## nano's step trace: nano_q4dn (2 sessions, one per workload)

### Session 0

Session: 1.16 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 45 | 0.64 | 55% | 14.1 | 0.5 / 0.6 | 0 | 3.0 |
| prompt rows 1-256 | 13 | 0.53 | 45% | 40.7 | 40.7 / 42.1 | 421 | 2.2 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 2.6 / 0.6 / 14.3 | 20.3 / 12.7 / 48.5 | 8.1 / 10.5 / 14.5 | 1.0 | 41.0 / 41.0 / 43.3 | 1.3 / 1.2 / 1.9 | 73.4 / 69.5 / 93.0 |

### Session 1

Session: 4.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 381 | 3.98 | 81% | 10.4 | 1.1 / 1.2 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.93 | 19% | 38.8 | 39.3 / 40.8 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.1 / 1.1 / 1.2 | 5.3 / 5.8 / 6.0 | 0.6 / 0.6 / 0.7 | 1.0 | 37.5 / 39.4 / 41.0 | 0.4 / 0.4 / 0.5 | 44.9 / 46.8 / 49.0 |
| miss | 9 | 1.0 / 0.9 / 1.4 | 4.0 / 5.3 / 6.0 | 0.1 / 0.1 / 0.1 | 1.0 | 37.9 / 39.4 / 43.8 | 0.3 / 0.4 / 0.4 | 43.4 / 46.2 / 47.3 |

## nsys: GPU idle and host launches: nano_q4dn.sqlite 
Window: steps 221-488 (268), 2971.9 ms; GPU busy 1639.3 ms (55.2%), idle 1332.7 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 55150 | 15.9 |
| 20-100 us | 3277 | 163.4 |
| 0.1-1 ms | 610 | 92.9 |
| 1-10 ms | 2 | 6.1 |
| >= 10 ms | 1 | 1054.4 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 1 | 1054.4 |
| prompt rows 1-256 | forward | 4031 | 231.8 |
| decode only | spec_replay | 55 | 12.4 |
| - | gaps < 10 us (kernel to kernel) | 54796 | 11.1 |
| prompt rows 1-256 | between steps | 3 | 5.9 |
| decode only | between steps | 8 | 5.2 |
| prompt rows 1-256 | in a step, no phase | 13 | 3.5 |
| prompt rows 1-256 | schedule | 8 | 2.6 |
| prompt rows 1-256 | prepare | 15 | 2.3 |
| decode only | in a step, no phase | 42 | 1.4 |
| prompt rows 1-256 | sample | 20 | 0.8 |
| prompt rows 1-256 | postprocess | 1 | 0.6 |
| decode only | collect | 46 | 0.5 |
| prompt rows 1-256 | collect | 1 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 237 | 9.9 / 10.0 | 1.2 / 1.4 | 0.6 / 0.7 | 1 / 1 | 599 / 680 | 1 / 1 | 7.96 / 8.61 | 9.3 / 10.0 | 0.0 / 1.3 (115) |
| prompt rows 1-256 | 15 | 40.2 / 43.2 | 40.0 / 43.1 | 5.4 / 6.1 | 591 / 609 | 32 / 46 | 8 / 17 | 0.01 / 0.05 | 13.7 / 21.8 | 26.6 / 40.1 (445) |
| no launch | 16 | 9.2 / 9.8 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 8.93 / 8.97 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 7.87 | | collect: cudaEventSynchronize | 4.970 | | gemm_w4g32_kernel | 2.544 |
| spec_replay | 1.13 | |  |  | | _gemv_kernel | 0.905 |
| postprocess | 0.04 | |  |  | | gemm_w4a16_tiled_kernel | 0.823 |
| schedule | 0.02 | |  |  | | _gdn_verify_split_kernel | 0.761 |
|  |  | |  |  | | _gdn_commit_split_kernel | 0.430 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.130 |
|  |  | |  |  | | _paged_block_split_kernel | 0.118 |
|  |  | |  |  | | _dense_gemm_kernel | 0.092 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 37.59 | | collect: cudaEventSynchronize | 0.010 | | gemm_w4g32_kernel | 6.593 |
| observe | 1.43 | | launch: cudaHostAlloc | 0.003 | | gdn_rule_kernel | 1.427 |
| prepare | 0.42 | |  |  | | _gemv_kernel | 0.916 |
| schedule | 0.38 | |  |  | | gemm_w4a16_tiled_kernel | 0.231 |
| sample | 0.30 | |  |  | | _gdn_prefill_inputs_kernel | 0.202 |
| collect | 0.05 | |  |  | | index_elementwise_kernel | 0.201 |
| postprocess | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.193 |
|  |  | |  |  | | indexSelectSmallIndex | 0.175 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 9.07 | | collect: cudaEventSynchronize | 5.636 | |  |  |
| postprocess | 0.15 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 161 | 1268.2 | 9.69 |
| cudaGraphLaunch | 151 | 96.4 | 0.86 |
| cudaLaunchKernel | 3270 | 31.2 | 0.42 |
| cuLaunchKernelEx | 2250 | 20.9 | 0.08 |
| cudaMemcpyAsync | 975 | 10.0 | 0.05 |
| cuLaunchKernel | 240 | 2.4 | 0.04 |
| cudaLaunchKernelExC | 240 | 1.8 | 0.02 |
| cudaStreamIsCapturing | 1181 | 1.2 | 0.02 |
| cuKernelGetName | 3270 | 0.8 | 0.01 |
| cudaEventRecordWithFlags | 206 | 0.8 | 0.01 |
| cudaEventQuery | 45 | 0.3 | 0.01 |
| cuKernelGetFunction | 240 | 0.3 | 0.02 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_q4c | 295.4 | - | 0.06 | 3.13 | 33.8 | 2.86 | 1919 | Q16:8 Q10:535 Q6:1381 |
| alpaca_c1 | nano_q4d | 320.3 | - | 0.06 | 2.99 | 33.5 | 2.95 | 1862 | Q16:30 Q10:1806 Q6:31 |
| alpaca_c16 | nano_q4c | 1942.8 | - | 0.06 | 7.15 | 75.0 | 2.50 | 5007 | Q16:1 Q10:8 Q6:92 Q4:2251 Q3:2694 Q1:214 |
| alpaca_c16 | nano_q4d | 1905.0 | - | 0.07 | 7.30 | 77.5 | 2.47 | 5052 | Q10:3 Q6:97 Q4:1972 Q3:3019 Q1:266 |
| alpaca_c16 | nano_q4d128 | 1932.3 | - | 0.06 | 7.25 | 72.8 | 2.48 | 5061 | Q10:21 Q6:207 Q4:1638 Q3:3235 Q1:215 |
| alpaca_c4 | nano_q4c | 921.6 | - | 0.06 | 3.91 | 60.0 | 2.80 | 1848 | Q10:20 Q6:1374 Q4:474 Q1:10 |
| alpaca_c4 | nano_q4d | 923.7 | - | 0.06 | 3.93 | 62.5 | 2.81 | 1853 | Q10:47 Q6:1366 Q4:456 Q1:14 |
| alpaca_c64 | nano_q4c | 3512.7 | - | 0.08 | 16.87 | 111.1 | 1.98 | 24013 | Q10:3 Q6:24 Q4:394 Q3:8878 Q2:14782 Q1:6404 |
| alpaca_c64 | nano_q4d | 3360.6 | - | 13.21 | 17.83 | 110.6 | 1.79 | 22059 | Q6:4 Q4:31 Q3:580 Q2:21498 Q1:14657 |
| alpaca_c64 | nano_q4d128 | 3433.9 | - | 13.98 | 17.41 | 112.3 | 1.80 | 16444 | Q10:7 Q6:24 Q4:221 Q3:237 Q2:16004 Q1:24539 |
| gsm8k_c1 | nano_q4c | 525.2 | - | 0.05 | 1.77 | 36.3 | 6.56 | 878 | Q16:886 |
| gsm8k_c1 | nano_q4d | 613.7 | - | 0.05 | 1.48 | 36.2 | 6.52 | 883 | Q16:891 |
| gsm8k_c16 | nano_q4c | 2751.0 | - | 0.05 | 5.01 | 88.4 | 4.78 | 3228 | Q16:35 Q10:46 Q6:3163 Q4:16 Q1:29 |
| gsm8k_c16 | nano_q4d | 2733.1 | - | 0.06 | 5.08 | 94.3 | 4.69 | 3293 | Q16:26 Q10:45 Q6:3255 Q1:39 |
| gsm8k_c16 | nano_q4d128 | 2782.2 | - | 0.06 | 4.90 | 93.6 | 4.71 | 3278 | Q16:16 Q10:89 Q6:3205 Q1:26 |
| gsm8k_think_c1 | nano_q4c | 549.3 | - | 0.05 | 1.62 | 35.8 | 6.71 | 924 | Q16:827 Q10:77 Q6:20 |
| gsm8k_think_c1 | nano_q4d | 637.8 | - | 0.05 | 1.43 | 35.6 | 6.76 | 922 | Q16:900 Q10:19 Q6:3 |
| gsm8k_think_c16 | nano_q4c | 2831.4 | - | 0.05 | 4.84 | 88.1 | 4.75 | 3462 | Q16:31 Q10:54 Q6:3401 Q1:30 |
| gsm8k_think_c16 | nano_q4d | 2800.3 | - | 0.05 | 4.92 | 91.1 | 4.66 | 3531 | Q16:21 Q10:50 Q6:3490 Q1:25 |
| gsm8k_think_c16 | nano_q4d128 | 2782.9 | - | 0.05 | 4.92 | 89.5 | 4.61 | 3567 | Q16:17 Q10:63 Q6:3373 Q4:32 Q3:112 Q1:28 |
| humaneval_c1 | nano_q4c | 752.3 | - | 0.05 | 0.99 | 42.0 | 10.83 | 369 | Q16:303 Q10:87 |
| humaneval_c1 | nano_q4d | 879.3 | - | 0.05 | 0.82 | 40.5 | 10.99 | 365 | Q16:319 Q10:67 |
| humaneval_c1 | nano_q4dn | 811.8 | - | 0.05 | 0.83 | 48.4 | 11.15 | 360 | Q16:381 |
| humaneval_c16 | nano_q4c | 2888.8 | - | 0.05 | 3.99 | 174.9 | 11.11 | 1213 | Q16:1245 Q1:30 |
| humaneval_c16 | nano_q4d | 2739.2 | - | 0.05 | 4.34 | 175.0 | 10.83 | 1231 | Q16:1251 Q6:13 Q1:24 |
| humaneval_c16 | nano_q4d128 | 2733.8 | - | 0.05 | 4.91 | 113.8 | 5.37 | 2467 | Q10:44 Q6:2358 Q4:64 Q3:45 Q1:30 |
| humaneval_c4 | nano_q4c | 1656.5 | - | 0.05 | 1.56 | 75.4 | 10.77 | 396 | Q16:410 Q1:3 |
| humaneval_c4 | nano_q4d | 1738.5 | - | 0.05 | 1.52 | 74.4 | 10.70 | 398 | Q16:418 Q1:5 |
| humaneval_c64 | nano_q4c | 4545.5 | - | 0.05 | 11.47 | 228.7 | 5.55 | 6075 | Q16:63 Q10:180 Q6:5898 Q1:183 |
| humaneval_c64 | nano_q4d | 4086.7 | - | 0.05 | 12.94 | 224.9 | 5.63 | 5945 | Q16:60 Q10:367 Q6:5586 Q1:343 |
| humaneval_c64 | nano_q4d128 | 3923.1 | - | 0.05 | 13.39 | 288.6 | 5.53 | 6055 | Q16:7 Q10:183 Q6:5927 Q1:252 |
| long_c1 | nano_q4c | 208.5 | - | 0.08 | 3.67 | 119.9 | 2.60 | 1143 | Q16:158 Q10:430 Q6:579 Q1:4 |
| long_c1 | nano_q4d | 223.4 | - | 0.07 | 3.50 | 118.9 | 2.64 | 1136 | Q16:428 Q10:635 Q6:97 |
| long_c16 | nano_q4c | 743.5 | - | 0.07 | 18.20 | 252.8 | 2.13 | 3524 | Q6:12 Q4:76 Q3:3472 Q1:181 |
| long_c16 | nano_q4d | 743.8 | - | 0.06 | 18.61 | 269.2 | 2.11 | 3577 | Q6:27 Q4:107 Q3:3479 Q1:174 |
| long_c16 | nano_q4d128 | 750.3 | - | 0.06 | 18.68 | 255.8 | 2.13 | 3547 | Q10:21 Q6:129 Q4:88 Q3:3352 Q1:245 |
| warmup | nano_q4c | 449.8 | - | 0.05 | 4.96 | 62.5 | - | - | - |
| warmup | nano_q4d | 494.0 | 1.10x | 0.08 | 4.97 | 62.1 | - | - | - |
| warmup | nano_q4d128 | 498.3 | 1.11x | 0.05 | 4.94 | 61.1 | - | - | - |
| warmup | nano_q4dn | 431.8 | 0.96x | 0.06 | 5.22 | 71.4 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4c_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4c_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4c_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4c_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4c_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4c_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4c_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4c_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4c_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4c_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4c_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4c_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4c_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4c_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4c_spec | 179669 | 17360 | 9.7% | 193 | 908 | 722 | 186 / 186 |
| nano_q4d128_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 80 / 186 |
| nano_q4d128_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 150 | 186 / 186 |
| nano_q4d128_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4d128_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4d128_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 186 / 186 |
| nano_q4d128_humaneval_c64 | 26896 | 10528 | 39.1% | 83 | 104 | 104 | 186 / 186 |
| nano_q4d128_long_c16 | 80870 | 656 | 0.8% | 41 | 130 | 130 | 186 / 186 |
| nano_q4d128_spechi | 135491 | 11184 | 8.3% | 124 | 763 | 577 | 186 / 186 |
| nano_q4d_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 186 |
| nano_q4d_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 186 |
| nano_q4d_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 186 |
| nano_q4d_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 198 | 186 / 186 |
| nano_q4d_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4d_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4d_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 186 / 186 |
| nano_q4d_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 186 / 186 |
| nano_q4d_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 66 | 66 | 186 / 186 |
| nano_q4d_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 186 / 186 |
| nano_q4d_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 186 / 186 |
| nano_q4d_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 186 / 186 |
| nano_q4d_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 186 / 186 |
| nano_q4d_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 186 / 186 |
| nano_q4d_spec | 179669 | 17360 | 9.7% | 193 | 909 | 723 | 186 / 186 |
| nano_q4dn_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 41 / 186 |
| nano_q4dn_spec1hum | 3433 | 240 | 7.0% | 15 | 41 | 0 | 41 / 186 |

## What each server logged

### nano_q4c

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 69.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 49.0 s
```

### nano_q4d128

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4d

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10522 blocks (168352 tokens, 8.99 GiB); 11.65 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 18.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.4 s
```

### nano_q4dn

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 186 state checkpoints, 8.92 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 10508 blocks (168128 tokens, 8.98 GiB); 11.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 11.12, allocated 11.07), activation peak 1.17 GiB for 1536 tokens (allocated before: 11.06 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 5.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.1 s
```


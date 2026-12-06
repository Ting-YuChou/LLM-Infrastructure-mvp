# Run s12-20261123-042115-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 109 |
| download_bf16 | 0 | 113 |
| install_venv | 0 | 113 |
| install_sglang | 0 | 123 |
| nano_deps | 0 | 12 |
| serve | 0 | 518 |
| environment | 0 | 20 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | w2b | True | 612.4 | 174.50 | 5265.53 | 9.19 | 184.46 | 17.41 | 2600.13 |
| nano_w4a_nsys | w2b | True | 523.6 | 178.16 | 5196.29 | 9.22 | 184.91 | 19.27 | 2701.58 |
| nano_w4a_mbt8192_nsys | w2b | True | 560.0 | 276.87 | 4932.69 | 9.18 | 388.07 | 15.66 | 2513.59 |

## nano's step trace: nano_w4a_mbt8192_nsys (1 sessions, one per workload)

### Session 0

Session: 43.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1458 | 20.34 | 46% | 13.9 | 1.1 / 2.1 | 0 | 15.9 |
| prompt rows 1-256 | 41 | 3.07 | 7% | 75.0 | 54.0 / 63.9 | 10,496 | 10.9 |
| 257-896 | 21 | 1.31 | 3% | 62.2 | 52.2 / 55.8 | 11,777 | 11.8 |
| 897-2,048 | 7 | 0.55 | 1% | 78.5 | 60.0 / 63.2 | 7,684 | 9.3 |
| past 2,048 | 39 | 18.55 | 42% | 475.6 | 382.5 / 614.7 | 232,193 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 141 | 25.7 / 25.6 / 27.9 | 75.8 / 30.9 / 262.8 | 28.5 / 3.6 / 6.2 | 1.0 | 256.9 / 128.6 / 582.3 | 8.4 / 3.1 / 9.0 | 395.3 / 203.2 / 904.4 |
| miss | 51 | 32.4 / 25.9 / 28.1 | 242.5 / 288.6 / 523.9 | 342.9 / 2.5 / 1740.8 | 1.3 | 1054.9 / 1040.3 / 1822.8 | 5.4 / 3.1 / 5.9 | 1678.0 / 1651.5 / 3059.7 |

## nano's step trace: nano_w4a_nsys (1 sessions, one per workload)

### Session 0

Session: 46.88 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1399 | 26.31 | 56% | 18.8 | 1.1 / 2.2 | 0 | 15.7 |
| prompt rows 1-256 | 40 | 0.22 | 0% | 5.4 | 45.0 / 47.5 | 9,996 | 14.3 |
| 257-896 | 45 | 1.47 | 3% | 32.8 | 51.4 / 142.3 | 23,411 | 13.5 |
| 897-2,048 | 111 | 18.88 | 40% | 170.1 | 131.6 / 142.0 | 217,479 | 11.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 25.8 / 25.8 / 28.5 | 28.0 / 19.7 / 80.6 | 74.8 / 2.9 / 6.8 | 1.0 | 113.9 / 65.8 / 294.7 | 10.2 / 2.3 / 43.0 | 252.6 / 132.4 / 468.4 |
| miss | 48 | 26.4 / 26.9 / 27.6 | 89.3 / 97.7 / 154.1 | 544.3 / 0.2 / 2687.4 | 3.0 | 628.6 / 659.5 / 727.0 | 2.2 / 1.9 / 3.2 | 1290.8 / 857.9 / 3488.8 |

## nano's step trace: nano_w4a (1 sessions, one per workload)

### Session 0

Session: 40.02 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1397 | 19.01 | 48% | 13.6 | 0.7 / 1.9 | 0 | 15.7 |
| prompt rows 1-256 | 45 | 0.39 | 1% | 8.7 | 37.5 / 41.5 | 11,276 | 14.4 |
| 257-896 | 41 | 1.60 | 4% | 39.0 | 40.9 / 139.8 | 21,587 | 13.6 |
| 897-2,048 | 112 | 19.01 | 48% | 169.8 | 131.7 / 140.7 | 218,023 | 11.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 29.8 / 30.5 / 33.1 | 31.2 / 2.8 / 114.2 | 81.8 / 2.6 / 6.0 | 1.0 | 111.2 / 65.4 / 294.2 | 7.7 / 3.0 / 26.3 | 261.7 / 133.0 / 471.1 |
| miss | 48 | 31.3 / 31.5 / 33.5 | 90.4 / 91.8 / 145.8 | 564.1 / 0.3 / 2869.1 | 3.0 | 629.1 / 657.2 / 724.3 | 2.4 / 1.9 / 4.3 | 1317.3 / 833.5 / 3626.2 |

## nsys: GPU idle and host launches: nano_w4a_mbt8192_nsys.sqlite 
Window: steps 290-869 (580), 11367.1 ms; GPU busy 10735.9 ms (94.4%), idle 631.2 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 78936 | 61.6 |
| 20-100 us | 1912 | 100.0 |
| 0.1-1 ms | 498 | 103.1 |
| 1-10 ms | 52 | 176.9 |
| >= 10 ms | 6 | 189.6 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 2254 | 250.2 |
| prompt rows 1-256 | between steps | 9 | 98.3 |
| 897-2,048 | between steps | 2 | 66.4 |
| past 2,048 | between steps | 2 | 53.1 |
| - | gaps < 10 us (kernel to kernel) | 78155 | 51.8 |
| prompt rows 1-256 | prepare | 63 | 16.6 |
| 257-896 | schedule | 20 | 15.2 |
| prompt rows 1-256 | schedule | 18 | 13.8 |
| past 2,048 | prepare | 14 | 11.5 |
| 257-896 | between steps | 3 | 9.1 |
| 257-896 | prepare | 35 | 7.9 |
| 257-896 | forward | 114 | 6.6 |
| decode only | collect | 557 | 6.5 |
| 897-2,048 | schedule | 15 | 6.1 |
| 897-2,048 | prepare | 14 | 5.0 |
| past 2,048 | schedule | 7 | 3.9 |
| past 2,048 | forward | 62 | 3.6 |
| 897-2,048 | forward | 36 | 2.3 |
| prompt rows 1-256 | in a step, no phase | 8 | 1.2 |
| 257-896 | in a step, no phase | 5 | 0.9 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 544 | 7.9 / 9.0 | 1.3 / 2.5 | 0.4 / 0.4 | 2 / 2 | 351 / 385 | 1 / 1 | 6.37 / 6.53 | 9.2 / 9.3 | 0.0 / 0.0 (1) |
| prompt rows 1-256 | 17 | 63.1 / 308.3 | 61.5 / 168.8 | 5.8 / 100.3 | 636 / 636 | 36 / 3293 | 11 / 137 | 0.01 / 135.92 | 37.1 / 37.2 | 17.6 / 32.5 (303) |
| 257-896 | 6 | 60.9 / 518.7 | 59.0 / 516.9 | 6.6 / 451.9 | 782 / 800 | 50 / 183724 | 9 / 286 | 0.01 / 0.11 | 61.6 / 83.1 | 7.2 / 8.6 (40) |
| 897-2,048 | 3 | 69.7 / 69.9 | 68.8 / 69.7 | 6.5 / 7.9 | 746 / 858 | 36 / 50 | 11 / 21 | 0.01 / 0.11 | 111.0 / 148.8 | 8.1 / 9.5 (19) |
| past 2,048 | 10 | 92.2 / 613.2 | 92.0 / 612.8 | 8.5 / 524.6 | 1006 / 1024 | 37 / 5944 | 20 / 420 | 0.01 / 1.32 | 405.6 / 614.7 | 1.1 / 12.9 (30) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.49 | | collect: cudaEventSynchronize | 8.450 | | gemm_w4g32_kernel | 4.376 |
| replay | 1.06 | |  |  | | _paged_decode_split_kernel | 1.665 |
| sample | 0.26 | |  |  | | _gemv_kernel | 1.420 |
| postprocess | 0.08 | |  |  | | _gdn_decode_kernel | 1.206 |
| schedule | 0.07 | |  |  | | _add_scaled_rms_norm_kernel | 0.206 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.031 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 71.36 | | collect: cudaEventSynchronize | 17.860 | | gemm_w4g32_kernel | 22.755 |
| collect | 17.91 | | launch: cudaHostAlloc | 0.009 | | gdn_rule_kernel | 4.425 |
| schedule | 2.80 | |  |  | | _paged_prefill_kernel | 3.131 |
| postprocess | 2.06 | |  |  | | _gemv_kernel | 1.421 |
| prepare | 1.83 | |  |  | | _paged_decode_split_kernel | 1.316 |
| sample | 0.33 | |  |  | | _gdn_decode_kernel | 0.859 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.606 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.414 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 128.25 | | launch: cudaHostAlloc | 0.015 | | gemm_w4g32_kernel | 43.716 |
| schedule | 4.27 | | collect: cudaEventSynchronize | 0.011 | | gdn_rule_kernel | 7.190 |
| prepare | 1.67 | |  |  | | _paged_prefill_kernel | 5.316 |
| postprocess | 1.66 | |  |  | | _gemv_kernel | 1.425 |
| sample | 0.33 | |  |  | | _paged_decode_split_kernel | 1.334 |
| collect | 0.05 | |  |  | | _gdn_prefill_inputs_kernel | 1.065 |
|  |  | |  |  | | _gdn_decode_kernel | 0.888 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.818 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 59.57 | | launch: cudaHostAlloc | 0.033 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 70.516 |
| schedule | 5.67 | | collect: cudaEventSynchronize | 0.015 | | dequantize_w4g32_kernel | 14.311 |
| prepare | 2.42 | |  |  | | _paged_prefill_kernel | 9.336 |
| postprocess | 0.81 | |  |  | | gdn_rule_kernel | 8.541 |
| sample | 0.36 | |  |  | | _gdn_prefill_rule_kernel | 8.282 |
| collect | 0.05 | |  |  | | _gdn_prefill_inputs_kernel | 2.127 |
|  |  | |  |  | | _silu_and_mul_kernel | 1.848 |
|  |  | |  |  | | _gemv_kernel | 1.428 |

**past 2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 203.03 | | collect: cudaEventSynchronize | 0.271 | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 204.873 |
| prepare | 6.32 | | launch: cudaHostAlloc | 0.005 | | gdn_rule_kernel | 65.656 |
| schedule | 2.79 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 62.623 |
| postprocess | 1.48 | |  |  | | _gdn_prefill_rule_kernel | 28.679 |
| sample | 0.63 | |  |  | | _paged_prefill_kernel | 20.637 |
| collect | 0.31 | |  |  | | dequantize_w4g32_kernel | 14.299 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 8.762 |
|  |  | |  |  | | _silu_and_mul_kernel | 8.730 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 4903.0 | 400.16 |
| cudaLaunchKernel | 17598 | 1248.9 | 5.94 |
| cuLaunchKernelEx | 9672 | 1035.0 | 183.72 |
| cudaGraphLaunch | 544 | 197.8 | 1.87 |
| cudaMemcpyAsync | 3657 | 79.7 | 4.02 |
| cudaLaunchKernelExC | 552 | 32.1 | 2.07 |
| cuLaunchKernel | 528 | 8.7 | 3.38 |
| cudaStreamIsCapturing | 3294 | 4.4 | 0.02 |
| cuKernelGetName | 17598 | 3.8 | 0.01 |
| cudaEventRecordWithFlags | 813 | 3.1 | 0.02 |
| cudaEventQuery | 328 | 2.2 | 0.03 |
| cuKernelGetFunction | 528 | 0.7 | 0.02 |
| cudaMemsetAsync | 64 | 0.7 | 0.05 |
| cudaHostAlloc | 9 | 0.4 | 0.08 |
| cudaEventCreateWithFlags | 3 | 0.0 | 0.00 |

## nsys: GPU idle and host launches: nano_w4a_nsys.sqlite 
Window: steps 313-892 (580), 12411.6 ms; GPU busy 10961.2 ms (88.3%), idle 1450.4 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 97649 | 80.4 |
| 20-100 us | 2663 | 136.1 |
| 0.1-1 ms | 473 | 114.7 |
| 1-10 ms | 28 | 85.1 |
| >= 10 ms | 32 | 1034.1 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| 257-896 | between steps | 12 | 484.8 |
| 897-2,048 | between steps | 10 | 320.0 |
| prompt rows 1-256 | between steps | 17 | 251.0 |
| prompt rows 1-256 | forward | 2618 | 142.2 |
| - | gaps < 10 us (kernel to kernel) | 96903 | 70.8 |
| decode only | replay | 43 | 36.3 |
| decode only | between steps | 14 | 21.5 |
| prompt rows 1-256 | prepare | 105 | 21.4 |
| 257-896 | prepare | 77 | 19.0 |
| 897-2,048 | forward | 132 | 18.9 |
| 257-896 | forward | 241 | 16.0 |
| 897-2,048 | prepare | 56 | 15.8 |
| 257-896 | schedule | 33 | 13.4 |
| decode only | collect | 507 | 5.9 |
| prompt rows 1-256 | schedule | 16 | 5.0 |
| prompt rows 1-256 | in a step, no phase | 15 | 2.2 |
| 257-896 | in a step, no phase | 12 | 1.9 |
| 897-2,048 | in a step, no phase | 12 | 1.7 |
| 897-2,048 | schedule | 5 | 1.4 |
| decode only | schedule | 1 | 1.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 519 | 7.9 / 9.0 | 1.3 / 2.6 | 0.4 / 0.5 | 2 / 2 | 353 / 468 | 1 / 1 | 6.36 / 6.53 | 9.2 / 9.3 | 0.0 / 0.0 (37) |
| prompt rows 1-256 | 17 | 50.5 / 52.0 | 48.6 / 50.6 | 5.8 / 5.9 | 636 / 636 | 28 / 40 | 8 / 11 | 0.01 / 0.01 | 37.7 / 37.9 | 12.3 / 14.4 (200) |
| 257-896 | 18 | 57.9 / 185.2 | 56.8 / 144.3 | 7.1 / 93.8 | 782 / 838 | 40 / 1533 | 13 / 214 | 0.01 / 69.50 | 61.9 / 70.5 | 6.3 / 7.0 (80) |
| 897-2,048 | 26 | 128.3 / 183.1 | 80.7 / 138.7 | 27.9 / 82.1 | 748 / 766 | 1501 / 1518 | 58 / 199 | 43.36 / 47.81 | 177.9 / 184.4 | 0.7 / 6.3 (68) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 7.41 | | collect: cudaEventSynchronize | 7.372 | | gemm_w4g32_kernel | 4.376 |
| replay | 1.08 | |  |  | | _paged_decode_split_kernel | 1.662 |
| sample | 0.28 | |  |  | | _gemv_kernel | 1.420 |
| postprocess | 0.12 | |  |  | | _gdn_decode_kernel | 1.203 |
| schedule | 0.08 | |  |  | | _add_scaled_rms_norm_kernel | 0.206 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.030 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 45.00 | | collect: cudaEventSynchronize | 0.011 | | gemm_w4g32_kernel | 22.721 |
| schedule | 1.74 | |  |  | | gdn_rule_kernel | 4.420 |
| prepare | 1.46 | |  |  | | _paged_prefill_kernel | 3.132 |
| postprocess | 1.22 | |  |  | | _paged_decode_split_kernel | 1.573 |
| sample | 0.33 | |  |  | | _gemv_kernel | 1.428 |
| collect | 0.05 | |  |  | | _gdn_decode_kernel | 1.142 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.602 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.415 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 76.48 | | collect: cudaEventSynchronize | 16.372 | | gemm_w4g32_kernel | 40.030 |
| collect | 16.42 | |  |  | | gdn_rule_kernel | 7.263 |
| schedule | 2.47 | |  |  | | _paged_prefill_kernel | 5.165 |
| prepare | 1.76 | |  |  | | _paged_decode_split_kernel | 1.535 |
| postprocess | 0.92 | |  |  | | _gemv_kernel | 1.429 |
| sample | 0.38 | |  |  | | _gdn_decode_kernel | 1.090 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.969 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.717 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 80.94 | | collect: cudaEventSynchronize | 27.745 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 80.664 |
| collect | 27.80 | | launch: cudaHostAlloc | 0.002 | | gdn_rule_kernel | 29.536 |
| prepare | 3.46 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 20.822 |
| schedule | 0.58 | |  |  | | dequantize_w4g32_kernel | 14.312 |
| postprocess | 0.56 | |  |  | | _paged_prefill_kernel | 8.249 |
| sample | 0.37 | |  |  | | _gdn_prefill_inputs_kernel | 3.310 |
|  |  | |  |  | | _silu_and_mul_kernel | 3.151 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 2.359 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 4842.1 | 118.13 |
| cudaLaunchKernel | 27009 | 1048.8 | 1.53 |
| cuLaunchKernelEx | 15810 | 495.4 | 1.49 |
| cudaGraphLaunch | 519 | 194.8 | 0.88 |
| cudaMemcpyAsync | 4644 | 103.5 | 0.70 |
| cudaMemsetAsync | 800 | 30.2 | 1.40 |
| cudaLaunchKernelExC | 840 | 19.7 | 1.53 |
| cuLaunchKernel | 792 | 9.8 | 0.24 |
| cuKernelGetName | 27009 | 5.7 | 0.02 |
| cudaStreamIsCapturing | 3494 | 4.7 | 0.02 |
| cudaEventRecordWithFlags | 938 | 3.5 | 0.02 |
| cudaEventQuery | 475 | 3.4 | 0.04 |
| cuKernelGetFunction | 792 | 0.9 | 0.02 |
| cudaHostAlloc | 2 | 0.1 | 0.04 |
| cudaEventCreateWithFlags | 2 | 0.0 | 0.02 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mbt8192_nsys_w2b | 835590 | 573440 | 68.6% | 141 | 390 | 156 | 234 / 234 |
| nano_w4a_nsys_w2b | 835590 | 584704 | 70.0% | 144 | 389 | 148 | 241 / 241 |
| nano_w4a_w2b | 835590 | 584704 | 70.0% | 144 | 389 | 148 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mbt8192_nsys

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 234 state checkpoints, 11.23 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23032 blocks (368512 tokens, 11.25 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_nsys

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23731 blocks (379696 tokens, 11.59 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```


## GPU idle and host launches: nano_w4a_mbt8192_nsys.sqlite 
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

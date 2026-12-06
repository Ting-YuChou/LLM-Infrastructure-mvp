## GPU idle and host launches: nano_w4a_mp_nsys.sqlite 
Window: steps 314-893 (580), 11031.4 ms; GPU busy 10844.5 ms (98.3%), idle 186.9 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 94534 | 76.0 |
| 20-100 us | 1408 | 72.5 |
| 0.1-1 ms | 140 | 26.9 |
| 1-10 ms | 5 | 11.4 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 1549 | 79.7 |
| - | gaps < 10 us (kernel to kernel) | 93793 | 66.9 |
| 897-2,048 | forward | 35 | 7.0 |
| 897-2,048 | prepare | 15 | 6.8 |
| prompt rows 1-256 | prepare | 35 | 6.2 |
| decode only | collect | 536 | 6.2 |
| 257-896 | forward | 44 | 2.8 |
| 257-896 | schedule | 8 | 2.8 |
| 897-2,048 | schedule | 6 | 2.7 |
| 257-896 | prepare | 15 | 2.7 |
| prompt rows 1-256 | schedule | 11 | 1.7 |
| prompt rows 1-256 | in a step, no phase | 4 | 0.5 |
| 897-2,048 | in a step, no phase | 6 | 0.4 |
| 257-896 | in a step, no phase | 3 | 0.2 |
| 897-2,048 | collect | 11 | 0.1 |
| 257-896 | collect | 4 | 0.0 |
| decode only | sample | 2 | 0.0 |
| 257-896 | postprocess | 2 | 0.0 |
| decode only | forward | 2 | 0.0 |
| prompt rows 1-256 | collect | 1 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 530 | 9.2 / 9.3 | 1.2 / 1.2 | 0.3 / 0.4 | 2 / 2 | 331 / 367 | 1 / 1 | 7.82 / 7.90 | 9.2 / 9.3 | 0.0 / 0.0 (1) |
| prompt rows 1-256 | 14 | 47.7 / 48.8 | 47.4 / 48.7 | 5.8 / 5.9 | 636 / 636 | 36 / 47 | 8 / 11 | 0.01 / 0.01 | 37.1 / 37.3 | 8.6 / 10.8 (98) |
| 257-896 | 9 | 121.9 / 188.8 | 87.5 / 146.3 | 40.0 / 94.6 | 800 / 838 | 1031 / 1562 | 114 / 224 | 32.96 / 70.25 | 81.8 / 104.3 | 0.8 / 6.3 (15) |
| 897-2,048 | 27 | 175.8 / 186.6 | 131.7 / 154.8 | 77.4 / 94.9 | 748 / 840 | 1520 / 1535 | 159 / 221 | 42.73 / 48.86 | 180.1 / 185.0 | 0.8 / 0.9 (34) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.61 | | collect: cudaEventSynchronize | 8.572 | | gemm_w4g32_kernel | 4.379 |
| replay | 0.78 | |  |  | | _paged_decode_split_kernel | 1.642 |
| sample | 0.25 | |  |  | | _gemv_kernel | 1.419 |
| postprocess | 0.16 | |  |  | | _gdn_decode_kernel | 1.192 |
| schedule | 0.07 | |  |  | | _add_scaled_rms_norm_kernel | 0.206 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.030 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 43.97 | | collect: cudaEventSynchronize | 0.009 | | gemm_w4g32_kernel | 22.715 |
| schedule | 1.44 | |  |  | | gdn_rule_kernel | 4.420 |
| prepare | 1.32 | |  |  | | _paged_prefill_kernel | 3.141 |
| postprocess | 0.35 | |  |  | | _gemv_kernel | 1.419 |
| sample | 0.28 | |  |  | | _paged_decode_split_kernel | 1.314 |
| collect | 0.04 | |  |  | | _gdn_decode_kernel | 0.893 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.611 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.412 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 89.20 | | collect: cudaEventSynchronize | 25.485 | | gemm_w4g32_kernel | 43.143 |
| collect | 25.53 | | launch: cudaHostAlloc | 0.013 | | gdn_rule_kernel | 7.541 |
| schedule | 2.47 | |  |  | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 6.194 |
| prepare | 1.85 | |  |  | | _paged_prefill_kernel | 5.751 |
| sample | 0.40 | |  |  | | dequantize_w4g32_kernel | 1.589 |
| postprocess | 0.25 | |  |  | | _gemv_kernel | 1.428 |
|  |  | |  |  | | _paged_decode_split_kernel | 1.424 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 1.369 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 105.53 | | collect: cudaEventSynchronize | 32.755 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 83.270 |
| collect | 32.80 | | launch: cudaHostAlloc | 0.005 | | gdn_rule_kernel | 28.899 |
| prepare | 3.07 | |  |  | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 21.991 |
| schedule | 1.13 | |  |  | | dequantize_w4g32_kernel | 14.339 |
| postprocess | 0.68 | |  |  | | _paged_prefill_kernel | 9.027 |
| sample | 0.38 | |  |  | | _gdn_prefill_inputs_kernel | 3.455 |
|  |  | |  |  | | _silu_and_mul_kernel | 3.274 |
|  |  | |  |  | | _gdn_prefill_rule_kernel | 2.864 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 5657.3 | 119.02 |
| cudaLaunchKernel | 22648 | 1399.5 | 1.76 |
| cuLaunchKernelEx | 13164 | 643.0 | 1.69 |
| cudaGraphLaunch | 530 | 181.0 | 0.74 |
| cudaMemcpyAsync | 4395 | 124.7 | 1.52 |
| cudaMemsetAsync | 864 | 71.9 | 1.51 |
| cudaLaunchKernelExC | 528 | 10.8 | 1.53 |
| cuLaunchKernel | 432 | 10.5 | 1.47 |
| cuKernelGetName | 22648 | 5.0 | 0.03 |
| cudaStreamIsCapturing | 3406 | 4.0 | 0.02 |
| cudaEventRecordWithFlags | 883 | 2.9 | 0.03 |
| cudaEventQuery | 507 | 2.7 | 0.04 |
| cuKernelGetFunction | 432 | 0.5 | 0.03 |
| cudaHostAlloc | 7 | 0.2 | 0.06 |
| cudaEventCreateWithFlags | 5 | 0.0 | 0.00 |

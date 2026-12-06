## GPU idle and host launches: nano_w4a_nsys.sqlite 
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

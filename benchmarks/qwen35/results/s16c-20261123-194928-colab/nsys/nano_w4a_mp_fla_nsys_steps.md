## GPU idle and host launches: nano_w4a_mp_fla_nsys.sqlite 
Window: steps 314-893 (580), 10752.2 ms; GPU busy 10214.3 ms (95.0%), idle 537.9 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 102545 | 86.7 |
| 20-100 us | 5333 | 315.0 |
| 0.1-1 ms | 765 | 121.0 |
| 1-10 ms | 7 | 15.1 |
| >= 10 ms | 0 | 0.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| prompt rows 1-256 | forward | 5022 | 341.1 |
| - | gaps < 10 us (kernel to kernel) | 101797 | 77.2 |
| 257-896 | forward | 1078 | 65.8 |
| 897-2,048 | prepare | 21 | 8.9 |
| 257-896 | prepare | 35 | 8.2 |
| 257-896 | schedule | 19 | 6.1 |
| decode only | collect | 497 | 5.8 |
| 897-2,048 | forward | 109 | 5.7 |
| prompt rows 1-256 | prepare | 28 | 5.1 |
| decode only | postprocess | 2 | 3.9 |
| 897-2,048 | between steps | 1 | 3.0 |
| 897-2,048 | schedule | 7 | 2.9 |
| prompt rows 1-256 | schedule | 9 | 1.5 |
| decode only | replay | 4 | 0.8 |
| 257-896 | in a step, no phase | 5 | 0.8 |
| 897-2,048 | in a step, no phase | 3 | 0.5 |
| prompt rows 1-256 | in a step, no phase | 4 | 0.5 |
| 257-896 | collect | 3 | 0.0 |
| 897-2,048 | collect | 2 | 0.0 |
| decode only | forward | 2 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 529 | 9.2 / 9.3 | 1.2 / 1.3 | 0.4 / 0.4 | 2 / 2 | 342 / 369 | 1 / 1 | 7.80 / 7.90 | 9.2 / 9.3 | 0.0 / 0.0 (3) |
| prompt rows 1-256 | 13 | 69.3 / 71.0 | 68.8 / 69.3 | 7.6 / 7.7 | 828 / 828 | 36 / 58 | 11 / 13 | 0.01 / 0.01 | 35.3 / 35.5 | 27.7 / 34.1 (357) |
| 257-896 | 11 | 75.5 / 158.3 | 75.3 / 158.1 | 8.6 / 79.7 | 974 / 1126 | 47 / 1534 | 14 / 169 | 0.01 / 4.91 | 58.6 / 84.5 | 2.3 / 17.8 (94) |
| 897-2,048 | 27 | 142.6 / 177.7 | 142.3 / 177.4 | 51.9 / 83.4 | 1036 / 1224 | 1047 / 1530 | 125 / 188 | 0.01 / 0.01 | 158.6 / 162.6 | 1.5 / 4.8 (50) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 8.42 | | collect: cudaEventSynchronize | 8.386 | | gemm_w4g32_kernel | 4.386 |
| replay | 0.79 | |  |  | | _paged_decode_split_kernel | 1.640 |
| sample | 0.25 | |  |  | | _gemv_kernel | 1.419 |
| postprocess | 0.14 | |  |  | | _gdn_decode_kernel | 1.186 |
| schedule | 0.07 | |  |  | | _add_scaled_rms_norm_kernel | 0.211 |
|  |  | |  |  | | _dense_gemm_kernel | 0.144 |
|  |  | |  |  | | _silu_and_mul_kernel | 0.081 |
|  |  | |  |  | | _paged_decode_reduce_kernel | 0.030 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 65.55 | | collect: cudaEventSynchronize | 0.011 | | gemm_w4g32_kernel | 22.750 |
| schedule | 1.37 | |  |  | | _paged_prefill_kernel | 3.150 |
| prepare | 1.29 | |  |  | | _gemv_kernel | 1.420 |
| postprocess | 0.70 | |  |  | | _paged_decode_split_kernel | 1.294 |
| sample | 0.30 | |  |  | | _gdn_decode_kernel | 0.895 |
| collect | 0.05 | |  |  | | _fla_solve_tril_kernel | 0.697 |
|  |  | |  |  | | _fla_states_kernel | 0.650 |
|  |  | |  |  | | _gdn_prefill_inputs_kernel | 0.602 |

**257-896**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 98.59 | | collect: cudaEventSynchronize | 1.204 | | gemm_w4g32_kernel | 45.248 |
| schedule | 2.54 | | launch: cudaHostAlloc | 0.006 | | _paged_prefill_kernel | 5.608 |
| prepare | 1.71 | |  |  | | _gemv_kernel | 1.426 |
| collect | 1.24 | |  |  | | _paged_decode_split_kernel | 1.411 |
| postprocess | 0.32 | |  |  | | _gdn_prefill_inputs_kernel | 1.096 |
| sample | 0.32 | |  |  | | _fla_states_kernel | 1.085 |
|  |  | |  |  | | _gdn_decode_kernel | 0.988 |
|  |  | |  |  | | _fla_solve_tril_kernel | 0.890 |

**897-2,048**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 120.33 | | collect: cudaEventSynchronize | 0.010 | | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_sta | 84.774 |
| prepare | 2.97 | | launch: cudaHostAlloc | 0.003 | | ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_sta | 21.287 |
| schedule | 1.31 | |  |  | | dequantize_w4g32_kernel | 14.357 |
| postprocess | 0.74 | |  |  | | _paged_prefill_kernel | 8.950 |
| sample | 0.30 | |  |  | | _gdn_prefill_inputs_kernel | 3.420 |
| collect | 0.05 | |  |  | | _silu_and_mul_kernel | 3.256 |
|  |  | |  |  | | _fla_states_kernel | 2.735 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 2.451 |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 580 | 4450.0 | 127.93 |
| cuLaunchKernelEx | 28638 | 834.6 | 1.53 |
| cudaLaunchKernel | 20457 | 723.0 | 1.59 |
| cudaGraphLaunch | 529 | 184.2 | 0.76 |
| cudaMemcpyAsync | 4398 | 175.9 | 1.51 |
| cudaMemsetAsync | 832 | 141.1 | 1.54 |
| cudaLaunchKernelExC | 576 | 11.0 | 1.38 |
| cuLaunchKernel | 504 | 9.7 | 1.59 |
| cuKernelGetName | 20457 | 4.9 | 0.04 |
| cudaStreamIsCapturing | 3414 | 3.9 | 0.02 |
| cudaEventRecordWithFlags | 888 | 3.0 | 0.02 |
| cudaEventQuery | 499 | 2.6 | 0.02 |
| cuKernelGetFunction | 504 | 0.6 | 0.05 |
| cudaHostAlloc | 4 | 0.1 | 0.04 |
| cudaEventCreateWithFlags | 3 | 0.0 | 0.02 |

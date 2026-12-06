## GPU idle and host launches: nano_df15n.sqlite 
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

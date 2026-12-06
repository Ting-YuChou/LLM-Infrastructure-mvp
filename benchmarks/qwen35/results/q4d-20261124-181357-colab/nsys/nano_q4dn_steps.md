## GPU idle and host launches: nano_q4dn.sqlite 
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

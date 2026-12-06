## GPU idle and host launches: nano_q4hn0.sqlite 
Window: steps 221-484 (264), 3600.8 ms; GPU busy 655.5 ms (18.2%), idle 2945.2 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 24108 | 6.2 |
| 20-100 us | 946 | 47.7 |
| 0.1-1 ms | 125 | 19.4 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2872.0 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 2 | 2872.0 |
| prompt rows 1-256 | forward | 1109 | 61.0 |
| - | gaps < 10 us (kernel to kernel) | 24001 | 4.8 |
| decode only | spec_replay | 12 | 2.2 |
| decode only | between steps | 3 | 1.6 |
| prompt rows 1-256 | schedule | 4 | 1.5 |
| prompt rows 1-256 | prepare | 5 | 0.7 |
| prompt rows 1-256 | postprocess | 1 | 0.5 |
| prompt rows 1-256 | in a step, no phase | 3 | 0.4 |
| decode only | in a step, no phase | 26 | 0.3 |
| decode only | collect | 10 | 0.1 |
| prompt rows 1-256 | sample | 4 | 0.1 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 233 | 8.6 / 8.7 | 1.2 / 1.2 | 0.0 / 0.6 | 0 / 1 | 0 / 596 | 0 / 1 | 0.00 / 7.33 | 0.0 / 8.6 | 1.2 / 1.2 (193) |
| prompt rows 1-256 | 15 | 39.1 / 39.9 | 38.9 / 39.7 | 0.0 / 5.4 | 0 / 609 | 0 / 28 | 0 / 6 | 0.00 / 0.01 | 0.0 / 16.4 | 38.8 / 39.7 (534) |
| no launch | 16 | 8.7 / 8.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 8.35 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.88 | | collect: cudaEventSynchronize | 2.040 | | gemm_w4g32_kernel | 1.168 |
| spec_replay | 1.07 | |  |  | | _gemv_kernel | 0.415 |
| postprocess | 0.04 | |  |  | | gemm_w4a16_tiled_kernel | 0.376 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.117 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.113 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.059 |
|  |  | |  |  | | _paged_block_split_kernel | 0.054 |
|  |  | |  |  | | _dense_gemm_kernel | 0.042 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| forward | 36.39 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.181 |
| observe | 1.43 | | collect: cudaEventSynchronize | 0.002 | | gdn_rule_kernel | 0.465 |
| prepare | 0.40 | |  |  | | _gemv_kernel | 0.275 |
| schedule | 0.36 | |  |  | | index_elementwise_kernel | 0.064 |
| sample | 0.26 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| collect | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| postprocess | 59.22 | | collect: cudaEventSynchronize | 1.568 | |  |  |
| collect | 8.33 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 500.4 | 8.38 |
| cudaGraphLaunch | 68 | 40.2 | 0.68 |
| cudaLaunchKernel | 990 | 8.9 | 0.03 |
| cuLaunchKernelEx | 675 | 5.8 | 0.03 |
| cudaMemcpyAsync | 432 | 4.1 | 0.04 |
| cuLaunchKernel | 72 | 0.7 | 0.03 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.03 |
| cudaStreamIsCapturing | 517 | 0.5 | 0.00 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.00 |
| cuKernelGetName | 990 | 0.2 | 0.00 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

## GPU idle and host launches: nano_q4hn.sqlite 
Window: steps 221-478 (258), 3375.7 ms; GPU busy 604.4 ms (17.9%), idle 2771.3 ms.

| idle gap | gaps | ms |
|---|---|---|
| < 20 us | 25180 | 6.6 |
| 20-100 us | 935 | 48.9 |
| 0.1-1 ms | 181 | 26.3 |
| 1-10 ms | 0 | 0.0 |
| >= 10 ms | 1 | 2689.5 |

Idle time by the step the GPU waited for and the host phase at the gap's middle (gaps of 10 us and more; the shorter ones in one row):

| waited for | host phase | gaps | ms |
|---|---|---|---|
| nothing (window end) | collect | 1 | 2689.5 |
| prompt rows 1-256 | forward | 1115 | 65.8 |
| - | gaps < 10 us (kernel to kernel) | 25074 | 5.2 |
| decode only | spec_replay | 12 | 2.5 |
| prompt rows 1-256 | observe | 27 | 1.9 |
| decode only | between steps | 3 | 1.8 |
| prompt rows 1-256 | in a step, no phase | 7 | 1.8 |
| prompt rows 1-256 | prepare | 6 | 1.2 |
| prompt rows 1-256 | between steps | 1 | 0.5 |
| prompt rows 1-256 | sample | 6 | 0.4 |
| decode only | in a step, no phase | 31 | 0.4 |
| prompt rows 1-256 | schedule | 2 | 0.3 |
| decode only | collect | 11 | 0.1 |
| nothing (window end) | in a step, no phase | 1 | 0.0 |

Per kind of step, p50 / p90 (launch: from the step's start to its collect of the previous step):

| step | count | step ms | host launch ms | in launch calls ms | calls | longest call us | calls > 20 us | waiting calls ms | own GPU ms | GPU idle while launching ms (total) |
|---|---|---|---|---|---|---|---|---|---|---|
| decode only | 228 | 8.0 / 8.1 | 1.2 / 1.3 | 0.0 / 0.6 | 0 / 1 | 0 / 625 | 0 / 1 | 0.00 / 6.68 | 0.0 / 8.0 | 1.2 / 1.3 (195) |
| prompt rows 1-256 | 15 | 41.1 / 46.8 | 41.0 / 46.6 | 0.0 / 5.7 | 0 / 613 | 0 / 29 | 0 / 8 | 0.00 / 0.01 | 0.0 / 15.7 | 40.3 / 46.6 (1438) |
| no launch | 15 | 8.0 / 8.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0 / 0 | 0 / 0 | 0 / 0 | 0.00 / 7.74 | 0.0 / 0.0 | 0.0 / 0.0 (0) |

**decode only**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 6.29 | | collect: cudaEventSynchronize | 1.898 | | gemm_w4g32_kernel | 1.194 |
| spec_replay | 1.12 | |  |  | | gemm_w4a16_tiled_kernel | 0.387 |
| postprocess | 0.04 | |  |  | | _coarse_kernel | 0.226 |
| schedule | 0.02 | |  |  | | _gdn_commit_chunk_kernel | 0.119 |
|  |  | |  |  | | _gdn_verify_chunk_kernel | 0.115 |
|  |  | |  |  | | _add_scaled_rms_norm_kernel | 0.061 |
|  |  | |  |  | | _paged_block_split_kernel | 0.055 |
|  |  | |  |  | | _dense_gemm_kernel | 0.043 |

**prompt rows 1-256**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| observe | 59.65 | | launch: cudaHostAlloc | 0.003 | | gemm_w4g32_kernel | 2.182 |
| forward | 38.25 | | collect: cudaEventSynchronize | 0.002 | | gdn_rule_kernel | 0.465 |
| prepare | 0.41 | |  |  | | _coarse_kernel | 0.144 |
| schedule | 0.37 | |  |  | | _gdn_prefill_inputs_kernel | 0.064 |
| sample | 0.15 | |  |  | | index_elementwise_kernel | 0.064 |
| collect | 0.04 | |  |  | | _add_scaled_rms_norm_kernel | 0.060 |
| postprocess | 0.03 | |  |  | | indexSelectSmallIndex | 0.053 |
|  |  | |  |  | | gemm_w4a16_tiled_kernel | 0.043 |

**no launch**: per step, ms

| host phase | ms | | calls that wait | ms | | kernel (top 8) | ms |
|---|---|---|---|---|---|---|---|
| collect | 7.71 | | collect: cudaEventSynchronize | 1.549 | |  |  |
| postprocess | 0.15 | |  |  | |  |  |
| schedule | 0.01 | |  |  | |  |  |

CUDA calls on the core's thread, by total time:

| call | count | total ms | longest ms |
|---|---|---|---|
| cudaEventSynchronize | 71 | 455.9 | 7.77 |
| cudaGraphLaunch | 68 | 42.2 | 0.78 |
| cudaLaunchKernel | 990 | 9.4 | 0.03 |
| cuLaunchKernelEx | 687 | 6.3 | 0.03 |
| cudaMemcpyAsync | 432 | 4.4 | 0.04 |
| cuLaunchKernel | 72 | 0.7 | 0.02 |
| cudaLaunchKernelExC | 78 | 0.6 | 0.02 |
| cudaStreamIsCapturing | 517 | 0.6 | 0.01 |
| cudaEventRecordWithFlags | 85 | 0.3 | 0.01 |
| cuKernelGetName | 990 | 0.2 | 0.02 |
| cudaEventQuery | 14 | 0.1 | 0.01 |
| cuKernelGetFunction | 72 | 0.1 | 0.00 |
| cudaHostAlloc | 1 | 0.0 | 0.04 |
| cudaMemsetAsync | 1 | 0.0 | 0.02 |

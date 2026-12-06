## The 4-bit products under ncu 
2048 rows; one launch of each path (gemm_w4g32: as many as the rows take). 
| # | path | kernel | us | tensor pipe % | issue % | IPC | LSU pipe % | L1/shared % | DRAM % | achieved occupancy % | registers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | gemm_w4g32 | 503.0 | 69.3 | 41.0 | 1.64 | 12.8 | 30.1 | 12.1 | 12.5 | 239 |
| 1 | gate_up: gemm_w4g32 | gemm_w4g32 | 501.9 | 69.3 | 41.0 | 1.64 | 12.8 | 30.1 | 12.1 | 12.5 | 239 |
| 2 | gate_up: gemm_w4g32 | gemm_w4g32 | 502.3 | 69.3 | 41.1 | 1.64 | 12.8 | 30.1 | 12.1 | 12.5 | 239 |
| 3 | gate_up: gemm_w4g32 | gemm_w4g32 | 503.5 | 69.3 | 41.0 | 1.64 | 12.8 | 30.1 | 12.0 | 12.5 | 239 |
| 4 | gate_up: large, 2 ahead | large | 2,362.7 | 58.3 | 32.1 | 1.28 | 13.7 | 39.8 | 6.7 | 12.5 | 255 |
| 5 | gate_up: large, 1 ahead | large | 2,261.6 | 61.0 | 42.5 | 1.70 | 13.6 | 40.6 | 7.2 | 12.5 | 254 |
| 6 | gate_up: dequantize | dequantize | 203.1 | 0.0 | 23.8 | 0.94 | 8.8 | 21.9 | 76.1 | 92.9 | 32 |
| 7 | gate_up: cublas | other | 1,511.9 | 92.3 | 20.9 | 0.83 | 17.6 | 49.2 | 24.2 | 12.5 | 238 |
| 8 | down: gemm_w4g32 | gemm_w4g32 | 255.6 | 69.0 | 40.3 | 1.61 | 11.7 | 27.8 | 15.5 | 12.5 | 239 |
| 9 | down: gemm_w4g32 | gemm_w4g32 | 255.1 | 69.0 | 40.3 | 1.61 | 11.7 | 27.8 | 15.5 | 12.5 | 239 |
| 10 | down: gemm_w4g32 | gemm_w4g32 | 255.0 | 69.1 | 40.3 | 1.61 | 11.7 | 27.8 | 15.7 | 12.5 | 239 |
| 11 | down: gemm_w4g32 | gemm_w4g32 | 255.3 | 69.1 | 40.3 | 1.61 | 11.7 | 27.8 | 15.5 | 12.5 | 239 |
| 12 | down: large, 2 ahead | large | 1,238.2 | 56.3 | 30.6 | 1.24 | 13.1 | 37.7 | 81.3 | 12.7 | 255 |
| 13 | down: large, 1 ahead | large | 1,297.5 | 53.9 | 38.7 | 1.50 | 11.9 | 36.9 | 79.0 | 12.3 | 254 |
| 14 | down: dequantize | dequantize | 93.8 | 0.0 | 26.3 | 1.04 | 9.7 | 24.1 | 76.5 | 89.8 | 32 |
| 15 | down: cublas | other | 763.7 | 92.0 | 20.5 | 0.82 | 17.2 | 48.3 | 25.5 | 12.5 | 238 |

Shared memory: wavefronts per request (1.00: no bank conflict; ldmatrix x4 takes 4) and the conflicts ncu counts.

| # | path | ld requests | ld wavefronts | per request | ld conflicts | st requests | st wavefronts | per request | st conflicts | ldmatrix requests |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | - | 17,980,243 | - | 559,601 | - | 886,005 | - | 336 | 3,149,056 |
| 1 | gate_up: gemm_w4g32 | - | 17,980,098 | - | 560,634 | - | 886,139 | - | 423 | 3,149,056 |
| 2 | gate_up: gemm_w4g32 | - | 17,981,214 | - | 559,560 | - | 886,042 | - | 384 | 3,149,056 |
| 3 | gate_up: gemm_w4g32 | - | 17,979,338 | - | 560,195 | - | 886,141 | - | 413 | 3,149,056 |
| 4 | gate_up: large, 2 ahead | - | 108,148,687 | - | 184,215 | - | 13,115,309 | - | 531,395 | 12,586,240 |
| 5 | gate_up: large, 1 ahead | - | 107,478,655 | - | 0 | - | 12,757,054 | - | 181,713 | 12,586,240 |
| 6 | gate_up: dequantize | - | 1,752,131 | - | 157,347 | - | 1,614,160 | - | 37,954 | 0 |
| 8 | down: gemm_w4g32 | - | 8,611,821 | - | 104,154 | - | 229,788 | - | 74 | 1,576,192 |
| 9 | down: gemm_w4g32 | - | 8,611,555 | - | 104,442 | - | 229,788 | - | 88 | 1,576,192 |
| 10 | down: gemm_w4g32 | - | 8,611,422 | - | 104,404 | - | 229,785 | - | 108 | 1,576,192 |
| 11 | down: gemm_w4g32 | - | 8,611,927 | - | 103,937 | - | 229,812 | - | 131 | 1,576,192 |
| 12 | down: large, 2 ahead | - | 53,979,190 | - | 22,377 | - | 6,932,324 | - | 638,063 | 6,294,784 |
| 13 | down: large, 1 ahead | - | 53,829,975 | - | 0 | - | 9,850,386 | - | 3,544,992 | 6,294,784 |
| 14 | down: dequantize | - | 874,140 | - | 78,652 | - | 806,439 | - | 20,319 | 0 |

Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); then the share of sampled program counters by stall reason, the six largest (SourceCounters).

| # | path | per issued instruction | sampled |
|---|---|---|---|
| 0 | gate_up: gemm_w4g32 | wait 1.57, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, math_pipe_throttle 17%, wait_not_issued 17%, selected 14%, math_pipe_throttle_not_issued 13%, not_selected 5% |
| 1 | gate_up: gemm_w4g32 | wait 1.57, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, selected 13%, math_pipe_throttle_not_issued 13%, not_selected 5% |
| 2 | gate_up: gemm_w4g32 | wait 1.57, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, selected 13%, math_pipe_throttle_not_issued 13%, not_selected 5% |
| 3 | gate_up: gemm_w4g32 | wait 1.57, math_pipe_throttle 1.26, selected 1.00, not_selected 0.40, barrier 0.22, dispatch_stall 0.17 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 4 | gate_up: large, 2 ahead | wait 2.30, math_pipe_throttle 1.45, selected 1.00, not_selected 0.38, short_scoreboard 0.38, barrier 0.17 | wait 23%, wait_not_issued 19%, math_pipe_throttle 14%, math_pipe_throttle_not_issued 12%, selected 10%, not_selected 4% |
| 5 | gate_up: large, 1 ahead | wait 1.60, selected 1.00, math_pipe_throttle 0.98, not_selected 0.48, barrier 0.31, lg_throttle 0.12 | wait 22%, wait_not_issued 18%, selected 14%, math_pipe_throttle 14%, math_pipe_throttle_not_issued 11%, not_selected 7% |
| 6 | gate_up: dequantize | mio_throttle 28.47, long_scoreboard 13.46, barrier 6.00, not_selected 3.79, drain 3.61, math_pipe_throttle 2.14 | mio_throttle 24%, mio_throttle_not_issued 22%, long_scoreboard 12%, long_scoreboard_not_issued 9%, barrier 6%, barrier_not_issued 4% |
| 7 | gate_up: cublas | wait 3.76, math_pipe_throttle 3.47, selected 1.00, barrier 0.60, not_selected 0.50, long_scoreboard 0.06 | wait 22%, wait_not_issued 22%, math_pipe_throttle 20%, math_pipe_throttle_not_issued 19%, selected 6%, barrier 3% |
| 8 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.31, selected 1.00, not_selected 0.41, barrier 0.24, dispatch_stall 0.16 | wait 21%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 9 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.32, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 20%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 14%, selected 13%, not_selected 5% |
| 10 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.31, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 20%, math_pipe_throttle 17%, wait_not_issued 17%, math_pipe_throttle_not_issued 14%, selected 13%, not_selected 5% |
| 11 | down: gemm_w4g32 | wait 1.59, math_pipe_throttle 1.31, selected 1.00, not_selected 0.41, barrier 0.25, dispatch_stall 0.16 | wait 21%, wait_not_issued 17%, math_pipe_throttle 17%, math_pipe_throttle_not_issued 13%, selected 13%, not_selected 5% |
| 12 | down: large, 2 ahead | wait 2.30, math_pipe_throttle 1.46, selected 1.00, long_scoreboard 0.49, short_scoreboard 0.38, not_selected 0.38 | wait 21%, wait_not_issued 18%, math_pipe_throttle 13%, math_pipe_throttle_not_issued 11%, selected 9%, long_scoreboard 4% |
| 13 | down: large, 1 ahead | wait 1.60, selected 1.00, math_pipe_throttle 1.00, long_scoreboard 0.85, not_selected 0.47, barrier 0.10 | wait 19%, wait_not_issued 15%, math_pipe_throttle 12%, selected 12%, long_scoreboard 10%, long_scoreboard_not_issued 10% |
| 14 | down: dequantize | mio_throttle 23.26, long_scoreboard 11.95, barrier 4.95, not_selected 3.78, drain 3.07, math_pipe_throttle 2.19 | mio_throttle 23%, mio_throttle_not_issued 21%, long_scoreboard 11%, long_scoreboard_not_issued 9%, barrier 6%, drain 5% |
| 15 | down: cublas | wait 3.79, math_pipe_throttle 3.52, selected 1.00, barrier 0.64, not_selected 0.50, long_scoreboard 0.09 | wait 22%, wait_not_issued 21%, math_pipe_throttle 20%, math_pipe_throttle_not_issued 18%, selected 6%, barrier 4% |

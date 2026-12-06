## The Gated DeltaNet verify and commit kernels under ncu 
One layer's call of each, at the step shapes below (sequences x block), with the kernels the model picks there; every token of a block committed. State MB: what the call has to move (verify reads each sequence's 2 MiB fp32 state, commit reads and writes it). 
| # | step | call | build | kernel | us | state MB | state GB/s | of 1,555 | DRAM read + write MB | DRAM % | occupancy: theoretical / achieved % | limited by | registers | local ld / st | grid | waves | issue % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16x4 | verify | whole heads, 4 warps | _gdn_verify_kernel | 93.6 | 33.6 | 358 | 23% | 38.9 | 26.7 | 12.5 / 10.9 | registers (2) | 255 | 0 / 0 | 256 | 1.19 | 23.4 |
| 1 | 16x4 | commit | whole heads, 4 warps | _gdn_commit_kernel | 80.7 | 67.1 | 831 | 53% | 53.3 | 42.5 | 12.5 / 11.0 | registers (2) | 255 | 3,072 / 3,072 | 256 | 1.19 | 19.8 |
| 2 | 16x6 | verify | whole heads, 4 warps | _gdn_verify_kernel | 127.6 | 33.6 | 263 | 17% | 40.0 | 20.2 | 12.5 / 10.9 | registers (2) | 255 | 0 / 0 | 256 | 1.19 | 25.5 |
| 3 | 16x6 | commit | whole heads, 4 warps | _gdn_commit_kernel | 90.2 | 67.1 | 744 | 48% | 53.8 | 38.4 | 12.5 / 11.1 | registers (2) | 255 | 3,072 / 3,072 | 256 | 1.19 | 24.2 |
| 4 | 64x2 | verify | whole heads, 4 warps | _gdn_verify_kernel | 147.3 | 134.2 | 911 | 59% | 145.5 | 63.5 | 12.5 / 11.8 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 22.7 |
| 5 | 64x2 | commit | whole heads, 4 warps | _gdn_commit_kernel | 211.3 | 268.4 | 1,270 | 82% | 260.2 | 79.2 | 12.5 / 12.0 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 11.1 |
| 6 | 64x6 | verify | whole heads, 4 warps | _gdn_verify_kernel | 335.7 | 134.2 | 400 | 26% | 157.2 | 30.1 | 12.5 / 11.9 | registers (2) | 255 | 0 / 0 | 1,024 | 4.74 | 29.9 |
| 7 | 64x6 | commit | whole heads, 4 warps | _gdn_commit_kernel | 265.9 | 268.4 | 1,009 | 65% | 267.6 | 64.7 | 12.5 / 11.9 | registers (2) | 255 | 12,288 / 12,288 | 1,024 | 4.74 | 26.1 |

Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); then the share of sampled program counters by stall reason, the six largest (SourceCounters).

| # | step | call | kernel | per issued instruction | sampled |
|---|---|---|---|---|---|
| 0 | 16x4 | verify | _gdn_verify_kernel | long_scoreboard 3.54, wait 1.21, selected 1.00, short_scoreboard 0.69, barrier 0.51, not_selected 0.24 | long_scoreboard 25%, long_scoreboard_not_issued 24%, wait 10%, wait_not_issued 9%, selected 8%, short_scoreboard 6% |
| 1 | 16x4 | commit | _gdn_commit_kernel | long_scoreboard 3.84, wait 1.15, selected 1.00, lg_throttle 0.97, short_scoreboard 0.56, barrier 0.49 | long_scoreboard 24%, long_scoreboard_not_issued 22%, wait 7%, wait_not_issued 6%, selected 6%, lg_throttle 6% |
| 2 | 16x6 | verify | _gdn_verify_kernel | long_scoreboard 2.96, wait 1.22, selected 1.00, short_scoreboard 0.70, barrier 0.51, not_selected 0.23 | long_scoreboard 22%, long_scoreboard_not_issued 21%, wait 10%, selected 9%, wait_not_issued 9%, short_scoreboard 6% |
| 3 | 16x6 | commit | _gdn_commit_kernel | long_scoreboard 2.82, wait 1.12, selected 1.00, lg_throttle 0.66, short_scoreboard 0.51, barrier 0.45 | long_scoreboard 23%, long_scoreboard_not_issued 20%, wait 9%, selected 8%, wait_not_issued 8%, lg_throttle 5% |
| 4 | 64x2 | verify | _gdn_verify_kernel | long_scoreboard 4.25, wait 1.28, selected 1.00, short_scoreboard 0.63, barrier 0.54, not_selected 0.22 | long_scoreboard 29%, long_scoreboard_not_issued 26%, wait 9%, wait_not_issued 8%, selected 7%, short_scoreboard 4% |
| 5 | 64x2 | commit | _gdn_commit_kernel | long_scoreboard 9.90, lg_throttle 2.31, wait 1.25, selected 1.00, barrier 0.90, short_scoreboard 0.82 | long_scoreboard 30%, long_scoreboard_not_issued 29%, lg_throttle 7%, lg_throttle_not_issued 7%, wait 4%, wait_not_issued 4% |
| 6 | 64x6 | verify | _gdn_verify_kernel | long_scoreboard 2.42, wait 1.22, selected 1.00, short_scoreboard 0.71, barrier 0.51, not_selected 0.24 | long_scoreboard 22%, long_scoreboard_not_issued 19%, wait 12%, wait_not_issued 10%, selected 9%, short_scoreboard 7% |
| 7 | 64x6 | commit | _gdn_commit_kernel | long_scoreboard 2.95, wait 1.12, selected 1.00, short_scoreboard 0.50, lg_throttle 0.50, barrier 0.48 | long_scoreboard 23%, long_scoreboard_not_issued 21%, wait 9%, selected 8%, wait_not_issued 8%, lg_throttle 4% |

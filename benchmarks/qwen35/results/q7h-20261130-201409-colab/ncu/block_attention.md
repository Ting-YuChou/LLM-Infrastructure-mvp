## The block attention of a speculative step under ncu 
One layer's call at each shape (sequences x block @ context) and launch (config/order: batch is the grid as it has always launched, rows is rows_first). KV MB: what the call has to read once. DRAM / KV above 1: KV read from memory again. L2 / KV: what the SMs read from the L2, about the row tiles. 
| part | layer | shape | launch | splits x row tiles | programs | KV MB | DRAM read MB | DRAM / KV | L2 to SM MB | L2 / KV | L2 hit % | split us | reduce us | KV GB/s | occupancy: theoretical / achieved % | limited by | waves | registers | local ld / st |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | verify | 16x16@7168s | model/batch | 2 x 4 | 512 | 469.8 | 1,317.7 | 2.80 | 1,883.7 | 4.01 | 38.5 | 1,117.9 | 12.2 | 416 | 12.5 / 11.9 | shared mem (2) | 2.37 | 157 | 0 / 0 |
| target | verify | 16x16@7168s | model/rows | 2 x 4 | 512 | 469.8 | 472.7 | 1.01 | 1,883.5 | 4.01 | 67.9 | 825.1 | 12.8 | 561 | 12.5 / 12.2 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| target | verify | 16x16@7168s | 16:64:4:1/batch | 4 x 4 | 1024 | 469.8 | 1,580.5 | 3.36 | 1,887.9 | 4.02 | 31.8 | 1,250.1 | 18.7 | 370 | 12.5 / 12.2 | shared mem (2) | 4.74 | 157 | 0 / 0 |
| target | verify | 16x16@7168s | 16:64:4:1/rows | 4 x 4 | 1024 | 469.8 | 472.1 | 1.01 | 1,887.6 | 4.02 | 67.2 | 687.2 | 18.0 | 666 | 12.5 / 12.3 | shared mem (2) | 4.74 | 156 | 0 / 0 |
| target | verify | 16x16@8192 | model/batch | 2 x 4 | 512 | 536.9 | 998.1 | 1.86 | 2,152.2 | 4.01 | 51.1 | 912.4 | 11.8 | 581 | 12.5 / 12.0 | shared mem (2) | 2.37 | 157 | 0 / 0 |
| target | verify | 16x16@8192 | model/rows | 2 x 4 | 512 | 536.9 | 540.0 | 1.01 | 2,152.0 | 4.01 | 67.2 | 882.1 | 11.8 | 601 | 12.5 / 12.3 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| target | verify | 16x16@8192 | 16:64:4:1/batch | 4 x 4 | 1024 | 536.9 | 1,054.1 | 1.96 | 2,156.4 | 4.02 | 50.7 | 859.8 | 18.0 | 612 | 12.5 / 12.2 | shared mem (2) | 4.74 | 157 | 0 / 0 |
| target | verify | 16x16@8192 | 16:64:4:1/rows | 4 x 4 | 1024 | 536.9 | 539.3 | 1.00 | 2,156.0 | 4.02 | 67.3 | 735.2 | 18.1 | 713 | 12.5 / 12.4 | shared mem (2) | 4.74 | 156 | 0 / 0 |
| target | verify | 16x6@2880s | model/batch | 2 x 2 | 256 | 188.7 | 248.2 | 1.31 | 379.2 | 2.01 | 41.0 | 248.7 | 7.0 | 738 | 12.5 / 10.8 | shared mem (2) | 1.19 | 153 | 0 / 0 |
| target | verify | 16x6@2880s | model/rows | 2 x 2 | 256 | 188.7 | 189.6 | 1.00 | 379.1 | 2.01 | 49.2 | 254.6 | 7.0 | 722 | 12.5 / 11.1 | shared mem (2) | 1.19 | 156 | 0 / 0 |
| target | verify | 16x6@2880s | 16:64:4:1/batch | 4 x 2 | 512 | 188.7 | 289.0 | 1.53 | 380.7 | 2.02 | 36.7 | 255.9 | 9.4 | 711 | 12.5 / 11.8 | shared mem (2) | 2.37 | 153 | 0 / 0 |
| target | verify | 16x6@2880s | 16:64:4:1/rows | 4 x 2 | 512 | 188.7 | 189.6 | 1.00 | 380.7 | 2.02 | 50.2 | 210.0 | 9.3 | 861 | 12.5 / 12.2 | shared mem (2) | 2.37 | 156 | 0 / 0 |
| drafter | sliding | 16x16@7168s | model/batch | 1 x 4 | 512 | 267.1 | 474.1 | 1.78 | 1,078.4 | 4.04 | 52.8 | 443.6 | - | 602 | 25.0 / 20.4 | registers (4) | 1.19 | 106 | 0 / 0 |
| drafter | sliding | 16x16@7168s | model/rows | 1 x 4 | 512 | 267.1 | 271.1 | 1.02 | 1,078.3 | 4.04 | 67.1 | 396.9 | - | 673 | 25.0 / 21.9 | registers (4) | 1.19 | 106 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4/batch | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 23.9 | 306.7 | - | 871 | 12.5 / 7.5 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | sliding | 16x16@7168s | 64:64:4/rows | 1 x 1 | 128 | 267.1 | 271.1 | 1.02 | 271.2 | 1.02 | 24.0 | 305.9 | - | 873 | 12.5 / 7.4 | registers (2) | 0.59 | 255 | 1,024 / 1,024 |
| drafter | full | 16x16@7168s | model/batch | 1 x 4 | 512 | 469.8 | 886.4 | 1.89 | 1,882.0 | 4.01 | 52.1 | 847.2 | - | 555 | 25.0 / 20.1 | registers (4) | 1.19 | 108 | 0 / 0 |
| drafter | full | 16x16@7168s | model/rows | 1 x 4 | 512 | 469.8 | 472.8 | 1.01 | 1,881.8 | 4.01 | 67.0 | 755.8 | - | 622 | 25.0 / 20.1 | registers (4) | 1.19 | 108 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4/batch | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.3 | 652.6 | - | 720 | 12.5 / 7.2 | registers (2) | 0.59 | 255 | 0 / 0 |
| drafter | full | 16x16@7168s | 64:64:4/rows | 1 x 1 | 128 | 469.8 | 471.9 | 1.00 | 472.1 | 1.00 | 24.4 | 673.4 | - | 698 | 12.5 / 6.9 | registers (2) | 0.59 | 180 | 0 / 0 |

Warp stalls of the split kernel: cycles a warp waits per instruction issued, the six largest.

| part | layer | shape | launch | stalls |
|---|---|---|---|---|
| target | verify | 16x16@7168s | model/batch | long_scoreboard 5.20, wait 2.11, selected 1.00, short_scoreboard 0.60, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@7168s | model/rows | wait 2.14, long_scoreboard 1.69, selected 1.00, short_scoreboard 0.83, barrier 0.24, math_pipe_throttle 0.19 |
| target | verify | 16x16@7168s | 16:64:4:1/batch | long_scoreboard 7.58, wait 2.09, selected 1.00, short_scoreboard 0.57, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@7168s | 16:64:4:1/rows | wait 2.13, long_scoreboard 1.61, selected 1.00, short_scoreboard 0.76, barrier 0.24, dispatch_stall 0.19 |
| target | verify | 16x16@8192 | model/batch | long_scoreboard 2.25, wait 2.13, selected 1.00, short_scoreboard 0.67, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@8192 | model/rows | wait 2.14, long_scoreboard 1.69, selected 1.00, short_scoreboard 0.81, barrier 0.24, math_pipe_throttle 0.18 |
| target | verify | 16x16@8192 | 16:64:4:1/batch | long_scoreboard 2.96, wait 2.11, selected 1.00, short_scoreboard 0.67, barrier 0.23, dispatch_stall 0.18 |
| target | verify | 16x16@8192 | 16:64:4:1/rows | wait 2.13, long_scoreboard 1.64, selected 1.00, short_scoreboard 0.76, barrier 0.24, dispatch_stall 0.18 |
| target | verify | 16x6@2880s | model/batch | long_scoreboard 3.88, wait 2.10, selected 1.00, short_scoreboard 0.50, barrier 0.20, dispatch_stall 0.18 |
| target | verify | 16x6@2880s | model/rows | long_scoreboard 2.71, wait 2.09, selected 1.00, short_scoreboard 0.61, barrier 0.23, dispatch_stall 0.19 |
| target | verify | 16x6@2880s | 16:64:4:1/batch | long_scoreboard 5.94, wait 2.08, selected 1.00, short_scoreboard 0.49, barrier 0.21, dispatch_stall 0.19 |
| target | verify | 16x6@2880s | 16:64:4:1/rows | long_scoreboard 2.85, wait 2.08, selected 1.00, short_scoreboard 0.80, barrier 0.25, dispatch_stall 0.19 |
| drafter | sliding | 16x16@7168s | model/batch | long_scoreboard 3.44, wait 1.90, selected 1.00, short_scoreboard 0.97, barrier 0.51, not_selected 0.47 |
| drafter | sliding | 16x16@7168s | model/rows | long_scoreboard 2.21, wait 1.87, short_scoreboard 1.01, selected 1.00, not_selected 0.56, math_pipe_throttle 0.49 |
| drafter | sliding | 16x16@7168s | 64:64:4/batch | wait 1.54, long_scoreboard 1.29, selected 1.00, short_scoreboard 0.40, barrier 0.25, dispatch_stall 0.12 |
| drafter | sliding | 16x16@7168s | 64:64:4/rows | wait 1.56, long_scoreboard 1.32, selected 1.00, short_scoreboard 0.29, barrier 0.25, dispatch_stall 0.10 |
| drafter | full | 16x16@7168s | model/batch | long_scoreboard 4.50, wait 2.04, selected 1.00, short_scoreboard 1.00, barrier 0.55, not_selected 0.39 |
| drafter | full | 16x16@7168s | model/rows | long_scoreboard 2.60, wait 2.11, short_scoreboard 1.04, selected 1.00, barrier 0.50, not_selected 0.46 |
| drafter | full | 16x16@7168s | 64:64:4/batch | wait 1.58, long_scoreboard 1.16, selected 1.00, short_scoreboard 0.35, barrier 0.27, dispatch_stall 0.12 |
| drafter | full | 16x16@7168s | 64:64:4/rows | wait 1.74, long_scoreboard 1.18, selected 1.00, short_scoreboard 0.85, barrier 0.26, dispatch_stall 0.10 |

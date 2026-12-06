# Run q4a-20261124-034539-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 86 |
| install_venv | 0 | 134 |
| download_w4a | 0 | 135 |
| download_bf16 | 0 | 137 |
| install_sglang | 0 | 146 |
| nano_deps | 0 | 15 |
| serve | 0 | 7335 |
| environment | 0 | 18 |
| summarize | 0 | 0 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| vllm_w4a | warmup | True | 406.8 | 97.20 | 113.44 | 6.82 | 7.86 | 6.75 | 305.75 |
| vllm_w4a | alpaca_c1 | True | 151.4 | 48.38 | 52.56 | 6.41 | 6.68 | 6.41 | 1683.35 |
| vllm_w4a | alpaca_c4 | True | 488.9 | 61.20 | 101.49 | 6.79 | 7.97 | 6.95 | 1844.89 |
| vllm_w4a | alpaca_c16 | True | 1451.0 | 106.58 | 152.21 | 8.08 | 51.52 | 9.38 | 2448.30 |
| vllm_w4a | alpaca_c64 | True | 3059.0 | 155.49 | 364.77 | 14.66 | 55.73 | 19.32 | 4778.72 |
| vllm_w4a | humaneval_c1 | True | 149.6 | 49.99 | 56.18 | 6.41 | 6.76 | 6.41 | 1075.43 |
| vllm_w4a | humaneval_c4 | True | 469.6 | 59.88 | 104.68 | 6.80 | 48.93 | 7.36 | 1224.75 |
| vllm_w4a | humaneval_c16 | True | 1394.7 | 103.01 | 254.12 | 8.13 | 51.30 | 10.27 | 2223.36 |
| vllm_w4a | humaneval_c64 | True | 2706.1 | 161.61 | 885.66 | 14.64 | 89.43 | 21.10 | 4359.27 |
| vllm_w4a | gsm8k_c1 | True | 151.6 | 49.21 | 52.91 | 6.41 | 6.69 | 6.41 | 1683.25 |
| vllm_w4a | gsm8k_c16 | True | 1611.7 | 146.34 | 185.65 | 8.11 | 50.54 | 9.00 | 2423.20 |
| vllm_w4a | long_c1 | True | 132.0 | 140.51 | 226.83 | 6.43 | 6.94 | 6.42 | 958.03 |
| vllm_w4a | long_c16 | True | 631.8 | 270.83 | 1981.44 | 8.52 | 131.38 | 22.18 | 2975.99 |
| vllm_w4a | gsm8k_think_c1 | True | 151.9 | 49.50 | 52.00 | 6.39 | 6.94 | 6.41 | 1684.68 |
| vllm_w4a | gsm8k_think_c16 | True | 1821.4 | 165.61 | 190.28 | 8.12 | 9.06 | 8.15 | 2245.76 |
| vllm_w4a | warmup | True | 408.7 | 99.06 | 109.37 | 6.80 | 7.90 | 6.74 | 308.05 |
| vllm_w4a | alpaca_c1s | True | 138.7 | 50.20 | 2230.80 | 6.50 | 6.96 | 6.50 | 1707.42 |
| vllm_w4a | alpaca_c16s | True | 1393.8 | 109.84 | 118.84 | 8.35 | 51.23 | 9.71 | 2577.81 |
| vllm_w4a | humaneval_c1s | True | 147.9 | 51.18 | 55.67 | 6.50 | 6.82 | 6.49 | 1088.77 |
| vllm_w4a | humaneval_c16s | True | 1375.0 | 74.62 | 275.90 | 8.35 | 52.41 | 10.49 | 2237.40 |
| vllm_w4a_mtp1 | warmup | True | 448.9 | 124.44 | 136.23 | 8.85 | 55.84 | 5.01 | 270.20 |
| vllm_w4a_mtp1 | alpaca_c1 | True | 206.2 | 58.12 | 61.22 | 8.28 | 8.62 | 4.59 | 1218.05 |
| vllm_w4a_mtp1 | alpaca_c4 | True | 641.3 | 75.12 | 177.57 | 8.89 | 60.89 | 5.41 | 1414.69 |
| vllm_w4a_mtp1 | alpaca_c16 | True | 1601.5 | 128.57 | 244.35 | 11.32 | 64.46 | 8.26 | 2146.08 |
| vllm_w4a_mtp1 | alpaca_c64 | True | 3255.3 | 171.81 | 382.38 | 24.76 | 74.67 | 18.17 | 4534.31 |
| vllm_w4a_mtp1 | humaneval_c1 | True | 219.7 | 59.49 | 60.95 | 8.32 | 8.62 | 4.19 | 733.58 |
| vllm_w4a_mtp1 | humaneval_c4 | True | 650.1 | 76.20 | 133.01 | 8.93 | 62.24 | 5.12 | 873.66 |
| vllm_w4a_mtp1 | humaneval_c16 | True | 1789.5 | 82.64 | 290.68 | 11.45 | 64.60 | 7.96 | 1756.92 |
| vllm_w4a_mtp1 | humaneval_c64 | True | 2975.9 | 230.21 | 950.82 | 25.43 | 109.46 | 19.21 | 4054.82 |
| vllm_w4a_mtp1 | gsm8k_c1 | True | 220.9 | 61.15 | 69.09 | 8.30 | 8.94 | 4.26 | 1142.47 |
| vllm_w4a_mtp1 | gsm8k_c16 | True | 2012.5 | 143.42 | 203.16 | 11.37 | 64.37 | 7.09 | 1898.51 |
| vllm_w4a_mtp1 | long_c1 | True | 158.7 | 149.44 | 229.80 | 8.80 | 9.34 | 5.07 | 788.63 |
| vllm_w4a_mtp1 | long_c16 | True | 667.9 | 464.34 | 2069.35 | 12.93 | 171.15 | 19.42 | 2819.90 |
| vllm_w4a_mtp1 | gsm8k_think_c1 | True | 222.4 | 60.72 | 66.21 | 8.30 | 8.93 | 4.26 | 1145.53 |
| vllm_w4a_mtp1 | gsm8k_think_c16 | True | 2094.2 | 190.88 | 213.35 | 11.44 | 64.08 | 6.91 | 1952.41 |
| vllm_w4a_mtp2 | warmup | True | 451.2 | 124.09 | 139.53 | 10.95 | 63.77 | 4.53 | 267.90 |
| vllm_w4a_mtp2 | alpaca_c1 | True | 220.4 | 61.43 | 67.46 | 10.05 | 10.59 | 4.17 | 1123.23 |
| vllm_w4a_mtp2 | alpaca_c4 | True | 682.9 | 78.00 | 128.73 | 10.97 | 61.85 | 5.18 | 1315.17 |
| vllm_w4a_mtp2 | alpaca_c16 | True | 1664.3 | 132.72 | 196.02 | 14.66 | 66.71 | 7.95 | 1988.92 |
| vllm_w4a_mtp2 | alpaca_c64 | True | 3271.5 | 202.48 | 359.25 | 35.02 | 70.65 | 17.80 | 4471.92 |
| vllm_w4a_mtp2 | humaneval_c1 | True | 257.9 | 64.48 | 72.17 | 10.08 | 10.85 | 3.46 | 617.55 |
| vllm_w4a_mtp2 | humaneval_c4 | True | 754.8 | 79.13 | 131.33 | 11.02 | 63.53 | 4.30 | 812.16 |
| vllm_w4a_mtp2 | humaneval_c16 | True | 1939.1 | 133.21 | 283.11 | 14.73 | 67.47 | 7.21 | 1553.18 |
| vllm_w4a_mtp2 | humaneval_c64 | True | 3228.7 | 241.67 | 945.94 | 35.25 | 116.68 | 17.34 | 3676.56 |
| vllm_w4a_mtp2 | gsm8k_c1 | True | 257.8 | 61.84 | 64.10 | 10.07 | 10.75 | 3.62 | 961.36 |
| vllm_w4a_mtp2 | gsm8k_c16 | True | 2100.7 | 146.47 | 206.77 | 14.64 | 66.62 | 6.73 | 1820.32 |
| vllm_w4a_mtp2 | long_c1 | True | 164.9 | 149.37 | 229.56 | 10.56 | 11.22 | 4.75 | 757.58 |
| vllm_w4a_mtp2 | long_c16 | True | 651.6 | 353.96 | 2122.89 | 16.48 | 175.22 | 20.11 | 2858.33 |
| vllm_w4a_mtp2 | gsm8k_think_c1 | True | 260.6 | 61.12 | 68.36 | 10.07 | 10.49 | 3.58 | 975.30 |
| vllm_w4a_mtp2 | gsm8k_think_c16 | True | 2289.0 | 196.30 | 214.30 | 14.74 | 68.01 | 6.28 | 1766.49 |
| vllm_w4a_mtp3 | warmup | True | 412.2 | 128.97 | 183.76 | 12.82 | 62.87 | 5.69 | 289.58 |
| vllm_w4a_mtp3 | alpaca_c1 | True | 213.1 | 62.86 | 71.36 | 11.83 | 12.61 | 4.37 | 1175.40 |
| vllm_w4a_mtp3 | alpaca_c4 | True | 681.4 | 78.81 | 131.27 | 12.85 | 61.37 | 5.24 | 1334.36 |
| vllm_w4a_mtp3 | alpaca_c16 | True | 1673.5 | 128.51 | 155.89 | 18.60 | 66.02 | 7.99 | 1899.05 |
| vllm_w4a_mtp3 | alpaca_c64 | True | 3224.3 | 195.51 | 369.34 | 44.28 | 70.31 | 17.86 | 4439.01 |
| vllm_w4a_mtp3 | humaneval_c1 | True | 278.6 | 64.12 | 70.02 | 11.86 | 12.58 | 3.16 | 580.31 |
| vllm_w4a_mtp3 | humaneval_c4 | True | 815.2 | 82.14 | 135.89 | 12.89 | 64.56 | 3.91 | 742.68 |
| vllm_w4a_mtp3 | humaneval_c16 | True | 2082.9 | 125.81 | 287.33 | 18.67 | 101.22 | 6.47 | 1450.24 |
| vllm_w4a_mtp3 | humaneval_c64 | True | 3340.8 | 270.72 | 1015.31 | 46.84 | 183.20 | 16.61 | 3548.55 |
| vllm_w4a_mtp3 | gsm8k_c1 | True | 270.8 | 63.04 | 65.54 | 11.85 | 12.43 | 3.45 | 911.44 |
| vllm_w4a_mtp3 | gsm8k_c16 | True | 2217.3 | 137.18 | 194.55 | 18.70 | 67.23 | 6.33 | 1696.72 |
| vllm_w4a_mtp3 | long_c1 | True | 157.0 | 155.74 | 231.98 | 12.34 | 13.10 | 5.06 | 777.41 |
| vllm_w4a_mtp3 | long_c16 | True | 655.4 | 330.11 | 2123.76 | 20.55 | 171.93 | 20.46 | 2874.41 |
| vllm_w4a_mtp3 | gsm8k_think_c1 | True | 275.2 | 63.78 | 67.04 | 11.82 | 12.51 | 3.33 | 912.30 |
| vllm_w4a_mtp3 | gsm8k_think_c16 | True | 2363.8 | 144.48 | 218.90 | 18.75 | 65.97 | 5.92 | 1680.33 |
| vllm_w4a_mtp3 | warmup | True | 409.4 | 130.00 | 186.11 | 12.94 | 63.67 | 5.74 | 291.77 |
| vllm_w4a_mtp3 | alpaca_c1s | True | 205.1 | 66.43 | 69.34 | 11.94 | 12.74 | 4.60 | 1199.05 |
| vllm_w4a_mtp3 | alpaca_c16s | True | 1538.6 | 136.58 | 193.00 | 19.32 | 66.16 | 8.90 | 2049.41 |
| vllm_w4a_mtp3 | humaneval_c1s | True | 276.2 | 66.35 | 70.69 | 11.94 | 12.64 | 3.17 | 586.85 |
| vllm_w4a_mtp3 | humaneval_c16s | True | 1999.7 | 135.82 | 272.10 | 19.25 | 68.38 | 6.78 | 1511.23 |
| vllm_w4a_df7 | warmup | True | 347.2 | 145.20 | 210.37 | 12.58 | 70.88 | 5.62 | 327.70 |
| vllm_w4a_df7 | alpaca_c1 | True | 243.1 | 67.57 | 70.56 | 11.30 | 11.82 | 3.80 | 1016.17 |
| vllm_w4a_df7 | alpaca_c4 | True | 725.1 | 92.53 | 147.43 | 13.26 | 71.02 | 4.95 | 1273.14 |
| vllm_w4a_df7 | alpaca_c16 | True | 1452.7 | 113.29 | 219.69 | 24.92 | 74.77 | 9.49 | 2015.67 |
| vllm_w4a_df7 | alpaca_c64 | True | 2080.7 | 926.32 | 2947.37 | 72.99 | 91.47 | 25.14 | 6740.45 |
| vllm_w4a_df7 | humaneval_c1 | True | 506.3 | 68.95 | 74.14 | 11.35 | 12.34 | 1.48 | 314.04 |
| vllm_w4a_df7 | humaneval_c4 | True | 1231.5 | 90.59 | 159.81 | 13.22 | 69.33 | 2.36 | 528.07 |
| vllm_w4a_df7 | humaneval_c16 | True | 2436.1 | 168.42 | 287.94 | 25.05 | 111.89 | 5.44 | 1284.96 |
| vllm_w4a_df7 | humaneval_c64 | True | 3323.8 | 756.40 | 1930.22 | 120.13 | 184.05 | 14.23 | 3595.69 |
| vllm_w4a_df7 | gsm8k_c1 | True | 427.0 | 69.05 | 73.84 | 11.33 | 12.24 | 2.00 | 552.08 |
| vllm_w4a_df7 | gsm8k_c16 | True | 2360.2 | 158.91 | 229.60 | 25.17 | 75.71 | 5.70 | 1566.56 |
| vllm_w4a_df7 | long_c1 | True | 174.1 | 156.57 | 234.71 | 11.95 | 12.69 | 4.45 | 714.91 |
| vllm_w4a_df7 | long_c16 | True | 571.9 | 421.91 | 2169.57 | 27.94 | 173.84 | 22.64 | 3165.79 |
| vllm_w4a_df7 | gsm8k_think_c1 | True | 428.6 | 68.42 | 71.49 | 11.34 | 11.76 | 2.02 | 580.26 |
| vllm_w4a_df7 | gsm8k_think_c16 | True | 2440.2 | 158.27 | 230.97 | 25.14 | 76.78 | 5.45 | 1551.20 |
| vllm_w4a_df7 | warmup | True | 353.1 | 143.13 | 204.09 | 12.78 | 70.50 | 5.62 | 319.38 |
| vllm_w4a_df7 | alpaca_c1s | True | 246.7 | 69.29 | 79.47 | 11.48 | 11.99 | 3.60 | 980.76 |
| vllm_w4a_df7 | alpaca_c16s | True | 1379.3 | 145.53 | 211.28 | 26.00 | 79.75 | 9.40 | 2084.47 |
| vllm_w4a_df7 | humaneval_c1s | True | 489.5 | 69.97 | 72.07 | 11.50 | 12.53 | 1.54 | 315.53 |
| vllm_w4a_df7 | humaneval_c16s | True | 2357.0 | 168.88 | 304.71 | 26.34 | 107.99 | 5.41 | 1286.25 |
| vllm_w4a_df15 | warmup | True | 371.8 | 100.58 | 195.45 | 15.58 | 78.80 | 5.21 | 284.31 |
| vllm_w4a_df15 | alpaca_c1 | True | 221.3 | 68.81 | 71.75 | 12.90 | 13.54 | 4.17 | 1065.88 |
| vllm_w4a_df15 | alpaca_c4 | True | 612.8 | 92.94 | 150.36 | 17.62 | 67.11 | 6.26 | 1511.95 |
| vllm_w4a_df15 | alpaca_c16 | True | 1083.9 | 153.94 | 197.25 | 41.55 | 74.88 | 12.94 | 2786.28 |
| vllm_w4a_df15 | alpaca_c64 | True | 1092.7 | 7253.06 | 9261.28 | 67.88 | 80.22 | 22.24 | 12093.75 |
| vllm_w4a_df15 | humaneval_c1 | True | 672.7 | 71.11 | 72.42 | 12.95 | 14.41 | 0.95 | 226.41 |
| vllm_w4a_df15 | humaneval_c4 | True | 1441.2 | 94.36 | 156.34 | 17.70 | 71.91 | 1.79 | 427.77 |
| vllm_w4a_df15 | humaneval_c16 | True | 2660.2 | 198.85 | 308.82 | 42.06 | 110.84 | 4.52 | 1141.15 |
| vllm_w4a_df15 | humaneval_c64 | True | 2833.8 | 2904.01 | 3551.62 | 109.34 | 118.97 | 6.78 | 4351.12 |
| vllm_w4a_df15 | gsm8k_c1 | True | 460.9 | 70.30 | 71.02 | 12.93 | 14.17 | 1.81 | 509.83 |
| vllm_w4a_df15 | gsm8k_c16 | True | 2088.8 | 188.75 | 221.81 | 41.59 | 74.33 | 6.26 | 1660.11 |
| vllm_w4a_df15 | long_c1 | True | 153.0 | 190.44 | 226.62 | 13.56 | 14.42 | 5.22 | 778.09 |
| vllm_w4a_df15 | long_c16 | True | 477.0 | 477.18 | 2324.97 | 44.42 | 172.65 | 27.70 | 3857.18 |
| vllm_w4a_df15 | gsm8k_think_c1 | True | 481.3 | 70.14 | 78.00 | 12.94 | 13.46 | 1.67 | 494.54 |
| vllm_w4a_df15 | gsm8k_think_c16 | True | 2180.6 | 168.70 | 228.25 | 41.80 | 77.43 | 5.95 | 1711.96 |
| vllm_w4a_df15 | warmup | True | 358.7 | 138.57 | 160.00 | 17.02 | 69.74 | 5.56 | 306.56 |
| vllm_w4a_df15 | alpaca_c1s | True | 220.9 | 70.47 | 74.30 | 13.18 | 13.57 | 4.04 | 1055.80 |
| vllm_w4a_df15 | alpaca_c16s | True | 1011.4 | 154.12 | 214.14 | 43.53 | 73.04 | 14.05 | 3099.90 |
| vllm_w4a_df15 | humaneval_c1s | True | 625.1 | 71.38 | 79.51 | 13.17 | 14.29 | 1.05 | 239.60 |
| vllm_w4a_df15 | humaneval_c16s | True | 2415.5 | 213.91 | 308.50 | 43.95 | 111.02 | 4.76 | 1188.80 |
| sglang_w4a | warmup | True | 228.2 | 237.39 | 639.53 | 6.63 | 9.40 | 6.62 | 537.85 |
| sglang_w4a | alpaca_c1 | True | 156.1 | 50.46 | 59.16 | 6.20 | 6.57 | 6.20 | 1632.13 |
| sglang_w4a | alpaca_c4 | True | 495.2 | 57.64 | 193.58 | 6.64 | 9.49 | 6.96 | 1813.78 |
| sglang_w4a | alpaca_c16 | True | 1408.0 | 100.29 | 294.78 | 7.95 | 46.91 | 9.46 | 2501.44 |
| sglang_w4a | alpaca_c64 | True | 713.1 | 5849.16 | 15238.17 | 53.16 | 114.24 | 58.18 | 17021.69 |
| sglang_w4a | humaneval_c1 | True | 153.5 | 56.98 | 61.01 | 6.21 | 6.81 | 6.20 | 1050.80 |
| sglang_w4a | humaneval_c4 | True | 465.1 | 61.15 | 220.01 | 6.64 | 49.44 | 7.31 | 1308.00 |
| sglang_w4a | humaneval_c16 | True | 1362.7 | 64.81 | 305.19 | 7.99 | 52.71 | 10.71 | 2289.01 |
| sglang_w4a | humaneval_c64 | True | 717.6 | 6446.01 | 10917.60 | 53.17 | 154.14 | 60.40 | 17085.53 |
| sglang_w4a | gsm8k_c1 | True | 155.9 | 54.57 | 59.11 | 6.21 | 6.53 | 6.21 | 1637.13 |
| sglang_w4a | gsm8k_c16 | True | 1625.1 | 131.55 | 205.90 | 7.95 | 49.06 | 8.96 | 2416.51 |
| sglang_w4a | long_c1 | True | 136.4 | 142.53 | 222.85 | 6.23 | 6.70 | 6.23 | 933.46 |
| sglang_w4a | long_c16 | True | 662.5 | 265.67 | 1935.05 | 8.38 | 222.76 | 20.22 | 2776.81 |
| sglang_w4a | gsm8k_think_c1 | True | 156.4 | 53.98 | 56.97 | 6.21 | 6.46 | 6.21 | 1637.04 |
| sglang_w4a | gsm8k_think_c16 | True | 1837.7 | 183.08 | 222.97 | 7.97 | 8.47 | 8.00 | 2225.87 |
| sglang_w4a_nextn | warmup | True | 166.5 | 112.82 | 1107.86 | 15.67 | 419.41 | 8.76 | 455.24 |
| sglang_w4a_nextn | alpaca_c1 | True | 183.0 | 61.63 | 139.95 | 13.75 | 14.77 | 5.18 | 1382.32 |
| sglang_w4a_nextn | alpaca_c4 | True | 570.3 | 74.04 | 119.23 | 15.25 | 48.59 | 6.27 | 1582.85 |
| sglang_w4a_nextn | alpaca_c16 | True | 1170.9 | 112.33 | 949.81 | 22.82 | 83.47 | 10.72 | 2730.05 |
| sglang_w4a_nextn | alpaca_c64 | True | 1309.5 | 7392.90 | 8209.25 | 27.79 | 86.32 | 13.34 | 10310.40 |
| sglang_w4a_nextn | humaneval_c1 | True | 239.2 | 68.25 | 74.98 | 13.78 | 14.71 | 3.73 | 677.57 |
| sglang_w4a_nextn | humaneval_c4 | True | 683.9 | 81.75 | 159.27 | 15.38 | 55.92 | 4.75 | 922.83 |
| sglang_w4a_nextn | humaneval_c16 | True | 1603.2 | 102.75 | 326.45 | 22.92 | 140.46 | 8.85 | 1874.40 |
| sglang_w4a_nextn | humaneval_c64 | True | 1563.0 | 5788.87 | 7063.98 | 28.78 | 93.06 | 10.68 | 7957.10 |
| sglang_w4a_nextn | gsm8k_c1 | True | 231.9 | 66.83 | 74.36 | 13.80 | 14.77 | 4.00 | 1065.51 |
| sglang_w4a_nextn | gsm8k_c16 | True | 1784.3 | 114.71 | 221.79 | 22.70 | 86.70 | 7.98 | 2107.61 |
| sglang_w4a_nextn | long_c1 | True | 145.9 | 157.94 | 241.22 | 13.80 | 14.87 | 5.64 | 847.57 |
| sglang_w4a_nextn | long_c16 | True | 604.6 | 283.36 | 2047.57 | 23.39 | 317.84 | 21.42 | 3033.58 |
| sglang_w4a_nextn | gsm8k_think_c1 | True | 235.6 | 65.36 | 74.27 | 13.76 | 14.64 | 3.92 | 1062.55 |
| sglang_w4a_nextn | gsm8k_think_c16 | True | 1812.9 | 124.33 | 241.35 | 22.65 | 130.70 | 7.89 | 2168.39 |
| sglang_w4a_df8 | warmup | True | 236.4 | 110.48 | 365.42 | 18.28 | 165.58 | 9.26 | 411.84 |
| sglang_w4a_df8 | alpaca_c1 | True | 201.1 | 57.53 | 65.84 | 13.78 | 15.31 | 4.61 | 1215.33 |
| sglang_w4a_df8 | alpaca_c4 | True | 614.9 | 73.52 | 119.56 | 16.83 | 48.83 | 6.01 | 1414.56 |
| sglang_w4a_df8 | alpaca_c16 | True | 1079.7 | 723.45 | 1387.67 | 29.51 | 61.12 | 10.14 | 2750.36 |
| sglang_w4a_df8 | alpaca_c64 | True | 1110.8 | 9644.02 | 10975.68 | 29.90 | 60.13 | 10.61 | 11980.47 |
| sglang_w4a_df8 | humaneval_c1 | True | 429.9 | 64.30 | 67.58 | 13.78 | 15.43 | 1.85 | 366.95 |
| sglang_w4a_df8 | humaneval_c4 | True | 1087.0 | 79.18 | 138.04 | 16.77 | 56.86 | 2.83 | 572.08 |
| sglang_w4a_df8 | humaneval_c16 | True | 2107.1 | 398.92 | 813.42 | 30.15 | 74.33 | 4.97 | 1447.52 |
| sglang_w4a_df8 | humaneval_c64 | True | 2162.8 | 4447.74 | 5844.30 | 30.35 | 66.39 | 4.92 | 5603.25 |
| sglang_w4a_df8 | gsm8k_c1 | True | 357.4 | 63.10 | 72.43 | 13.68 | 15.25 | 2.42 | 644.92 |
| sglang_w4a_df8 | gsm8k_c16 | True | 1870.6 | 296.42 | 1401.20 | 30.33 | 68.29 | 5.79 | 1762.62 |
| sglang_w4a_df8 | long_c1 | True | 157.8 | 152.09 | 233.11 | 13.72 | 14.90 | 5.15 | 765.53 |
| sglang_w4a_df8 | long_c16 | True | 512.9 | 1181.83 | 3188.13 | 30.20 | 344.79 | 19.39 | 3384.80 |
| sglang_w4a_df8 | gsm8k_think_c1 | True | 361.6 | 60.72 | 65.58 | 13.63 | 14.90 | 2.50 | 695.91 |
| sglang_w4a_df8 | gsm8k_think_c16 | True | 1919.9 | 359.55 | 1567.55 | 30.11 | 65.31 | 5.58 | 1855.38 |
| sglang_w4a_df16 | warmup | True | 231.9 | 111.57 | 506.29 | 21.36 | 192.40 | 8.71 | 407.89 |
| sglang_w4a_df16 | alpaca_c1 | True | 191.8 | 59.10 | 61.70 | 15.05 | 16.72 | 4.80 | 1262.08 |
| sglang_w4a_df16 | humaneval_c1 | True | 591.9 | 66.14 | 74.97 | 15.16 | 16.98 | 1.16 | 257.26 |
| sglang_w4a_df16 | gsm8k_c1 | True | 403.2 | 65.25 | 68.67 | 15.09 | 16.68 | 2.12 | 572.27 |
| sglang_w4a_df16 | long_c1 | True | 145.4 | 152.53 | 234.15 | 15.16 | 16.44 | 5.84 | 869.86 |
| sglang_w4a_df16 | gsm8k_think_c1 | True | 416.4 | 62.81 | 67.16 | 15.07 | 16.45 | 2.07 | 590.99 |
| nano_def | warmup | True | 460.8 | 67.36 | 91.60 | 6.47 | 7.39 | 6.47 | 267.29 |
| nano_def | alpaca_c1 | True | 159.9 | 33.55 | 36.49 | 6.12 | 6.32 | 6.13 | 1595.50 |
| nano_def | alpaca_c4 | True | 525.1 | 46.31 | 72.12 | 6.49 | 7.57 | 6.61 | 1741.03 |
| nano_def | alpaca_c16 | True | 1640.4 | 71.83 | 96.62 | 7.66 | 36.60 | 8.41 | 2202.80 |
| nano_def | alpaca_c64 | True | 3648.5 | 105.39 | 297.24 | 13.97 | 38.81 | 15.98 | 4100.22 |
| nano_def | humaneval_c1 | True | 157.8 | 38.46 | 43.79 | 6.13 | 6.31 | 6.13 | 1022.62 |
| nano_def | humaneval_c4 | True | 508.9 | 44.41 | 81.64 | 6.49 | 36.06 | 6.86 | 1160.22 |
| nano_def | humaneval_c16 | True | 1567.9 | 59.88 | 238.59 | 7.71 | 38.01 | 9.18 | 2044.41 |
| nano_def | humaneval_c64 | True | 3387.7 | 95.10 | 311.19 | 14.05 | 44.26 | 15.90 | 3462.02 |
| nano_def | gsm8k_c1 | True | 159.6 | 36.54 | 39.43 | 6.13 | 6.30 | 6.13 | 1599.65 |
| nano_def | gsm8k_c16 | True | 1768.3 | 102.13 | 169.77 | 7.68 | 36.76 | 8.21 | 2219.89 |
| nano_def | long_c1 | True | 139.8 | 116.63 | 214.35 | 6.15 | 6.56 | 6.15 | 874.74 |
| nano_def | long_c16 | True | 731.0 | 212.94 | 1743.63 | 8.16 | 116.11 | 18.49 | 2533.27 |
| nano_def | gsm8k_think_c1 | True | 159.9 | 35.66 | 40.81 | 6.13 | 6.31 | 6.13 | 1599.66 |
| nano_def | gsm8k_think_c16 | True | 1939.4 | 136.47 | 171.47 | 7.69 | 8.14 | 7.71 | 2103.55 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_def | 159.9 | - | 6.12 | 6.13 | 33.5 | - | - | - |
| alpaca_c1 | sglang_w4a | 156.1 | - | 6.20 | 6.20 | 50.5 | - | - | - |
| alpaca_c1 | sglang_w4a_df16 | 191.8 | 1.23x | 15.05 | 4.80 | 59.1 | 3.06 | log, 45 lines | - |
| alpaca_c1 | sglang_w4a_df8 | 201.1 | 1.29x | 13.78 | 4.61 | 57.5 | 2.94 | log, 47 lines | - |
| alpaca_c1 | sglang_w4a_nextn | 183.0 | 1.17x | 13.75 | 5.18 | 61.6 | 2.67 | log, 51 lines | - |
| alpaca_c1 | vllm_w4a | 151.4 | - | 6.41 | 6.41 | 48.4 | - | - | - |
| alpaca_c1 | vllm_w4a_df15 | 221.3 | 1.46x | 12.90 | 4.17 | 68.8 | 3.05 | 1795 | 0.74 0.47 0.31 0.19 0.12 0.08 0.05 0.03 |
| alpaca_c1 | vllm_w4a_df7 | 243.1 | 1.61x | 11.30 | 3.80 | 67.6 | 2.95 | 1846 | 0.74 0.46 0.30 0.19 0.12 0.08 0.06 |
| alpaca_c1 | vllm_w4a_mtp1 | 206.2 | 1.36x | 8.28 | 4.59 | 58.1 | 1.80 | 3009 | 0.80 |
| alpaca_c1 | vllm_w4a_mtp2 | 220.4 | 1.46x | 10.05 | 4.17 | 61.4 | 2.34 | 2310 | 0.79 0.55 |
| alpaca_c1 | vllm_w4a_mtp3 | 213.1 | 1.41x | 11.83 | 4.37 | 62.9 | 2.67 | 2029 | 0.78 0.54 0.36 |
| alpaca_c16 | nano_def | 1640.4 | - | 7.66 | 8.41 | 71.8 | - | - | - |
| alpaca_c16 | sglang_w4a | 1408.0 | - | 7.95 | 9.46 | 100.3 | - | - | - |
| alpaca_c16 | sglang_w4a_df8 | 1079.7 | 0.77x | 29.51 | 10.14 | 723.5 | 3.18 | log, 10 lines | - |
| alpaca_c16 | sglang_w4a_nextn | 1170.9 | 0.83x | 22.82 | 10.72 | 112.3 | 2.72 | log, 9 lines | - |
| alpaca_c16 | vllm_w4a | 1451.0 | - | 8.08 | 9.38 | 106.6 | - | - | - |
| alpaca_c16 | vllm_w4a_df15 | 1083.9 | 0.75x | 41.55 | 12.94 | 153.9 | 3.36 | 3829 | 0.74 0.49 0.31 0.20 0.15 0.11 0.08 0.06 |
| alpaca_c16 | vllm_w4a_df7 | 1452.7 | 1.00x | 24.92 | 9.49 | 113.3 | 3.21 | 4010 | 0.75 0.51 0.33 0.22 0.17 0.13 0.10 |
| alpaca_c16 | vllm_w4a_mtp1 | 1601.5 | 1.10x | 11.32 | 8.26 | 128.6 | 1.81 | 6978 | 0.81 |
| alpaca_c16 | vllm_w4a_mtp2 | 1664.3 | 1.15x | 14.66 | 7.95 | 132.7 | 2.37 | 5385 | 0.79 0.58 |
| alpaca_c16 | vllm_w4a_mtp3 | 1673.5 | 1.15x | 18.60 | 7.99 | 128.5 | 2.74 | 4626 | 0.79 0.57 0.38 |
| alpaca_c16s | vllm_w4a | 1393.8 | - | 8.35 | 9.71 | 109.8 | - | - | - |
| alpaca_c16s | vllm_w4a_df15 | 1011.4 | 0.73x | 43.53 | 14.05 | 154.1 | 3.22 | 3918 | 0.73 0.47 0.30 0.20 0.14 0.10 0.07 0.05 |
| alpaca_c16s | vllm_w4a_df7 | 1379.3 | 0.99x | 26.00 | 9.40 | 145.5 | 3.12 | 4041 | 0.73 0.48 0.32 0.21 0.15 0.12 0.10 |
| alpaca_c16s | vllm_w4a_mtp3 | 1538.6 | 1.10x | 19.32 | 8.90 | 136.6 | 2.68 | 4709 | 0.77 0.55 0.37 |
| alpaca_c1s | vllm_w4a | 138.7 | - | 6.50 | 6.50 | 50.2 | - | - | - |
| alpaca_c1s | vllm_w4a_df15 | 220.9 | 1.59x | 13.18 | 4.04 | 70.5 | 3.11 | 1751 | 0.74 0.47 0.30 0.20 0.13 0.09 0.06 0.04 |
| alpaca_c1s | vllm_w4a_df7 | 246.7 | 1.78x | 11.48 | 3.60 | 69.3 | 3.04 | 1850 | 0.75 0.49 0.31 0.20 0.13 0.09 0.07 |
| alpaca_c1s | vllm_w4a_mtp3 | 205.1 | 1.48x | 11.94 | 4.60 | 66.4 | 2.60 | 2070 | 0.75 0.52 0.34 |
| alpaca_c4 | nano_def | 525.1 | - | 6.49 | 6.61 | 46.3 | - | - | - |
| alpaca_c4 | sglang_w4a | 495.2 | - | 6.64 | 6.96 | 57.6 | - | - | - |
| alpaca_c4 | sglang_w4a_df8 | 614.9 | 1.24x | 16.83 | 6.01 | 73.5 | 3.10 | log, 11 lines | - |
| alpaca_c4 | sglang_w4a_nextn | 570.3 | 1.15x | 15.25 | 6.27 | 74.0 | 2.69 | log, 14 lines | - |
| alpaca_c4 | vllm_w4a | 488.9 | - | 6.79 | 6.95 | 61.2 | - | - | - |
| alpaca_c4 | vllm_w4a_df15 | 612.8 | 1.25x | 17.62 | 6.26 | 92.9 | 3.16 | 1661 | 0.73 0.48 0.29 0.19 0.13 0.09 0.06 0.04 |
| alpaca_c4 | vllm_w4a_df7 | 725.1 | 1.48x | 13.26 | 4.95 | 92.5 | 3.06 | 1702 | 0.74 0.49 0.30 0.21 0.15 0.11 0.08 |
| alpaca_c4 | vllm_w4a_mtp1 | 641.3 | 1.31x | 8.89 | 5.41 | 75.1 | 1.80 | 2883 | 0.80 |
| alpaca_c4 | vllm_w4a_mtp2 | 682.9 | 1.40x | 10.97 | 5.18 | 78.0 | 2.37 | 2202 | 0.79 0.58 |
| alpaca_c4 | vllm_w4a_mtp3 | 681.4 | 1.39x | 12.85 | 5.24 | 78.8 | 2.69 | 1935 | 0.79 0.54 0.36 |
| alpaca_c64 | nano_def | 3648.5 | - | 13.97 | 15.98 | 105.4 | - | - | - |
| alpaca_c64 | sglang_w4a | 713.1 | - | 53.16 | 58.18 | 5849.2 | - | - | - |
| alpaca_c64 | sglang_w4a_df8 | 1110.8 | 1.56x | 29.90 | 10.61 | 9644.0 | 3.04 | log, 38 lines | - |
| alpaca_c64 | sglang_w4a_nextn | 1309.5 | 1.84x | 27.79 | 13.34 | 7392.9 | 2.69 | log, 29 lines | - |
| alpaca_c64 | vllm_w4a | 3059.0 | - | 14.66 | 19.32 | 155.5 | - | - | - |
| alpaca_c64 | vllm_w4a_df15 | 1092.7 | 0.36x | 67.88 | 22.24 | 7253.1 | 3.12 | 17381 | 0.74 0.47 0.30 0.19 0.13 0.09 0.06 0.04 |
| alpaca_c64 | vllm_w4a_df7 | 2080.7 | 0.68x | 72.99 | 25.14 | 926.3 | 3.03 | 17958 | 0.74 0.48 0.31 0.20 0.14 0.10 0.07 |
| alpaca_c64 | vllm_w4a_mtp1 | 3255.3 | 1.06x | 24.76 | 18.17 | 171.8 | 1.80 | 29974 | 0.80 |
| alpaca_c64 | vllm_w4a_mtp2 | 3271.5 | 1.07x | 35.02 | 17.80 | 202.5 | 2.35 | 22951 | 0.79 0.56 |
| alpaca_c64 | vllm_w4a_mtp3 | 3224.3 | 1.05x | 44.28 | 17.86 | 195.5 | 2.69 | 20130 | 0.78 0.55 0.36 |
| gsm8k_c1 | nano_def | 159.6 | - | 6.13 | 6.13 | 36.5 | - | - | - |
| gsm8k_c1 | sglang_w4a | 155.9 | - | 6.21 | 6.21 | 54.6 | - | - | - |
| gsm8k_c1 | sglang_w4a_df16 | 403.2 | 2.59x | 15.09 | 2.12 | 65.2 | 6.91 | log, 21 lines | - |
| gsm8k_c1 | sglang_w4a_df8 | 357.4 | 2.29x | 13.68 | 2.42 | 63.1 | 5.42 | log, 26 lines | - |
| gsm8k_c1 | sglang_w4a_nextn | 231.9 | 1.49x | 13.80 | 4.00 | 66.8 | 3.43 | log, 42 lines | - |
| gsm8k_c1 | vllm_w4a | 151.6 | - | 6.41 | 6.41 | 49.2 | - | - | - |
| gsm8k_c1 | vllm_w4a_df15 | 460.9 | 3.04x | 12.93 | 1.81 | 70.3 | 6.89 | 840 | 0.92 0.79 0.66 0.58 0.50 0.44 0.36 0.32 |
| gsm8k_c1 | vllm_w4a_df7 | 427.0 | 2.82x | 11.33 | 2.00 | 69.0 | 5.52 | 1049 | 0.92 0.82 0.71 0.63 0.55 0.48 0.41 |
| gsm8k_c1 | vllm_w4a_mtp1 | 220.9 | 1.46x | 8.30 | 4.26 | 61.1 | 1.94 | 2953 | 0.94 |
| gsm8k_c1 | vllm_w4a_mtp2 | 257.8 | 1.70x | 10.07 | 3.62 | 61.8 | 2.77 | 2070 | 0.94 0.83 |
| gsm8k_c1 | vllm_w4a_mtp3 | 270.8 | 1.79x | 11.85 | 3.45 | 63.0 | 3.45 | 1668 | 0.94 0.82 0.69 |
| gsm8k_c16 | nano_def | 1768.3 | - | 7.68 | 8.21 | 102.1 | - | - | - |
| gsm8k_c16 | sglang_w4a | 1625.1 | - | 7.95 | 8.96 | 131.6 | - | - | - |
| gsm8k_c16 | sglang_w4a_df8 | 1870.6 | 1.15x | 30.33 | 5.79 | 296.4 | 5.55 | log, 7 lines | - |
| gsm8k_c16 | sglang_w4a_nextn | 1784.3 | 1.10x | 22.70 | 7.98 | 114.7 | 3.45 | log, 8 lines | - |
| gsm8k_c16 | vllm_w4a | 1611.7 | - | 8.11 | 9.00 | 146.3 | - | - | - |
| gsm8k_c16 | vllm_w4a_df15 | 2088.8 | 1.30x | 41.59 | 6.26 | 188.8 | 7.14 | 2176 | 0.91 0.79 0.68 0.60 0.52 0.45 0.39 0.34 |
| gsm8k_c16 | vllm_w4a_df7 | 2360.2 | 1.46x | 25.17 | 5.70 | 158.9 | 5.60 | 2762 | 0.92 0.82 0.72 0.64 0.57 0.50 0.43 |
| gsm8k_c16 | vllm_w4a_mtp1 | 2012.5 | 1.25x | 11.37 | 7.09 | 143.4 | 1.94 | 7905 | 0.94 |
| gsm8k_c16 | vllm_w4a_mtp2 | 2100.7 | 1.30x | 14.64 | 6.73 | 146.5 | 2.77 | 5571 | 0.94 0.84 |
| gsm8k_c16 | vllm_w4a_mtp3 | 2217.3 | 1.38x | 18.70 | 6.33 | 137.2 | 3.45 | 4458 | 0.93 0.83 0.70 |
| gsm8k_think_c1 | nano_def | 159.9 | - | 6.13 | 6.13 | 35.7 | - | - | - |
| gsm8k_think_c1 | sglang_w4a | 156.4 | - | 6.21 | 6.21 | 54.0 | - | - | - |
| gsm8k_think_c1 | sglang_w4a_df16 | 416.4 | 2.66x | 15.07 | 2.07 | 62.8 | 7.11 | log, 22 lines | - |
| gsm8k_think_c1 | sglang_w4a_df8 | 361.6 | 2.31x | 13.63 | 2.50 | 60.7 | 5.43 | log, 28 lines | - |
| gsm8k_think_c1 | sglang_w4a_nextn | 235.6 | 1.51x | 13.76 | 3.92 | 65.4 | 3.43 | log, 45 lines | - |
| gsm8k_think_c1 | vllm_w4a | 151.9 | - | 6.39 | 6.41 | 49.5 | - | - | - |
| gsm8k_think_c1 | vllm_w4a_df15 | 481.3 | 3.17x | 12.94 | 1.67 | 70.1 | 7.20 | 868 | 0.87 0.73 0.65 0.58 0.52 0.46 0.40 0.35 |
| gsm8k_think_c1 | vllm_w4a_df7 | 428.6 | 2.82x | 11.34 | 2.02 | 68.4 | 5.47 | 1133 | 0.89 0.77 0.68 0.62 0.56 0.50 0.44 |
| gsm8k_think_c1 | vllm_w4a_mtp1 | 222.4 | 1.46x | 8.30 | 4.26 | 60.7 | 1.94 | 3155 | 0.94 |
| gsm8k_think_c1 | vllm_w4a_mtp2 | 260.6 | 1.72x | 10.07 | 3.58 | 61.1 | 2.78 | 2206 | 0.94 0.85 |
| gsm8k_think_c1 | vllm_w4a_mtp3 | 275.2 | 1.81x | 11.82 | 3.33 | 63.8 | 3.49 | 1765 | 0.93 0.83 0.72 |
| gsm8k_think_c16 | nano_def | 1939.4 | - | 7.69 | 7.71 | 136.5 | - | - | - |
| gsm8k_think_c16 | sglang_w4a | 1837.7 | - | 7.97 | 8.00 | 183.1 | - | - | - |
| gsm8k_think_c16 | sglang_w4a_df8 | 1919.9 | 1.04x | 30.11 | 5.58 | 359.6 | 5.54 | log, 7 lines | - |
| gsm8k_think_c16 | sglang_w4a_nextn | 1812.9 | 0.99x | 22.65 | 7.89 | 124.3 | 3.51 | log, 8 lines | - |
| gsm8k_think_c16 | vllm_w4a | 1821.4 | - | 8.12 | 8.15 | 165.6 | - | - | - |
| gsm8k_think_c16 | vllm_w4a_df15 | 2180.6 | 1.20x | 41.80 | 5.95 | 168.7 | 7.23 | 2303 | 0.87 0.74 0.65 0.58 0.53 0.48 0.42 0.36 |
| gsm8k_think_c16 | vllm_w4a_df7 | 2440.2 | 1.34x | 25.14 | 5.45 | 158.3 | 5.58 | 2958 | 0.90 0.78 0.70 0.63 0.58 0.52 0.46 |
| gsm8k_think_c16 | vllm_w4a_mtp1 | 2094.2 | 1.15x | 11.44 | 6.91 | 190.9 | 1.95 | 8396 | 0.95 |
| gsm8k_think_c16 | vllm_w4a_mtp2 | 2289.0 | 1.26x | 14.74 | 6.28 | 196.3 | 2.79 | 5878 | 0.94 0.85 |
| gsm8k_think_c16 | vllm_w4a_mtp3 | 2363.8 | 1.30x | 18.75 | 5.92 | 144.5 | 3.51 | 4680 | 0.94 0.84 0.73 |
| humaneval_c1 | nano_def | 157.8 | - | 6.13 | 6.13 | 38.5 | - | - | - |
| humaneval_c1 | sglang_w4a | 153.5 | - | 6.21 | 6.20 | 57.0 | - | - | - |
| humaneval_c1 | sglang_w4a_df16 | 591.9 | 3.86x | 15.16 | 1.16 | 66.1 | 11.25 | log, 9 lines | - |
| humaneval_c1 | sglang_w4a_df8 | 429.9 | 2.80x | 13.78 | 1.85 | 64.3 | 6.76 | log, 15 lines | - |
| humaneval_c1 | sglang_w4a_nextn | 239.2 | 1.56x | 13.78 | 3.73 | 68.2 | 3.65 | log, 28 lines | - |
| humaneval_c1 | vllm_w4a | 149.6 | - | 6.41 | 6.41 | 50.0 | - | - | - |
| humaneval_c1 | vllm_w4a_df15 | 672.7 | 4.50x | 12.95 | 0.95 | 71.1 | 11.97 | 333 | 0.97 0.91 0.88 0.84 0.83 0.80 0.74 0.71 |
| humaneval_c1 | vllm_w4a_df7 | 506.3 | 3.38x | 11.35 | 1.48 | 69.0 | 7.18 | 558 | 0.97 0.93 0.91 0.89 0.86 0.83 0.78 |
| humaneval_c1 | vllm_w4a_mtp1 | 219.7 | 1.47x | 8.32 | 4.19 | 59.5 | 1.97 | 2014 | 0.97 |
| humaneval_c1 | vllm_w4a_mtp2 | 257.9 | 1.72x | 10.08 | 3.46 | 64.5 | 2.87 | 1386 | 0.96 0.91 |
| humaneval_c1 | vllm_w4a_mtp3 | 278.6 | 1.86x | 11.86 | 3.16 | 64.1 | 3.70 | 1083 | 0.96 0.91 0.84 |
| humaneval_c16 | nano_def | 1567.9 | - | 7.71 | 9.18 | 59.9 | - | - | - |
| humaneval_c16 | sglang_w4a | 1362.7 | - | 7.99 | 10.71 | 64.8 | - | - | - |
| humaneval_c16 | sglang_w4a_df8 | 2107.1 | 1.55x | 30.15 | 4.97 | 398.9 | 6.83 | log, 5 lines | - |
| humaneval_c16 | sglang_w4a_nextn | 1603.2 | 1.18x | 22.92 | 8.85 | 102.8 | 3.72 | log, 6 lines | - |
| humaneval_c16 | vllm_w4a | 1394.7 | - | 8.13 | 10.27 | 103.0 | - | - | - |
| humaneval_c16 | vllm_w4a_df15 | 2660.2 | 1.91x | 42.06 | 4.52 | 198.8 | 11.19 | 1205 | 0.95 0.87 0.82 0.77 0.74 0.71 0.68 0.66 |
| humaneval_c16 | vllm_w4a_df7 | 2436.1 | 1.75x | 25.05 | 5.44 | 168.4 | 6.89 | 1932 | 0.96 0.92 0.87 0.83 0.80 0.77 0.74 |
| humaneval_c16 | vllm_w4a_mtp1 | 1789.5 | 1.28x | 11.45 | 7.96 | 82.6 | 1.97 | 6740 | 0.97 |
| humaneval_c16 | vllm_w4a_mtp2 | 1939.1 | 1.39x | 14.73 | 7.21 | 133.2 | 2.88 | 4581 | 0.96 0.92 |
| humaneval_c16 | vllm_w4a_mtp3 | 2082.9 | 1.49x | 18.67 | 6.47 | 125.8 | 3.70 | 3572 | 0.96 0.90 0.83 |
| humaneval_c16s | vllm_w4a | 1375.0 | - | 8.35 | 10.49 | 74.6 | - | - | - |
| humaneval_c16s | vllm_w4a_df15 | 2415.5 | 1.76x | 43.95 | 4.76 | 213.9 | 10.31 | 1299 | 0.92 0.84 0.78 0.73 0.69 0.65 0.61 0.59 |
| humaneval_c16s | vllm_w4a_df7 | 2357.0 | 1.71x | 26.34 | 5.41 | 168.9 | 6.63 | 2017 | 0.95 0.89 0.83 0.79 0.76 0.73 0.69 |
| humaneval_c16s | vllm_w4a_mtp3 | 1999.7 | 1.45x | 19.25 | 6.78 | 135.8 | 3.65 | 3635 | 0.95 0.88 0.81 |
| humaneval_c1s | vllm_w4a | 147.9 | - | 6.50 | 6.49 | 51.2 | - | - | - |
| humaneval_c1s | vllm_w4a_df15 | 625.1 | 4.23x | 13.17 | 1.05 | 71.4 | 11.02 | 364 | 0.94 0.88 0.82 0.79 0.76 0.71 0.66 0.64 |
| humaneval_c1s | vllm_w4a_df7 | 489.5 | 3.31x | 11.50 | 1.54 | 70.0 | 6.94 | 588 | 0.96 0.92 0.88 0.85 0.81 0.77 0.74 |
| humaneval_c1s | vllm_w4a_mtp3 | 276.2 | 1.87x | 11.94 | 3.17 | 66.3 | 3.70 | 1089 | 0.96 0.90 0.83 |
| humaneval_c4 | nano_def | 508.9 | - | 6.49 | 6.86 | 44.4 | - | - | - |
| humaneval_c4 | sglang_w4a | 465.1 | - | 6.64 | 7.31 | 61.1 | - | - | - |
| humaneval_c4 | sglang_w4a_df8 | 1087.0 | 2.34x | 16.77 | 2.83 | 79.2 | 6.80 | log, 4 lines | - |
| humaneval_c4 | sglang_w4a_nextn | 683.9 | 1.47x | 15.38 | 4.75 | 81.8 | 3.69 | log, 8 lines | - |
| humaneval_c4 | vllm_w4a | 469.6 | - | 6.80 | 7.36 | 59.9 | - | - | - |
| humaneval_c4 | vllm_w4a_df15 | 1441.2 | 3.07x | 17.70 | 1.79 | 94.4 | 11.20 | 382 | 0.94 0.89 0.84 0.79 0.75 0.72 0.68 0.64 |
| humaneval_c4 | vllm_w4a_df7 | 1231.5 | 2.62x | 13.22 | 2.36 | 90.6 | 6.96 | 606 | 0.96 0.93 0.89 0.85 0.81 0.77 0.75 |
| humaneval_c4 | vllm_w4a_mtp1 | 650.1 | 1.38x | 8.93 | 5.12 | 76.2 | 1.97 | 2121 | 0.97 |
| humaneval_c4 | vllm_w4a_mtp2 | 754.8 | 1.61x | 11.02 | 4.30 | 79.1 | 2.90 | 1458 | 0.97 0.93 |
| humaneval_c4 | vllm_w4a_mtp3 | 815.2 | 1.74x | 12.89 | 3.91 | 82.1 | 3.72 | 1137 | 0.96 0.91 0.84 |
| humaneval_c64 | nano_def | 3387.7 | - | 14.05 | 15.90 | 95.1 | - | - | - |
| humaneval_c64 | sglang_w4a | 717.6 | - | 53.17 | 60.40 | 6446.0 | - | - | - |
| humaneval_c64 | sglang_w4a_df8 | 2162.8 | 3.01x | 30.35 | 4.92 | 4447.7 | 6.82 | log, 11 lines | - |
| humaneval_c64 | sglang_w4a_nextn | 1563.0 | 2.18x | 28.78 | 10.68 | 5788.9 | 3.70 | log, 14 lines | - |
| humaneval_c64 | vllm_w4a | 2706.1 | - | 14.64 | 21.10 | 161.6 | - | - | - |
| humaneval_c64 | vllm_w4a_df15 | 2833.8 | 1.05x | 109.34 | 6.78 | 2904.0 | 11.29 | 3013 | 0.95 0.88 0.83 0.79 0.75 0.72 0.69 0.66 |
| humaneval_c64 | vllm_w4a_df7 | 3323.8 | 1.23x | 120.13 | 14.23 | 756.4 | 6.94 | 4867 | 0.96 0.92 0.88 0.84 0.81 0.78 0.75 |
| humaneval_c64 | vllm_w4a_mtp1 | 2975.9 | 1.10x | 25.43 | 19.21 | 230.2 | 1.97 | 16994 | 0.97 |
| humaneval_c64 | vllm_w4a_mtp2 | 3228.7 | 1.19x | 35.25 | 17.34 | 241.7 | 2.88 | 11651 | 0.96 0.92 |
| humaneval_c64 | vllm_w4a_mtp3 | 3340.8 | 1.23x | 46.84 | 16.61 | 270.7 | 3.72 | 9075 | 0.96 0.91 0.85 |
| long_c1 | nano_def | 139.8 | - | 6.15 | 6.15 | 116.6 | - | - | - |
| long_c1 | sglang_w4a | 136.4 | - | 6.23 | 6.23 | 142.5 | - | - | - |
| long_c1 | sglang_w4a_df16 | 145.4 | 1.07x | 15.16 | 5.84 | 152.5 | 2.77 | log, 29 lines | - |
| long_c1 | sglang_w4a_df8 | 157.8 | 1.16x | 13.72 | 5.15 | 152.1 | 2.75 | log, 28 lines | - |
| long_c1 | sglang_w4a_nextn | 145.9 | 1.07x | 13.80 | 5.64 | 157.9 | 2.51 | log, 31 lines | - |
| long_c1 | vllm_w4a | 132.0 | - | 6.43 | 6.42 | 140.5 | - | - | - |
| long_c1 | vllm_w4a_df15 | 153.0 | 1.16x | 13.56 | 5.22 | 190.4 | 2.67 | 1118 | 0.71 0.42 0.24 0.13 0.08 0.04 0.03 0.01 |
| long_c1 | vllm_w4a_df7 | 174.1 | 1.32x | 11.95 | 4.45 | 156.6 | 2.71 | 1116 | 0.71 0.44 0.25 0.14 0.09 0.05 0.03 |
| long_c1 | vllm_w4a_mtp1 | 158.7 | 1.20x | 8.80 | 5.07 | 149.4 | 1.74 | 1725 | 0.74 |
| long_c1 | vllm_w4a_mtp2 | 164.9 | 1.25x | 10.56 | 4.75 | 149.4 | 2.20 | 1363 | 0.73 0.47 |
| long_c1 | vllm_w4a_mtp3 | 157.0 | 1.19x | 12.34 | 5.06 | 155.7 | 2.44 | 1240 | 0.73 0.45 0.27 |
| long_c16 | nano_def | 731.0 | - | 8.16 | 18.49 | 212.9 | - | - | - |
| long_c16 | sglang_w4a | 662.5 | - | 8.38 | 20.22 | 265.7 | - | - | - |
| long_c16 | sglang_w4a_df8 | 512.9 | 0.77x | 30.20 | 19.39 | 1181.8 | 2.58 | log, 8 lines | - |
| long_c16 | sglang_w4a_nextn | 604.6 | 0.91x | 23.39 | 21.42 | 283.4 | 2.45 | log, 5 lines | - |
| long_c16 | vllm_w4a | 631.8 | - | 8.52 | 22.18 | 270.8 | - | - | - |
| long_c16 | vllm_w4a_df15 | 477.0 | 0.75x | 44.42 | 27.70 | 477.2 | 2.61 | 3005 | 0.70 0.40 0.23 0.13 0.07 0.04 0.02 0.01 |
| long_c16 | vllm_w4a_df7 | 571.9 | 0.91x | 27.94 | 22.64 | 421.9 | 2.61 | 2997 | 0.70 0.41 0.23 0.14 0.07 0.04 0.02 |
| long_c16 | vllm_w4a_mtp1 | 667.9 | 1.06x | 12.93 | 19.42 | 464.3 | 1.73 | 4492 | 0.73 |
| long_c16 | vllm_w4a_mtp2 | 651.6 | 1.03x | 16.48 | 20.11 | 354.0 | 2.18 | 3575 | 0.72 0.46 |
| long_c16 | vllm_w4a_mtp3 | 655.4 | 1.04x | 20.55 | 20.46 | 330.1 | 2.47 | 3226 | 0.73 0.46 0.28 |
| warmup | nano_def | 460.8 | - | 6.47 | 6.47 | 67.4 | - | - | - |
| warmup | sglang_w4a | 228.2 | - | 6.63 | 6.62 | 237.4 | - | - | - |
| warmup | sglang_w4a_df16 | 231.9 | 1.02x | 21.36 | 8.71 | 111.6 | - | - | - |
| warmup | sglang_w4a_df8 | 236.4 | 1.04x | 18.28 | 9.26 | 110.5 | - | - | - |
| warmup | sglang_w4a_nextn | 166.5 | 0.73x | 15.67 | 8.76 | 112.8 | - | - | - |
| warmup | vllm_w4a | 406.8 | - | 6.82 | 6.75 | 97.2 | - | - | - |
| warmup | vllm_w4a | 408.7 | 1.00x | 6.80 | 6.74 | 99.1 | - | - | - |
| warmup | vllm_w4a_df15 | 371.8 | 0.91x | 15.58 | 5.21 | 100.6 | - | - | - |
| warmup | vllm_w4a_df15 | 358.7 | 0.88x | 17.02 | 5.56 | 138.6 | - | - | - |
| warmup | vllm_w4a_df7 | 347.2 | 0.85x | 12.58 | 5.62 | 145.2 | - | - | - |
| warmup | vllm_w4a_df7 | 353.1 | 0.87x | 12.78 | 5.62 | 143.1 | - | - | - |
| warmup | vllm_w4a_mtp1 | 448.9 | 1.10x | 8.85 | 5.01 | 124.4 | - | - | - |
| warmup | vllm_w4a_mtp2 | 451.2 | 1.11x | 10.95 | 4.53 | 124.1 | - | - | - |
| warmup | vllm_w4a_mtp3 | 412.2 | 1.01x | 12.82 | 5.69 | 129.0 | - | - | - |
| warmup | vllm_w4a_mtp3 | 409.4 | 1.01x | 12.94 | 5.74 | 130.0 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_def_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 241 |
| nano_def_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 241 |
| nano_def_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 241 |
| nano_def_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 143 | 241 / 241 |
| nano_def_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 241 / 241 |
| nano_def_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 241 / 241 |
| nano_def_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 241 / 241 |
| nano_def_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 241 / 241 |
| nano_def_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 241 / 241 |
| nano_def_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 241 / 241 |
| nano_def_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 241 / 241 |
| nano_def_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 241 / 241 |
| nano_def_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 241 / 241 |
| nano_def_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 241 / 241 |
| nano_def_spec | 179669 | 17360 | 9.7% | 193 | 908 | 667 | 241 / 241 |

## What each server logged

### nano_def

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23828 blocks (381248 tokens, 11.63 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.31 GiB for 1536 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### sglang_w4a_df16

```text
[2026-11-24 13:32:59] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 13:32:59] Max running requests is reset to 48 for speculative decoding. You can override this by explicitly setting --max-running-requests.
[2026-11-24 13:33:02] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 13:33:20] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 13:33:20] Using triton_attn as multimodal attention backend.
[2026-11-24 13:33:20] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 13:33:25] max_running_requests is capped to 7 by the mamba state cache (max_mamba_cache_size=39, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 13:33:25] Mamba Cache is allocated. max_mamba_cache_size: 39, conv_state size: 0.04GB, ssm_state size: 1.88GB intermediate_ssm_state_cache size: 6.00GB intermediate_conv_window_cache size: 0.05GB 
[2026-11-24 13:33:26] Warmed fused Mamba slot copy kernel in 1458.500 ms
[2026-11-24 13:33:26] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 195028, K size: 2.98 GB, V size: 2.98 GB
[2026-11-24 13:33:27] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 195028, K size: 2.23 GB, V size: 2.23 GB
[2026-11-24 13:33:27] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 13:33:27] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 13:33:27] Overriding draft attention backend to flashinfer.
[2026-11-24 13:33:27] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=9.05 GB
[2026-11-24 13:33:45] Capture target prefill CUDA graph end. elapsed=18.07 s, mem usage=1.65 GB, avail mem=7.40 GB.
[2026-11-24 13:33:45] Capture target verify CUDA graph begin. backend=full, num_tokens_per_req=16, avail mem=7.40 GB
[2026-11-24 13:33:53] Capture target verify CUDA graph end. bs=[1, 2, 3, 4, 5, 6, 7], elapsed=8.56 s, mem usage=0.09 GB, avail mem=7.31 GB.
[2026-11-24 13:33:53] DFLASH draft greedy head folded into the draft cuda graph (tp=1).
[2026-11-24 13:33:53] Capture draft verify CUDA graph begin. backend=full, num_tokens_per_req=16, avail mem=7.31 GB
[2026-11-24 13:33:53] Draft metadata glue graph of
```

### sglang_w4a_df8

```text
[2026-11-24 13:21:16] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 13:21:16] Max running requests is reset to 48 for speculative decoding. You can override this by explicitly setting --max-running-requests.
[2026-11-24 13:21:19] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 13:21:37] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 13:21:37] Using triton_attn as multimodal attention backend.
[2026-11-24 13:21:37] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 13:21:42] DFLASH block size mismatch: using speculative_num_draft_tokens=8 but draft config block_size=16.
[2026-11-24 13:21:42] max_running_requests is capped to 13 by the mamba state cache (max_mamba_cache_size=66, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 13:21:42] Mamba Cache is allocated. max_mamba_cache_size: 66, conv_state size: 0.07GB, ssm_state size: 3.14GB intermediate_ssm_state_cache size: 5.25GB intermediate_conv_window_cache size: 0.05GB 
[2026-11-24 13:21:44] Warmed fused Mamba slot copy kernel in 1475.521 ms
[2026-11-24 13:21:44] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 185147, K size: 2.83 GB, V size: 2.83 GB
[2026-11-24 13:21:44] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 185147, K size: 2.12 GB, V size: 2.12 GB
[2026-11-24 13:21:44] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 13:21:44] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 13:21:44] Overriding draft attention backend to flashinfer.
[2026-11-24 13:21:44] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=9.02 GB
[2026-11-24 13:22:02] Capture target prefill CUDA graph end. elapsed=18.28 s, mem usage=1.64 GB, avail mem=7.38 GB.
[2026-11-24 13:22:02] Capture target verify CUDA graph begin. backend=full, num_tokens_per_req=8, avail mem=7.38 GB
[2026-11-24 13:22:07] Capture target verify CUDA graph end. bs=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13], elapsed=4.48 s, mem usage=0.15 GB, avail mem=7.23 GB.
[2026-11-24 13:22:07] DFLASH draft greedy head folded into the draft cuda graph (tp=1).
[2026-11-24 13:22:07] Capture dr
```

### sglang_w4a

```text
[2026-11-24 12:52:30] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 12:52:37] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 12:52:55] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 12:52:55] Using triton_attn as multimodal attention backend.
[2026-11-24 12:52:55] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 12:53:12] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 12:53:12] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-24 12:53:14] Warmed fused Mamba slot copy kernel in 2028.251 ms
[2026-11-24 12:53:14] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-24 12:53:14] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 12:53:14] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 12:53:14] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-24 13:00:54] Capture target prefill CUDA graph end. elapsed=459.38 s, mem usage=1.13 GB, avail mem=7.85 GB.
[2026-11-24 13:00:54] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.85 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.85 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-24 13:00:54] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-24 13:00:59] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=4.90 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-24 13:00:59] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-24 13:00:59] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
```

### sglang_w4a_nextn

```text
[2026-11-24 13:11:19] Attention backend not specified. Use flashinfer backend by default.
[2026-11-24 13:11:19] Max running requests is reset to 48 for speculative decoding. You can override this by explicitly setting --max-running-requests.
[2026-11-24 13:11:21] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-24 13:11:39] Multimodal attention backend not set. Use triton_attn.
[2026-11-24 13:11:39] Using triton_attn as multimodal attention backend.
[2026-11-24 13:11:39] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-24 13:11:44] max_running_requests is capped to 18 by the mamba state cache (max_mamba_cache_size=91, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-24 13:11:44] Mamba Cache is allocated. max_mamba_cache_size: 91, conv_state size: 0.10GB, ssm_state size: 4.31GB intermediate_ssm_state_cache size: 3.56GB intermediate_conv_window_cache size: 0.04GB 
[2026-11-24 13:11:46] Warmed fused Mamba slot copy kernel in 1458.893 ms
[2026-11-24 13:11:48] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 297715, K size: 4.54 GB, V size: 4.54 GB
[2026-11-24 13:11:48] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 297715, K size: 0.57 GB, V size: 0.57 GB
[2026-11-24 13:11:49] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-24 13:11:49] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-24 13:11:49] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=11.57 GB
[2026-11-24 13:12:07] Capture target prefill CUDA graph end. elapsed=17.97 s, mem usage=1.14 GB, avail mem=10.43 GB.
[2026-11-24 13:12:07] Capture target verify CUDA graph begin. backend=full, num_tokens_per_req=4, avail mem=10.43 GB
[2026-11-24 13:12:34] Capture target verify CUDA graph end. bs=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18], elapsed=27.48 s, mem usage=0.18 GB, avail mem=10.25 GB.
[2026-11-24 13:12:34] Capture draft prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304
```

### vllm_w4a_df15

```text
(APIServer pid=22330) INFO 11-24 12:41:53 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=22330) INFO 11-24 12:41:53 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=22330) INFO 11-24 12:41:57 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=22330) INFO 11-24 12:41:57 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=22330) INFO 11-24 12:41:57 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=22330) INFO 11-24 12:41:57 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=22330) WARNING 11-24 12:41:57 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(APIServer pid=22330) WARNING 11-24 12:41:57 [vllm.py:2310] The dflash draft pass fits at most 128 requests within max_num_batched_tokens=2048. Overriding max_num_active_seqs from 256 to 128.
(EngineCore pid=22481) INFO 11-24 12:42:13 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=15), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=N
(EngineCore pid=22481) INFO 11-24 12:42:18 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=22481) INFO 11-24 12:42:18 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=22481) INFO 11-24 12:42:18 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=22481) INFO 11-24 12:42:18 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=22481) INFO 11-24 12:42:18 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=22481) INFO 11-24 12:42:18 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=22481) INFO 11-24 12:42:21 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=22481) W
```

### vllm_w4a_df7

```text
(APIServer pid=18316) INFO 11-24 12:31:49 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=18316) INFO 11-24 12:31:49 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'dflash', 'mod
(APIServer pid=18316) INFO 11-24 12:31:53 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=18316) INFO 11-24 12:32:07 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=18316) INFO 11-24 12:32:07 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=18316) INFO 11-24 12:32:07 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=18316) WARNING 11-24 12:32:07 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=18568) INFO 11-24 12:32:24 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='dflash', model='/content/p0/q35/models/Qwen3.5-9B-DFlash', num_spec_tokens=7), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=18568) INFO 11-24 12:32:28 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=18568) INFO 11-24 12:32:28 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=18568) INFO 11-24 12:32:28 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=18568) INFO 11-24 12:32:28 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=18568) INFO 11-24 12:32:28 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=18568) INFO 11-24 12:32:28 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=18568) INFO 11-24 12:32:32 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=18568) WARNING 11-24 12:32:32 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_ba
```

### vllm_w4a

```text
(APIServer pid=2015) INFO 11-24 11:49:15 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=2015) INFO 11-24 11:49:41 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=2015) INFO 11-24 11:49:42 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=2015) INFO 11-24 11:49:42 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=2359) INFO 11-24 11:49:59 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=2359) INFO 11-24 11:50:03 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=2359) INFO 11-24 11:50:03 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=2359) INFO 11-24 11:50:03 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=2359) INFO 11-24 11:50:03 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=2359) INFO 11-24 11:50:03 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=2359) INFO 11-24 11:50:14 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=2359) INFO 11-24 11:50:14 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=2359) INFO 11-24 11:50:14 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=2359) INFO 11-24 11:52:07 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=2359) INFO 11-24 11:52:07 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=2359) INFO 11-24 11:52:07 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=2359) INFO 11-24 11:52:07 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=2359) INFO 11-24 11:52:07 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=2359) INFO 11-24 11:52:27 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  6.19it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.42it/s]
Capturing CUDA grap
```

### vllm_w4a_mtp1

```text
(APIServer pid=7722) INFO 11-24 12:04:41 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=7722) INFO 11-24 12:04:41 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_spe
(APIServer pid=7722) INFO 11-24 12:04:45 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=7722) INFO 11-24 12:04:59 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=7722) INFO 11-24 12:04:59 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=7722) INFO 11-24 12:04:59 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=7722) WARNING 11-24 12:04:59 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=7983) INFO 11-24 12:05:16 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=1), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None
(EngineCore pid=7983) INFO 11-24 12:05:20 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=7983) INFO 11-24 12:05:20 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=7983) INFO 11-24 12:05:20 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=7983) INFO 11-24 12:05:20 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=7983) INFO 11-24 12:05:20 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=7983) INFO 11-24 12:05:20 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=7983) INFO 11-24 12:05:28 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=7983) INFO 11-24 12:05:28 [interface.py:1144] Padding mamba page size by 9.09% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=7983) INFO 11-24 12:05:28 [uti
```

### vllm_w4a_mtp2

```text
(APIServer pid=11167) INFO 11-24 12:13:31 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11167) INFO 11-24 12:13:31 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=11167) INFO 11-24 12:13:35 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11167) WARNING 11-24 12:13:35 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=11167) INFO 11-24 12:13:35 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=11167) INFO 11-24 12:13:35 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11167) INFO 11-24 12:13:35 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=11167) WARNING 11-24 12:13:35 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=11322) INFO 11-24 12:13:52 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=2), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=11322) INFO 11-24 12:13:56 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11322) INFO 11-24 12:13:56 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11322) INFO 11-24 12:13:56 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11322) INFO 11-24 12:13:56 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=11322) INFO 11-24 12:13:56 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11322) INFO 11-24 12:13:56 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11322) INFO 11-24 12:14:02 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore
```

### vllm_w4a_mtp3

```text
(APIServer pid=14323) INFO 11-24 12:21:36 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=14323) INFO 11-24 12:21:36 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'speculative_config': {'method': 'mtp', 'num_sp
(APIServer pid=14323) INFO 11-24 12:21:39 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=14323) WARNING 11-24 12:21:40 [config.py:94] Enabling num_speculative_tokens > 1 will run multiple times of forward on same MTP layer,which may result in lower acceptance rate
(APIServer pid=14323) INFO 11-24 12:21:40 [speculative.py:1478] Overriding draft model max model len from 262144 to 8192
(APIServer pid=14323) INFO 11-24 12:21:40 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=14323) INFO 11-24 12:21:40 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(APIServer pid=14323) WARNING 11-24 12:21:40 [vllm.py:2282] max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings. This may lead to suboptimal performance. Consider increasing max_num_batched_tokens to accommodate the additional draft token slots, or decrease num_speculative_tokens.
(EngineCore pid=14475) INFO 11-24 12:21:56 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=SpeculativeConfig(method='mtp', model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', num_spec_tokens=3), tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=Non
(EngineCore pid=14475) INFO 11-24 12:22:00 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=14475) INFO 11-24 12:22:00 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=14475) INFO 11-24 12:22:00 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=14475) INFO 11-24 12:22:00 [qwen_gdn_linear_attn.py:891] GDN spec decode kernel: cuda
(EngineCore pid=14475) INFO 11-24 12:22:00 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=14475) INFO 11-24 12:22:00 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=14475) INFO 11-24 12:22:07 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore
```


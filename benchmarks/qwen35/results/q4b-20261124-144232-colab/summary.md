# Run q4b-20261124-144232-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 68 |
| install_venv | 0 | 95 |
| download_w4a | 0 | 107 |
| download_bf16 | 0 | 108 |
| nano_deps | 0 | 15 |
| tests | 1 | 398 |
| serve | 0 | 1014 |
| environment | 0 | 5 |

## Tests on the GPU

```text
2 failed, 106 passed in 396.21s (0:06:36)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_df15 | warmup | True | 415.2 | 77.60 | 177.91 | 0.05 | 56.65 | 4.95 | 263.54 |
| nano_df15 | alpaca_c1 | True | 237.7 | 33.67 | 44.20 | 0.05 | 12.87 | 3.89 | 1015.12 |
| nano_df15 | alpaca_c4 | True | 777.0 | 65.06 | 95.51 | 0.06 | 41.13 | 4.65 | 1169.83 |
| nano_df15 | alpaca_c16 | True | 1770.9 | 78.98 | 108.85 | 0.05 | 59.31 | 7.66 | 1783.39 |
| nano_df15 | alpaca_c64 | True | 3589.3 | 125.05 | 307.19 | 0.06 | 83.57 | 16.22 | 4105.06 |
| nano_df15 | humaneval_c1 | True | 664.2 | 44.74 | 48.22 | 0.06 | 14.24 | 1.14 | 222.64 |
| nano_df15 | humaneval_c4 | True | 1596.5 | 78.84 | 125.93 | 0.05 | 53.32 | 1.70 | 387.29 |
| nano_df15 | humaneval_c16 | True | 2938.2 | 155.78 | 288.53 | 0.05 | 93.34 | 4.06 | 1017.68 |
| nano_df15 | humaneval_c64 | True | 4508.3 | 200.49 | 274.98 | 0.05 | 138.92 | 11.51 | 2683.33 |
| nano_df15 | gsm8k_c1 | True | 460.2 | 36.71 | 45.96 | 0.05 | 14.39 | 2.03 | 505.78 |
| nano_df15 | gsm8k_c16 | True | 2748.0 | 90.98 | 177.81 | 0.06 | 63.28 | 4.99 | 1347.82 |
| nano_df15 | long_c1 | True | 174.1 | 121.19 | 219.38 | 0.07 | 13.59 | 4.71 | 699.07 |
| nano_df15 | long_c16 | True | 701.0 | 263.52 | 1925.68 | 0.14 | 149.67 | 19.38 | 2581.75 |
| nano_df15 | gsm8k_think_c1 | True | 468.3 | 35.89 | 38.46 | 0.05 | 14.37 | 1.90 | 521.34 |
| nano_df15 | gsm8k_think_c16 | True | 2831.6 | 87.69 | 175.46 | 0.05 | 61.00 | 4.84 | 1330.88 |
| nano_df15f | warmup | True | 416.3 | 73.51 | 97.84 | 0.05 | 54.89 | 5.24 | 239.30 |
| nano_df15f | alpaca_c1 | True | 217.6 | 33.57 | 42.91 | 0.07 | 13.82 | 4.32 | 1115.94 |
| nano_df15f | humaneval_c1 | True | 674.2 | 43.98 | 50.00 | 0.05 | 14.38 | 1.09 | 222.48 |
| nano_df15f | gsm8k_c1 | True | 464.4 | 35.57 | 44.61 | 0.05 | 14.21 | 2.01 | 505.14 |
| nano_df15f | long_c1 | True | 162.4 | 121.24 | 219.30 | 0.06 | 13.94 | 5.15 | 752.11 |
| nano_df15f | gsm8k_think_c1 | True | 472.0 | 35.47 | 44.01 | 0.05 | 14.36 | 1.90 | 520.41 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c1 | nano_df15 | 237.7 | - | 0.05 | 3.89 | 33.7 | 2.95 | 1848 | Q16:16 Q10:1224 Q6:613 Q1:40 |
| alpaca_c1 | nano_df15f | 217.6 | - | 0.07 | 4.32 | 33.6 | 3.00 | 1835 | Q16:1839 |
| alpaca_c16 | nano_df15 | 1770.9 | - | 0.05 | 7.66 | 79.0 | 2.69 | 4664 | Q6:192 Q4:4512 Q1:207 |
| alpaca_c4 | nano_df15 | 777.0 | - | 0.06 | 4.65 | 65.1 | 2.92 | 1768 | Q10:23 Q6:1759 Q1:50 |
| alpaca_c64 | nano_df15 | 3589.3 | - | 0.06 | 16.22 | 125.0 | 2.29 | 21079 | Q6:28 Q4:560 Q3:20329 Q2:230 Q1:5955 |
| gsm8k_c1 | nano_df15 | 460.2 | - | 0.05 | 2.03 | 36.7 | 6.89 | 837 | Q16:845 |
| gsm8k_c1 | nano_df15f | 464.4 | - | 0.05 | 2.01 | 35.6 | 6.93 | 832 | Q16:840 |
| gsm8k_c16 | nano_df15 | 2748.0 | - | 0.06 | 4.99 | 91.0 | 4.79 | 3223 | Q16:53 Q10:31 Q6:3171 Q1:28 |
| gsm8k_think_c1 | nano_df15 | 468.3 | - | 0.05 | 1.90 | 35.9 | 6.90 | 901 | Q16:868 Q10:29 Q6:4 |
| gsm8k_think_c1 | nano_df15f | 472.0 | - | 0.05 | 1.90 | 35.5 | 6.98 | 891 | Q16:891 |
| gsm8k_think_c16 | nano_df15 | 2831.6 | - | 0.05 | 4.84 | 87.7 | 4.72 | 3484 | Q16:50 Q10:48 Q6:3417 Q1:28 |
| humaneval_c1 | nano_df15 | 664.2 | - | 0.06 | 1.14 | 44.7 | 11.40 | 351 | Q16:302 Q10:70 |
| humaneval_c1 | nano_df15f | 674.2 | - | 0.05 | 1.09 | 44.0 | 11.75 | 341 | Q16:362 |
| humaneval_c16 | nano_df15 | 2938.2 | - | 0.05 | 4.06 | 155.8 | 11.09 | 1215 | Q16:1245 Q1:27 |
| humaneval_c4 | nano_df15 | 1596.5 | - | 0.05 | 1.70 | 78.8 | 11.11 | 385 | Q16:403 Q1:3 |
| humaneval_c64 | nano_df15 | 4508.3 | - | 0.05 | 11.51 | 200.5 | 5.62 | 5999 | Q16:59 Q10:375 Q6:5503 Q4:128 Q1:202 |
| long_c1 | nano_df15 | 174.1 | - | 0.07 | 4.71 | 121.2 | 2.64 | 1122 | Q16:265 Q10:469 Q6:412 Q1:32 |
| long_c1 | nano_df15f | 162.4 | - | 0.06 | 5.15 | 121.2 | 2.65 | 1126 | Q16:1150 |
| long_c16 | nano_df15 | 701.0 | - | 0.14 | 19.38 | 263.5 | 2.37 | 2659 | Q6:28 Q4:2620 Q3:48 Q1:1402 |
| warmup | nano_df15 | 415.2 | - | 0.05 | 4.95 | 77.6 | - | - | - |
| warmup | nano_df15f | 416.3 | 1.00x | 0.05 | 5.24 | 73.5 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_df15_alpaca_c16 | 1460 | 0 | 0.0% | 0 | 64 | 0 | 128 / 199 |
| nano_df15_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 199 |
| nano_df15_alpaca_c4 | 571 | 0 | 0.0% | 0 | 24 | 0 | 64 / 199 |
| nano_df15_alpaca_c64 | 5877 | 0 | 0.0% | 0 | 256 | 185 | 199 / 199 |
| nano_df15_gsm8k_c16 | 4545 | 0 | 0.0% | 0 | 64 | 64 | 199 / 199 |
| nano_df15_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 24 | 199 / 199 |
| nano_df15_gsm8k_think_c16 | 4669 | 0 | 0.0% | 0 | 64 | 64 | 199 / 199 |
| nano_df15_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 24 | 199 / 199 |
| nano_df15_humaneval_c16 | 10753 | 0 | 0.0% | 0 | 65 | 65 | 199 / 199 |
| nano_df15_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 25 | 199 / 199 |
| nano_df15_humaneval_c4 | 3281 | 64 | 2.0% | 4 | 24 | 24 | 199 / 199 |
| nano_df15_humaneval_c64 | 26896 | 16064 | 59.7% | 112 | 54 | 54 | 199 / 199 |
| nano_df15_long_c16 | 80870 | 704 | 0.9% | 44 | 130 | 130 | 199 / 199 |
| nano_df15_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 50 | 199 / 199 |
| nano_df15_spec | 179669 | 17360 | 9.7% | 193 | 908 | 709 | 199 / 199 |
| nano_df15f_alpaca_c1 | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 199 |
| nano_df15f_gsm8k_c1 | 1717 | 0 | 0.0% | 0 | 24 | 0 | 89 / 199 |
| nano_df15f_gsm8k_think_c1 | 1778 | 0 | 0.0% | 0 | 24 | 0 | 163 / 199 |
| nano_df15f_humaneval_c1 | 3012 | 240 | 8.0% | 15 | 25 | 0 | 65 / 199 |
| nano_df15f_long_c1 | 33302 | 288 | 0.9% | 18 | 50 | 0 | 139 / 199 |
| nano_df15f_spec1 | 40747 | 528 | 1.3% | 33 | 163 | 0 | 163 / 199 |

## What each server logged

### nano_df15

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 199 state checkpoints, 9.55 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 11175 blocks (178800 tokens, 9.55 GiB); 10.47 GiB already on the GPU of 39.49 GiB (PyTorch reserved 9.94, allocated 9.88), activation peak 1.17 GiB for 1536 tokens (allocated before: 9.87 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.9 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 88.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 49.1 s
```

### nano_df15f

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 199 state checkpoints, 9.55 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 11175 blocks (178800 tokens, 9.55 GiB); 10.47 GiB already on the GPU of 39.49 GiB (PyTorch reserved 9.94, allocated 9.88), activation peak 1.17 GiB for 1536 tokens (allocated before: 9.87 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [16] tokens in 4.7 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [16] tokens, in 1.0 s
```


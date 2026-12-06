# Run q4k-20261125-183716-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_dflash | 0 | 45 |
| download_w4a | 0 | 81 |
| download_bf16 | 0 | 88 |
| install_venv | 0 | 505 |
| nano_deps | 0 | 14 |
| tests | 0 | 418 |
| serve | 0 | 1283 |
| environment | 0 | 4 |

## Tests on the GPU

```text
44 passed in 415.30s (0:06:55)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q4k | warmup | True | 463.1 | 63.49 | 170.27 | 0.05 | 51.57 | 4.51 | 238.83 |
| nano_q4k | alpaca_c1s | True | 322.1 | 34.09 | 40.34 | 0.06 | 9.14 | 2.90 | 746.04 |
| nano_q4k | alpaca_c16s | True | 1891.2 | 74.64 | 104.30 | 0.06 | 57.34 | 7.25 | 1613.31 |
| nano_q4k | humaneval_c1s | True | 960.7 | 40.19 | 43.21 | 0.05 | 9.05 | 0.74 | 164.14 |
| nano_q4k | humaneval_c16s | True | 2982.4 | 154.86 | 278.51 | 0.05 | 97.01 | 3.94 | 1003.60 |
| nano_q4kp | warmup | True | 494.2 | 70.71 | 93.48 | 5.83 | 6.70 | 5.83 | 248.90 |
| nano_q4kp | alpaca_c1s | True | 159.4 | 33.03 | 36.25 | 6.15 | 6.35 | 6.15 | 1601.33 |
| nano_q4kp | alpaca_c16s | True | 1628.3 | 69.85 | 94.74 | 7.72 | 35.19 | 8.46 | 2214.19 |
| nano_q4kp | humaneval_c1s | True | 157.4 | 37.79 | 48.70 | 6.15 | 6.33 | 6.16 | 1083.58 |
| nano_q4kp | humaneval_c16s | True | 1523.8 | 55.85 | 242.86 | 7.78 | 37.03 | 9.19 | 2074.73 |
| nano_q4kd0 | warmup | True | 500.0 | 62.19 | 113.00 | 0.05 | 51.18 | 4.43 | 207.61 |
| nano_q4kd0 | alpaca_c1s | True | 317.0 | 33.08 | 38.09 | 0.07 | 9.02 | 2.92 | 754.59 |
| nano_q4kd0 | alpaca_c16s | True | 1882.9 | 72.80 | 98.86 | 0.06 | 55.64 | 7.28 | 1628.48 |
| nano_q4kd0 | humaneval_c1s | True | 963.4 | 39.44 | 43.93 | 0.05 | 8.92 | 0.71 | 162.27 |
| nano_q4kd0 | humaneval_c16s | True | 2912.5 | 145.81 | 293.62 | 0.05 | 89.78 | 3.92 | 977.63 |
| nano_q4kd1 | warmup | True | 491.3 | 63.14 | 117.75 | 0.06 | 51.84 | 4.51 | 213.21 |
| nano_q4kd1 | alpaca_c1s | True | 313.9 | 33.55 | 38.44 | 0.07 | 9.09 | 3.10 | 785.45 |
| nano_q4kd1 | alpaca_c16s | True | 1878.6 | 74.21 | 101.46 | 0.10 | 56.59 | 7.31 | 1652.65 |
| nano_q4kd1 | humaneval_c1s | True | 934.6 | 40.18 | 42.79 | 0.05 | 8.99 | 0.76 | 167.93 |
| nano_q4kd1 | humaneval_c16s | True | 2936.8 | 150.15 | 276.03 | 0.05 | 95.07 | 3.98 | 974.42 |

## nano's step trace: nano_q4k (5 sessions, one per workload)

### Session 0

Session: 1.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 48 | 0.49 | 47% | 10.3 | 0.5 / 1.8 | 0 | 3.1 |
| prompt rows 1-256 | 14 | 0.55 | 53% | 39.2 | 39.9 / 43.8 | 421 | 2.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 16 | 11.2 / 0.7 / 55.8 | 25.2 / 9.2 / 50.1 | 5.6 / 9.9 / 10.2 | 1.0 | 42.4 / 41.2 / 52.4 | 3.0 / 2.6 / 6.4 | 87.5 / 62.6 / 164.7 |

### Session 1

Session: 16.96 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1865 | 16.15 | 95% | 8.7 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.81 | 5% | 33.6 | 29.5 / 30.5 | 517 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 24 | 0.7 / 0.6 / 0.7 | 1.9 / 0.7 / 5.8 | 0.1 / 0.1 / 0.1 | 1.0 | 30.8 / 30.6 / 31.5 | 0.4 / 0.3 / 0.4 | 33.8 / 32.4 / 38.1 |

### Session 2

Session: 6.55 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 353 | 4.79 | 73% | 13.6 | 0.6 / 0.7 | 0 | 12.8 |
| prompt rows 1-256 | 43 | 1.71 | 26% | 39.8 | 39.4 / 40.9 | 1,131 | 14.2 |
| 257-896 | 1 | 0.06 | 1% | 55.5 | 40.8 / 40.8 | 329 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 1.9 / 0.7 / 6.7 | 17.0 / 11.1 / 33.4 | 9.4 / 13.3 / 15.2 | 1.0 | 42.9 / 40.7 / 54.7 | 4.7 / 4.6 / 5.7 | 75.9 / 72.6 / 89.7 |

### Session 3

Session: 4.17 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 383 | 3.38 | 81% | 8.8 | 0.4 / 0.6 | 0 | 1.0 |
| prompt rows 1-256 | 24 | 0.79 | 19% | 33.0 | 30.6 / 31.3 | 2,772 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 15 | 1.4 / 1.4 / 1.7 | 4.3 / 4.7 / 5.3 | 0.6 / 0.5 / 0.6 | 1.0 | 31.7 / 31.6 / 32.4 | 0.3 / 0.3 / 0.4 | 38.2 / 38.7 / 39.8 |
| miss | 9 | 1.2 / 1.1 / 1.7 | 4.1 / 5.1 / 5.6 | 0.1 / 0.1 / 0.1 | 1.0 | 32.1 / 31.7 / 35.5 | 0.3 / 0.3 / 0.4 | 37.9 / 38.2 / 41.7 |

### Session 4

Session: 4.45 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 64 | 2.17 | 49% | 33.9 | 1.1 / 1.3 | 0 | 13.4 |
| prompt rows 1-256 | 21 | 1.04 | 23% | 49.4 | 43.1 / 45.2 | 3,228 | 13.2 |
| 257-896 | 15 | 1.10 | 25% | 73.2 | 46.4 / 47.3 | 6,005 | 13.1 |
| 897-2,048 | 1 | 0.15 | 3% | 149.1 | 69.2 / 69.2 | 1,520 | 1.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 3.1 / 2.0 / 8.2 | 36.2 / 27.1 / 71.4 | 17.3 / 0.4 / 35.4 | 1.0 | 80.7 / 70.9 / 148.3 | 14.5 / 11.5 / 19.1 | 151.8 / 147.3 / 186.0 |

## Speculative decoding

Accept length: tokens a cycle yields (accepted drafts + 1). Speedup: tok/s over the same engine's server without a drafter on the same workload. By position: the share of drafts whose token at that depth was accepted; for nano instead its decode rows by the verify length its policy chose (QN: the anchor and N - 1 drafts, Q1 a plain step), and drafts are its cycles.

| workload | server | tok/s | speedup | ITL p50 | TPOT p50 | TTFT p50 | accept length | drafts | by position |
|---|---|---|---|---|---|---|---|---|---|
| alpaca_c16s | nano_q4k | 1891.2 | 1.16x | 0.06 | 7.25 | 74.6 | 2.49 | 4913 | Q10:1 Q6:43 Q4:3328 Q3:1575 Q1:194 |
| alpaca_c16s | nano_q4kd0 | 1882.9 | 1.16x | 0.06 | 7.28 | 72.8 | 2.48 | 4933 | Q10:6 Q6:33 Q4:3189 Q3:1747 Q1:231 |
| alpaca_c16s | nano_q4kd1 | 1878.6 | 1.15x | 0.10 | 7.31 | 74.2 | 2.47 | 4974 | Q10:2 Q6:36 Q4:2981 Q3:1996 Q1:230 |
| alpaca_c16s | nano_q4kp | 1628.3 | - | 7.72 | 8.46 | 69.8 | - | - | - |
| alpaca_c1s | nano_q4k | 322.1 | 2.02x | 0.06 | 2.90 | 34.1 | 2.95 | 1859 | Q16:1482 Q10:383 |
| alpaca_c1s | nano_q4kd0 | 317.0 | 1.99x | 0.07 | 2.92 | 33.1 | 2.89 | 1904 | Q16:1490 Q10:420 Q1:3 |
| alpaca_c1s | nano_q4kd1 | 313.9 | 1.97x | 0.07 | 3.10 | 33.5 | 2.86 | 1927 | Q16:1420 Q10:512 |
| alpaca_c1s | nano_q4kp | 159.4 | - | 6.15 | 6.15 | 33.0 | - | - | - |
| humaneval_c16s | nano_q4k | 2982.4 | 1.96x | 0.05 | 3.94 | 154.9 | 10.53 | 1280 | Q16:1307 Q1:26 |
| humaneval_c16s | nano_q4kd0 | 2912.5 | 1.91x | 0.05 | 3.92 | 145.8 | 10.11 | 1336 | Q16:1362 Q1:26 |
| humaneval_c16s | nano_q4kd1 | 2936.8 | 1.93x | 0.05 | 3.98 | 150.2 | 10.23 | 1323 | Q16:1356 Q1:22 |
| humaneval_c16s | nano_q4kp | 1523.8 | - | 7.78 | 9.19 | 55.9 | - | - | - |
| humaneval_c1s | nano_q4k | 960.7 | 6.10x | 0.05 | 0.74 | 40.2 | 11.13 | 362 | Q16:379 Q10:4 |
| humaneval_c1s | nano_q4kd0 | 963.4 | 6.12x | 0.05 | 0.71 | 39.4 | 11.07 | 364 | Q16:382 Q10:3 |
| humaneval_c1s | nano_q4kd1 | 934.6 | 5.94x | 0.05 | 0.76 | 40.2 | 10.74 | 377 | Q16:393 Q10:5 |
| humaneval_c1s | nano_q4kp | 157.4 | - | 6.15 | 6.16 | 37.8 | - | - | - |
| warmup | nano_q4k | 463.1 | - | 0.05 | 4.51 | 63.5 | - | - | - |
| warmup | nano_q4kd0 | 500.0 | 1.08x | 0.05 | 4.43 | 62.2 | - | - | - |
| warmup | nano_q4kd1 | 491.3 | 1.06x | 0.06 | 4.51 | 63.1 | - | - | - |
| warmup | nano_q4kp | 494.2 | 1.07x | 5.83 | 5.83 | 70.7 | - | - | - |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q4k_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 0 | 104 / 176 |
| nano_q4k_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4k_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 65 | 18 | 176 / 176 |
| nano_q4k_humaneval_c1s | 3012 | 240 | 8.0% | 15 | 25 | 0 | 129 / 176 |
| nano_q4k_specs | 16163 | 240 | 1.5% | 15 | 194 | 18 | 176 / 176 |
| nano_q4kd0_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 0 | 104 / 176 |
| nano_q4kd0_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4kd0_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 65 | 18 | 176 / 176 |
| nano_q4kd0_humaneval_c1s | 3012 | 240 | 8.0% | 15 | 25 | 0 | 129 / 176 |
| nano_q4kd0_specs | 16163 | 240 | 1.5% | 15 | 194 | 18 | 176 / 176 |
| nano_q4kd1_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 0 | 104 / 176 |
| nano_q4kd1_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 176 |
| nano_q4kd1_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 66 | 19 | 176 / 176 |
| nano_q4kd1_humaneval_c1s | 3012 | 240 | 8.0% | 15 | 25 | 0 | 129 / 176 |
| nano_q4kd1_specs | 16163 | 240 | 1.5% | 15 | 195 | 19 | 176 / 176 |
| nano_q4kp_alpaca_c16s | 1460 | 0 | 0.0% | 0 | 64 | 0 | 104 / 232 |
| nano_q4kp_alpaca_c1s | 517 | 0 | 0.0% | 0 | 24 | 0 | 40 / 232 |
| nano_q4kp_humaneval_c16s | 10753 | 0 | 0.0% | 0 | 65 | 0 | 194 / 232 |
| nano_q4kp_humaneval_c1s | 3012 | 240 | 8.0% | 15 | 25 | 0 | 129 / 232 |
| nano_q4kp_specs | 16163 | 240 | 1.5% | 15 | 194 | 0 | 194 / 232 |

## What each server logged

### nano_q4k

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 8.0 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 104.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 4.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 49.5 s
```

### nano_q4kd0

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.1 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4kd1

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.6 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the speculative step's kernels for 1-64 verify rows of [2, 3, 4, 6, 10, 16] tokens in 16.3 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured speculative-cycle CUDA graphs for [1, 2, 4, 8, 16, 24, 32, 48, 64] sequences, verify rows of [2, 3, 4, 6, 10, 16] tokens, in 4.3 s
```

### nano_q4kp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 232 state checkpoints, 11.13 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22842 blocks (365472 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.42), activation peak 0.31 GiB for 1536 tokens (allocated before: 8.42 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 2.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```


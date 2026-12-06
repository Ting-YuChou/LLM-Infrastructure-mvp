# Run s11-20261123-033452-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 85 |
| download_bf16 | 0 | 87 |
| install_venv | 0 | 223 |
| nano_deps | 0 | 14 |
| tests | 0 | 245 |
| serve | 0 | 930 |
| environment | 0 | 4 |

## Tests on the GPU

```text
152 passed, 1 warning in 243.04s (0:04:03)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 528.9 | 637.79 | 1518.22 | 8.01 | 167.53 | 20.31 | 1902.92 |
| nano_w4a | w1_c1 | True | 160.2 | 33.70 | 46.48 | 6.12 | 6.65 | 6.12 | 1594.60 |
| nano_w4a | w1_c4 | True | 586.8 | 74.40 | 83.12 | 6.53 | 7.08 | 6.54 | 1741.20 |
| nano_w4a | w1_c16 | True | 1414.7 | 466.79 | 1306.04 | 8.04 | 44.58 | 8.36 | 2597.77 |
| nano_w4a | w1_c64 | True | 1994.5 | 695.70 | 5224.51 | 15.47 | 172.67 | 33.06 | 9086.83 |
| nano_w4a | w1u_c1 | True | 143.5 | 113.21 | 132.83 | 6.12 | 6.32 | 6.12 | 889.87 |
| nano_w4a | w1u_c16 | True | 846.9 | 510.12 | 1454.44 | 8.03 | 167.95 | 14.46 | 2405.08 |
| nano_w4a | w2b | True | 608.0 | 186.02 | 4799.93 | 9.17 | 186.81 | 17.76 | 2663.62 |
| nano_w4a_mbt8192 | w2b | True | 671.0 | 285.22 | 4447.86 | 9.14 | 372.88 | 14.64 | 2378.96 |
| vllm_w4a | warmup | True | 512.0 | 666.88 | 1508.76 | 8.47 | 138.02 | 20.57 | 1962.24 |
| vllm_w4a | w1_c1 | True | 150.3 | 57.09 | 66.08 | 6.45 | 6.89 | 6.44 | 1700.31 |
| vllm_w4a | w1_c4 | True | 525.7 | 171.30 | 208.11 | 6.93 | 7.27 | 6.93 | 1939.67 |
| vllm_w4a | w1_c16 | True | 1272.4 | 508.57 | 1285.80 | 8.50 | 129.40 | 10.05 | 2936.54 |
| vllm_w4a | w1_c64 | True | 1795.4 | 741.08 | 4153.19 | 16.40 | 154.05 | 35.47 | 9720.48 |
| vllm_w4a | w1u_c1 | True | 134.4 | 132.92 | 143.50 | 6.44 | 6.80 | 6.44 | 950.26 |
| vllm_w4a | w1u_c16 | True | 813.0 | 670.51 | 1492.35 | 8.48 | 137.87 | 14.41 | 2499.34 |
| vllm_w4a | w2b | True | 642.1 | 273.14 | 5030.17 | 9.61 | 156.17 | 15.45 | 2503.51 |

## nano's step trace: nano_w4a_mbt8192 (1 sessions, one per workload)

### Session 0

Session: 36.57 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1459 | 14.01 | 38% | 9.6 | 0.7 / 1.8 | 0 | 15.9 |
| prompt rows 1-256 | 41 | 2.43 | 7% | 59.3 | 41.7 / 45.2 | 10,496 | 11.6 |
| 257-896 | 22 | 1.64 | 4% | 74.7 | 44.9 / 312.1 | 13,057 | 10.6 |
| 897-2,048 | 9 | 0.88 | 2% | 97.5 | 50.7 / 517.7 | 10,524 | 10.4 |
| past 2,048 | 35 | 17.61 | 48% | 503.1 | 390.3 / 632.5 | 217,833 | 9.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 26.0 / 26.7 / 28.2 | 85.9 / 29.0 / 293.6 | 39.6 / 3.7 / 6.0 | 1.0 | 270.6 / 137.8 / 622.8 | 9.5 / 3.3 / 41.6 | 431.6 / 223.3 / 1289.4 |
| miss | 49 | 34.4 / 26.9 / 29.3 | 259.3 / 266.3 / 587.8 | 233.8 / 2.6 / 1178.0 | 1.3 | 1094.2 / 1176.6 / 1816.8 | 5.9 / 3.9 / 8.3 | 1627.7 / 1621.9 / 3082.4 |

## nano's step trace: nano_w4a (8 sessions, one per workload)

### Session 0

Session: 3.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 120 | 0.99 | 26% | 8.3 | 0.5 / 0.6 | 0 | 15.4 |
| prompt rows 1-256 | 1 | 0.02 | 0% | 16.1 | 77.6 / 77.6 | 70 | 15.0 |
| 897-2,048 | 18 | 2.78 | 73% | 154.5 | 103.3 / 104.8 | 32,698 | 8.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 9.3 / 7.2 / 9.5 | 95.3 / 115.6 / 152.8 | 184.8 / 0.5 / 621.2 | 1.4 | 363.6 / 332.3 / 498.2 | 2.3 / 2.3 / 3.6 | 655.2 / 633.1 / 1163.5 |

### Session 1

Session: 15.97 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.62 | 98% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.33 | 2% | 33.4 | 24.3 / 25.4 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.8 / 4.8 / 5.6 | 0.7 / 0.7 / 0.8 | 2.0 / 0.7 / 13.2 | 1.0 | 25.5 / 25.3 / 26.5 | 0.2 / 0.2 / 0.3 | 33.3 / 31.9 / 45.8 |

### Session 2

Session: 6.97 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.67 | 96% | 6.5 | 0.4 / 1.0 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.30 | 4% | 37.2 | 31.4 / 38.1 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 6.0 / 6.1 / 7.2 | 18.0 / 22.8 / 30.1 | 1.5 / 1.8 / 1.8 | 1.0 | 41.0 / 32.1 / 70.3 | 0.7 / 0.7 / 1.1 | 67.1 / 66.5 / 80.5 |

### Session 3

Session: 11.56 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1014 | 8.29 | 72% | 8.2 | 0.5 / 1.7 | 0 | 15.9 |
| prompt rows 1-256 | 7 | 0.59 | 5% | 83.8 | 41.0 / 348.8 | 582 | 5.9 |
| 897-2,048 | 18 | 2.69 | 23% | 149.4 | 103.6 / 105.1 | 32,698 | 8.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 5.3 / 5.0 / 7.9 | 68.4 / 32.8 / 325.2 | 5.9 / 7.1 / 7.9 | 1.0 | 183.8 / 76.9 / 383.5 | 1.6 / 1.7 / 2.2 | 265.0 / 374.2 / 434.0 |
| miss | 32 | 6.8 / 6.6 / 9.3 | 74.1 / 54.3 / 156.0 | 192.3 / 0.4 / 689.9 | 1.4 | 365.5 / 335.1 / 501.6 | 2.1 / 2.3 / 2.8 | 640.8 / 575.6 / 1186.2 |

### Session 4

Session: 32.82 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 959 | 14.81 | 45% | 15.4 | 1.0 / 5.3 | 0 | 62.8 |
| prompt rows 1-256 | 1 | 0.49 | 1% | 487.5 | 37.1 / 37.1 | 16 | 0.0 |
| 257-896 | 1 | 0.09 | 0% | 92.4 | 105.8 / 105.8 | 805 | 63.0 |
| 897-2,048 | 103 | 17.42 | 53% | 169.2 | 101.4 / 104.7 | 199,835 | 48.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.6 / 5.2 / 7.7 | 213.2 / 214.5 / 359.3 | 33.2 / 29.1 / 29.7 | 1.0 | 276.3 / 256.5 / 418.9 | 6.7 / 6.8 / 9.4 | 534.9 / 540.6 / 653.6 |
| miss | 195 | 7.1 / 7.5 / 9.2 | 156.8 / 156.1 / 261.3 | 787.6 / 0.5 / 3361.8 | 1.5 | 407.8 / 339.3 / 507.8 | 5.8 / 6.1 / 8.2 | 1365.1 / 673.2 / 3956.8 |

### Session 5

Session: 8.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.77 | 87% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| 897-2,048 | 10 | 1.14 | 13% | 113.6 | 33.9 / 35.2 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 8.2 / 9.0 / 10.0 | 0.8 / 0.8 / 0.9 | 0.1 / 0.1 / 0.1 | 1.0 | 103.1 / 100.9 / 123.3 | 0.4 / 0.4 / 0.5 | 112.5 / 111.2 / 132.7 |

### Session 6

Session: 9.65 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 488 | 4.04 | 42% | 8.3 | 0.5 / 1.7 | 0 | 15.8 |
| prompt rows 1-256 | 2 | 0.03 | 0% | 16.3 | 79.0 / 79.0 | 131 | 15.0 |
| 897-2,048 | 38 | 5.58 | 58% | 146.9 | 103.2 / 105.2 | 65,405 | 9.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 7.4 / 7.7 / 9.8 | 93.2 / 94.5 / 157.2 | 103.9 / 0.3 / 533.6 | 1.4 | 359.0 / 334.7 / 503.1 | 2.4 / 2.5 / 4.1 | 566.0 / 504.1 / 931.8 |

### Session 7

Session: 40.37 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1396 | 18.78 | 47% | 13.5 | 0.7 / 2.0 | 0 | 15.7 |
| prompt rows 1-256 | 46 | 0.66 | 2% | 14.2 | 36.8 / 44.2 | 11,707 | 14.3 |
| 257-896 | 40 | 1.55 | 4% | 38.9 | 44.9 / 143.8 | 20,359 | 13.6 |
| 897-2,048 | 113 | 19.38 | 48% | 171.5 | 132.7 / 145.6 | 221,892 | 11.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 31.0 / 31.2 / 33.0 | 30.2 / 3.6 / 98.7 | 78.6 / 2.8 / 5.2 | 1.0 | 115.6 / 65.4 / 297.1 | 8.5 / 3.2 / 22.8 | 263.9 / 136.6 / 492.1 |
| miss | 49 | 31.0 / 31.4 / 32.8 | 79.7 / 93.8 / 147.0 | 502.6 / 0.4 / 2638.2 | 3.0 | 641.1 / 719.7 / 734.1 | 2.1 / 1.8 / 3.4 | 1256.6 / 874.2 / 3394.4 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mbt8192_w2b | 835590 | 583680 | 69.9% | 143 | 388 | 154 | 234 / 234 |
| nano_w4a_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 392 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 234 state checkpoints, 11.23 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23056 blocks (368896 tokens, 11.26 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=6274) INFO 11-23 11:59:41 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=6274) INFO 11-23 12:00:05 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=6274) INFO 11-23 12:00:05 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=6274) INFO 11-23 12:00:05 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=6564) INFO 11-23 12:00:22 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=6564) INFO 11-23 12:00:26 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=6564) INFO 11-23 12:00:26 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=6564) INFO 11-23 12:00:26 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=6564) INFO 11-23 12:00:26 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=6564) INFO 11-23 12:00:26 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=6564) INFO 11-23 12:00:31 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=6564) INFO 11-23 12:00:31 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=6564) INFO 11-23 12:00:31 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=6564) INFO 11-23 12:02:20 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=6564) INFO 11-23 12:02:20 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=6564) INFO 11-23 12:02:20 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=6564) INFO 11-23 12:02:40 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.35it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.34it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.52it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<
```


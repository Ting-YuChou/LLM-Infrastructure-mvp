# Run s13-20261123-050015-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| install_venv | 0 | 111 |
| download_w4a | 0 | 113 |
| download_bf16 | 0 | 113 |
| install_sglang | 0 | 123 |
| nano_deps | 0 | 13 |
| serve | 0 | 1160 |
| environment | 0 | 21 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_mp | warmup | True | 536.5 | 662.26 | 1475.47 | 8.01 | 165.87 | 18.69 | 1878.58 |
| nano_w4a_mp | w1_c1 | True | 160.1 | 33.79 | 47.12 | 6.12 | 6.66 | 6.12 | 1595.08 |
| nano_w4a_mp | w1_c4 | True | 591.1 | 59.39 | 72.59 | 6.52 | 7.11 | 6.53 | 1724.90 |
| nano_w4a_mp | w1_c16 | True | 1390.9 | 445.51 | 1294.73 | 8.04 | 38.18 | 8.42 | 2621.59 |
| nano_w4a_mp | w1_c64 | True | 2021.5 | 678.08 | 5015.57 | 15.46 | 170.95 | 33.04 | 8965.92 |
| nano_w4a_mp | w1u_c1 | True | 143.5 | 111.86 | 132.37 | 6.12 | 6.38 | 6.12 | 889.34 |
| nano_w4a_mp | w1u_c16 | True | 860.4 | 664.33 | 1419.34 | 8.03 | 166.50 | 13.36 | 2361.36 |
| nano_w4a_mp | w2b | True | 656.4 | 309.29 | 5128.70 | 9.14 | 183.30 | 14.75 | 2338.17 |
| nano_w4a_mp_mbt8192 | w2b | True | 666.9 | 309.72 | 4850.83 | 9.13 | 214.17 | 14.24 | 2287.29 |
| nano_w4a | w2b | True | 619.4 | 149.30 | 4897.32 | 9.17 | 184.97 | 17.35 | 2565.89 |
| vllm_w4a | warmup | True | 513.3 | 663.35 | 1506.45 | 8.47 | 137.51 | 20.55 | 1957.26 |
| vllm_w4a | w1_c1 | True | 150.4 | 56.52 | 67.30 | 6.45 | 6.66 | 6.44 | 1699.91 |
| vllm_w4a | w1_c4 | True | 524.5 | 175.14 | 214.55 | 6.94 | 7.22 | 6.93 | 1943.95 |
| vllm_w4a | w1_c16 | True | 1273.9 | 508.00 | 1270.73 | 8.50 | 128.68 | 10.03 | 2944.06 |
| vllm_w4a | w1_c64 | True | 1799.0 | 740.15 | 4140.92 | 16.44 | 152.06 | 35.17 | 9708.05 |
| vllm_w4a | w1u_c1 | True | 134.4 | 132.78 | 145.36 | 6.44 | 6.79 | 6.44 | 950.26 |
| vllm_w4a | w1u_c16 | True | 814.9 | 661.36 | 1473.45 | 8.48 | 137.15 | 14.51 | 2495.49 |
| vllm_w4a | w2b | True | 643.6 | 278.27 | 4571.86 | 9.61 | 154.30 | 15.48 | 2507.22 |

## nano's step trace: nano_w4a_mp_mbt8192 (1 sessions, one per workload)

### Session 0

Session: 36.79 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1545 | 15.88 | 43% | 10.3 | 0.7 / 0.7 | 0 | 14.8 |
| prompt rows 1-256 | 78 | 1.73 | 5% | 22.2 | 36.7 / 37.7 | 19,968 | 13.3 |
| 257-896 | 10 | 0.37 | 1% | 37.2 | 39.3 / 40.0 | 5,377 | 11.7 |
| 897-2,048 | 3 | 0.38 | 1% | 127.1 | 41.5 / 564.3 | 4,362 | 10.0 |
| past 2,048 | 35 | 18.42 | 50% | 526.3 | 388.7 / 673.2 | 231,419 | 7.3 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 141 | 26.0 / 26.4 / 28.3 | 96.2 / 13.1 / 351.1 | 59.4 / 1.4 / 6.1 | 1.0 | 239.9 / 75.4 / 700.7 | 25.3 / 1.8 / 46.5 | 446.8 / 117.7 / 1231.5 |
| miss | 51 | 26.4 / 26.4 / 28.4 | 339.9 / 317.9 / 583.3 | 412.1 / 53.6 / 1252.1 | 1.4 | 1189.0 / 1234.8 / 1918.2 | 24.7 / 2.3 / 53.6 | 1992.0 / 1924.6 / 3318.4 |

## nano's step trace: nano_w4a_mp (8 sessions, one per workload)

### Session 0

Session: 3.74 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.00 | 27% | 8.2 | 0.5 / 0.6 | 0 | 15.5 |
| 897-2,048 | 18 | 2.74 | 73% | 152.3 | 103.9 / 104.9 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.1 / 6.0 / 7.7 | 90.9 / 89.5 / 154.9 | 219.6 / 165.4 / 665.4 | 1.4 | 365.4 / 330.5 / 495.4 | 1.8 / 1.9 / 2.6 | 683.8 / 652.1 / 1164.4 |

### Session 1

Session: 15.99 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.63 | 98% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.34 | 2% | 33.8 | 24.6 / 25.4 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.7 / 4.6 / 5.8 | 0.9 / 0.9 / 1.0 | 2.0 / 0.7 / 13.5 | 1.0 | 25.8 / 25.7 / 26.6 | 0.3 / 0.3 / 0.4 | 33.7 / 32.1 / 46.5 |

### Session 2

Session: 6.92 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.67 | 96% | 6.5 | 0.4 / 0.4 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.24 | 4% | 30.5 | 30.3 / 31.8 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.4 / 4.5 / 5.5 | 11.6 / 13.3 / 19.6 | 1.5 / 1.7 / 1.8 | 1.0 | 38.4 / 31.7 / 57.3 | 0.5 / 0.5 / 0.6 | 56.3 / 56.4 / 64.9 |

### Session 3

Session: 11.76 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1014 | 8.25 | 70% | 8.1 | 0.5 / 0.6 | 0 | 15.9 |
| prompt rows 1-256 | 8 | 0.82 | 7% | 102.4 | 32.1 / 349.4 | 512 | 4.0 |
| 897-2,048 | 18 | 2.69 | 23% | 149.2 | 104.2 / 105.2 | 32,768 | 8.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.8 / 4.5 / 6.8 | 110.1 / 36.8 / 284.6 | 4.0 / 5.3 / 5.5 | 1.0 | 232.8 / 330.4 / 387.9 | 2.8 / 1.5 / 2.3 | 354.6 / 356.0 / 433.2 |
| miss | 32 | 5.9 / 5.7 / 7.6 | 74.2 / 46.7 / 155.3 | 222.5 / 166.0 / 662.1 | 1.4 | 371.2 / 332.5 / 498.2 | 1.8 / 1.7 / 2.6 | 675.6 / 654.5 / 1192.4 |

### Session 4

Session: 32.39 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1005 | 15.18 | 47% | 15.1 | 0.9 / 1.3 | 0 | 59.7 |
| prompt rows 1-256 | 4 | 0.16 | 0% | 39.0 | 32.6 / 33.0 | 528 | 5.2 |
| 257-896 | 1 | 0.09 | 0% | 90.8 | 111.8 / 111.8 | 748 | 63.0 |
| 897-2,048 | 106 | 16.96 | 52% | 160.0 | 104.8 / 106.3 | 199,380 | 49.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.1 / 5.1 / 6.7 | 242.2 / 255.6 / 319.5 | 13.2 / 8.5 / 8.9 | 1.0 | 163.8 / 88.9 / 329.4 | 21.2 / 11.1 / 12.3 | 445.4 / 435.4 / 540.4 |
| miss | 195 | 6.2 / 6.3 / 7.8 | 164.8 / 153.1 / 311.9 | 619.7 / 0.4 / 2666.5 | 1.5 | 397.3 / 339.4 / 507.2 | 15.6 / 6.5 / 9.5 | 1203.6 / 668.3 / 3422.6 |

### Session 5

Session: 8.91 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.78 | 87% | 6.1 | 0.4 / 0.4 | 0 | 1.0 |
| 897-2,048 | 10 | 1.13 | 13% | 113.2 | 34.7 / 36.4 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.1 / 7.3 / 9.0 | 0.9 / 1.0 / 1.0 | 0.1 / 0.1 / 0.1 | 1.0 | 103.4 / 101.1 / 124.3 | 0.5 / 0.4 / 0.6 | 112.0 / 110.0 / 132.5 |

### Session 6

Session: 9.50 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.05 | 43% | 8.2 | 0.5 / 0.7 | 0 | 15.8 |
| 897-2,048 | 36 | 5.45 | 57% | 151.3 | 103.9 / 104.8 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.2 / 6.4 / 7.7 | 91.6 / 76.7 / 156.8 | 148.7 / 72.5 / 502.6 | 1.4 | 372.8 / 332.1 / 498.3 | 2.1 / 1.9 / 2.8 | 621.4 / 654.5 / 909.8 |

### Session 7

Session: 37.39 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1457 | 14.99 | 40% | 10.3 | 0.7 / 0.7 | 0 | 15.1 |
| prompt rows 1-256 | 69 | 1.51 | 4% | 21.9 | 37.1 / 38.4 | 17,664 | 13.1 |
| 257-896 | 17 | 0.77 | 2% | 45.5 | 40.3 / 147.5 | 9,225 | 12.8 |
| 897-2,048 | 115 | 20.12 | 54% | 175.0 | 134.1 / 148.6 | 228,093 | 10.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 26.0 / 25.9 / 27.2 | 50.8 / 14.6 / 151.5 | 106.3 / 2.4 / 212.3 | 1.0 | 148.3 / 77.6 / 357.9 | 12.3 / 2.5 / 29.9 | 343.7 / 130.0 / 705.1 |
| miss | 49 | 26.1 / 25.7 / 27.5 | 107.2 / 132.9 / 154.6 | 636.8 / 181.4 / 2505.6 | 3.1 | 686.6 / 718.3 / 729.2 | 3.7 / 2.2 / 4.8 | 1460.3 / 1084.0 / 3333.9 |

## nano's step trace: nano_w4a (1 sessions, one per workload)

### Session 0

Session: 39.61 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1383 | 17.91 | 45% | 13.0 | 0.7 / 1.9 | 0 | 15.7 |
| prompt rows 1-256 | 61 | 0.94 | 2% | 15.4 | 37.0 / 43.4 | 15,616 | 14.2 |
| 257-896 | 41 | 1.73 | 4% | 42.3 | 44.0 / 139.6 | 21,145 | 13.5 |
| 897-2,048 | 110 | 19.02 | 48% | 172.9 | 131.6 / 141.9 | 218,221 | 11.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 25.9 / 26.7 / 27.9 | 28.5 / 14.7 / 101.5 | 70.4 / 2.5 / 4.9 | 1.0 | 108.0 / 65.3 / 269.9 | 7.3 / 3.1 / 20.1 | 240.2 / 123.0 / 469.5 |
| miss | 48 | 27.7 / 27.4 / 29.3 | 90.6 / 96.6 / 153.8 | 548.9 / 0.3 / 2689.7 | 3.0 | 630.9 / 662.2 / 727.0 | 2.1 / 1.8 / 3.4 | 1300.2 / 860.9 / 3494.6 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mp_mbt8192_w2b | 835590 | 574464 | 68.7% | 141 | 389 | 155 | 234 / 234 |
| nano_w4a_mp_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_mp_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_mp_w2b | 835590 | 580608 | 69.5% | 143 | 392 | 392 | 241 / 241 |
| nano_w4a_w2b | 835590 | 580608 | 69.5% | 144 | 391 | 150 | 241 / 241 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23755 blocks (380080 tokens, 11.60 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### nano_w4a_mp_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 234 state checkpoints, 11.23 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23056 blocks (368896 tokens, 11.26 GiB); 8.38 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=5709) INFO 11-23 13:22:38 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=5709) INFO 11-23 13:23:02 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=5709) INFO 11-23 13:23:03 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=5709) INFO 11-23 13:23:03 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=6002) INFO 11-23 13:23:20 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=6002) INFO 11-23 13:23:24 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=6002) INFO 11-23 13:23:24 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=6002) INFO 11-23 13:23:24 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=6002) INFO 11-23 13:23:24 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=6002) INFO 11-23 13:23:24 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=6002) INFO 11-23 13:23:28 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=6002) INFO 11-23 13:23:28 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=6002) INFO 11-23 13:23:28 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=6002) INFO 11-23 13:25:19 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=6002) INFO 11-23 13:25:19 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=6002) INFO 11-23 13:25:19 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=6002) INFO 11-23 13:25:38 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  5.93it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.50it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.56it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<
```


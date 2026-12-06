# Run s16d-20261123-204435-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 91 |
| download_bf16 | 0 | 99 |
| install_venv | 0 | 114 |
| nano_deps | 0 | 14 |
| tests | 1 | 421 |
| serve | 0 | 951 |
| environment | 0 | 5 |

## Tests on the GPU

```text
3 failed, 177 passed in 419.15s (0:06:59)
```

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla1024 | warmup | True | 569.0 | 605.64 | 1375.30 | 8.05 | 151.93 | 17.90 | 1769.48 |
| nano_w4a_mp_fla1024 | w1_c1 | True | 159.3 | 35.24 | 50.63 | 6.14 | 6.59 | 6.15 | 1602.70 |
| nano_w4a_mp_fla1024 | w1_c4 | True | 588.0 | 64.21 | 73.36 | 6.55 | 7.11 | 6.56 | 1737.01 |
| nano_w4a_mp_fla1024 | w1_c16 | True | 1490.6 | 137.22 | 1129.46 | 8.08 | 56.23 | 8.52 | 2449.45 |
| nano_w4a_mp_fla1024 | w1_c64 | True | 2106.5 | 630.46 | 4445.49 | 15.47 | 157.57 | 31.69 | 8570.65 |
| nano_w4a_mp_fla1024 | w1u_c1 | True | 144.4 | 103.30 | 121.12 | 6.14 | 6.55 | 6.15 | 883.57 |
| nano_w4a_mp_fla1024 | w1u_c16 | True | 904.0 | 591.44 | 1321.90 | 8.06 | 151.77 | 13.00 | 2239.12 |
| nano_w4a_mp_fla1024 | w2b | True | 697.7 | 279.99 | 4236.57 | 9.17 | 166.64 | 14.44 | 2223.92 |
| vllm_w4a | warmup | True | 515.4 | 662.52 | 1489.83 | 8.45 | 137.32 | 20.58 | 1949.35 |
| vllm_w4a | w1_c1 | True | 150.7 | 58.40 | 67.21 | 6.42 | 6.80 | 6.42 | 1695.72 |
| vllm_w4a | w1_c4 | True | 523.9 | 180.39 | 224.47 | 6.91 | 7.56 | 6.91 | 1941.88 |
| vllm_w4a | w1_c16 | True | 1272.7 | 507.41 | 1274.60 | 8.49 | 128.94 | 10.03 | 2951.97 |
| vllm_w4a | w1_c64 | True | 1799.0 | 739.15 | 4136.62 | 16.42 | 151.79 | 35.12 | 9700.19 |
| vllm_w4a | w1u_c1 | True | 134.7 | 133.31 | 143.84 | 6.42 | 6.77 | 6.42 | 948.16 |
| vllm_w4a | w1u_c16 | True | 813.6 | 637.33 | 1501.74 | 8.47 | 137.58 | 14.61 | 2489.61 |
| vllm_w4a | w2b | True | 644.5 | 273.29 | 4589.24 | 9.59 | 154.69 | 15.39 | 2501.24 |

## nano's step trace: nano_w4a_mp_fla1024 (8 sessions, one per workload)

### Session 0

Session: 3.52 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 121 | 1.02 | 29% | 8.5 | 0.8 / 0.9 | 0 | 15.5 |
| 897-2,048 | 18 | 2.50 | 71% | 138.7 | 136.5 / 137.7 | 32,768 | 8.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 32 | 6.8 / 6.6 / 8.2 | 79.7 / 71.9 / 135.0 | 210.6 / 150.5 / 635.4 | 1.4 | 333.6 / 302.8 / 453.1 | 2.2 / 2.2 / 3.3 | 632.8 / 594.2 / 1117.3 |

### Session 1

Session: 16.06 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 2550 | 15.69 | 98% | 6.2 | 0.4 / 0.5 | 0 | 1.0 |
| prompt rows 1-256 | 10 | 0.35 | 2% | 35.1 | 25.9 / 29.7 | 160 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 10 | 4.7 / 4.5 / 5.7 | 1.0 / 1.0 / 1.1 | 2.3 / 0.9 / 15.6 | 1.0 | 26.9 / 26.9 / 30.7 | 0.4 / 0.4 / 0.4 | 35.3 / 34.1 / 49.9 |

### Session 2

Session: 6.95 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1020 | 6.70 | 96% | 6.6 | 0.4 / 0.5 | 0 | 4.0 |
| prompt rows 1-256 | 8 | 0.26 | 4% | 32.1 | 31.1 / 33.5 | 256 | 0.5 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 16 | 4.4 / 4.5 / 5.4 | 12.4 / 13.5 / 21.3 | 1.6 / 1.8 / 1.8 | 1.0 | 40.1 / 33.2 / 61.2 | 0.5 / 0.5 / 0.6 | 59.0 / 59.2 / 69.0 |

### Session 3

Session: 10.97 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1014 | 8.32 | 76% | 8.2 | 0.6 / 0.8 | 0 | 15.9 |
| prompt rows 1-256 | 8 | 0.25 | 2% | 31.9 | 32.6 / 34.9 | 512 | 3.6 |
| 897-2,048 | 18 | 2.40 | 22% | 133.2 | 136.3 / 137.6 | 32,768 | 8.4 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 32 | 4.7 / 4.4 / 6.2 | 27.5 / 29.2 / 45.6 | 3.8 / 4.5 / 4.6 | 1.0 | 52.3 / 63.3 / 73.5 | 2.6 / 1.3 / 1.9 | 91.0 / 95.1 / 112.7 |
| miss | 32 | 6.3 / 6.4 / 8.0 | 80.5 / 83.0 / 140.0 | 173.4 / 151.3 / 453.8 | 1.4 | 333.7 / 303.3 / 454.1 | 2.1 / 1.9 / 2.9 | 596.0 / 595.3 / 1006.3 |

### Session 4

Session: 31.08 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1002 | 15.38 | 49% | 15.3 | 1.0 / 1.3 | 0 | 59.6 |
| prompt rows 1-256 | 6 | 0.26 | 1% | 43.2 | 32.8 / 34.0 | 736 | 8.5 |
| 257-896 | 2 | 0.16 | 1% | 79.3 | 112.2 / 112.2 | 1,310 | 63.0 |
| 897-2,048 | 107 | 15.28 | 49% | 142.8 | 140.2 / 141.3 | 198,610 | 50.1 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 61 | 5.1 / 5.1 / 6.9 | 252.1 / 261.0 / 319.5 | 17.1 / 7.9 / 82.3 | 1.0 | 114.9 / 109.3 / 201.4 | 31.3 / 6.3 / 56.5 | 420.5 / 423.3 / 480.8 |
| miss | 195 | 6.5 / 6.7 / 8.3 | 125.5 / 137.1 / 146.9 | 572.7 / 0.4 / 2453.0 | 1.5 | 361.2 / 312.5 / 469.1 | 10.4 / 6.6 / 7.1 | 1076.3 / 619.6 / 2978.0 |

### Session 5

Session: 8.85 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1270 | 7.81 | 88% | 6.1 | 0.4 / 0.5 | 0 | 1.0 |
| 897-2,048 | 10 | 1.04 | 12% | 104.1 | 54.4 / 56.8 | 10,240 | 0.0 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 10 | 7.6 / 8.0 / 11.7 | 1.1 / 1.1 / 1.4 | 0.1 / 0.1 / 0.1 | 1.0 | 93.5 / 91.4 / 112.5 | 0.6 / 0.6 / 0.7 | 103.0 / 101.8 / 120.8 |

### Session 6

Session: 9.04 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 493 | 4.12 | 46% | 8.4 | 0.5 / 0.7 | 0 | 15.8 |
| 897-2,048 | 36 | 4.91 | 54% | 136.5 | 136.3 / 138.7 | 65,536 | 8.8 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| miss | 64 | 6.2 / 6.1 / 7.9 | 81.7 / 56.1 / 141.3 | 140.1 / 60.0 / 485.6 | 1.4 | 337.7 / 304.2 / 454.7 | 2.1 / 1.9 / 2.8 | 567.8 / 582.0 / 851.6 |

### Session 7

Session: 35.18 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1464 | 15.30 | 44% | 10.5 | 0.9 / 1.0 | 0 | 15.0 |
| prompt rows 1-256 | 75 | 1.77 | 5% | 23.6 | 38.2 / 39.6 | 19,131 | 13.1 |
| 257-896 | 16 | 0.75 | 2% | 46.9 | 42.4 / 137.8 | 8,972 | 12.4 |
| 897-2,048 | 113 | 17.35 | 49% | 153.6 | 157.0 / 173.7 | 225,855 | 10.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 143 | 28.3 / 28.3 / 29.4 | 39.8 / 14.6 / 123.4 | 100.0 / 1.6 / 182.3 | 1.0 | 134.0 / 79.7 / 312.6 | 11.8 / 2.3 / 23.4 | 313.9 / 134.6 / 577.5 |
| miss | 49 | 26.9 / 27.0 / 28.9 | 90.3 / 106.5 / 132.5 | 544.8 / 162.0 / 2223.4 | 3.1 | 608.6 / 639.7 / 664.9 | 2.9 / 2.1 / 3.6 | 1273.4 / 961.8 / 2995.3 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mp_fla1024_w1 | 387072 | 119952 | 31.0% | 119 | 262 | 21 | 241 / 241 |
| nano_w4a_mp_fla1024_w1u | 75776 | 0 | 0.0% | 0 | 74 | 74 | 241 / 241 |
| nano_w4a_mp_fla1024_w2b | 835590 | 581632 | 69.6% | 143 | 392 | 392 | 241 / 241 |

## What each server logged

### nano_w4a_mp_fla1024

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 241 state checkpoints, 11.56 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 23747 blocks (379952 tokens, 11.60 GiB); 8.39 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.4 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=6696) INFO 11-24 05:26:31 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=6696) INFO 11-24 05:26:56 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=6696) INFO 11-24 05:26:57 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=6696) INFO 11-24 05:26:57 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=6985) INFO 11-24 05:27:13 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=6985) INFO 11-24 05:27:17 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=6985) INFO 11-24 05:27:17 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=6985) INFO 11-24 05:27:17 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=6985) INFO 11-24 05:27:18 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=6985) INFO 11-24 05:27:18 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=6985) INFO 11-24 05:27:22 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=6985) INFO 11-24 05:27:22 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=6985) INFO 11-24 05:27:22 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=6985) INFO 11-24 05:29:15 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=6985) INFO 11-24 05:29:15 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=6985) INFO 11-24 05:29:15 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=6985) INFO 11-24 05:29:15 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=6985) INFO 11-24 05:29:15 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=6985) INFO 11-24 05:29:35 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.27it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.45it/s]
Capturing CUDA grap
```


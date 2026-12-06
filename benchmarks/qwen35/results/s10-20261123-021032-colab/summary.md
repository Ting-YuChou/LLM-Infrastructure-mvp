# Run s10-20261123-021032-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 77 |
| download_bf16 | 0 | 85 |
| install_venv | 0 | 228 |
| nano_deps | 0 | 13 |
| serve | 0 | 822 |
| environment | 0 | 4 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | w2b | True | 602.4 | 190.82 | 5376.30 | 9.19 | 186.96 | 17.86 | 2671.82 |
| nano_w4a_mbt8192 | w2b | True | 651.5 | 297.40 | 4989.96 | 9.17 | 383.15 | 14.96 | 2371.41 |
| vllm_w4a | w2b | True | 642.8 | 275.58 | 4554.99 | 9.61 | 153.19 | 15.67 | 2522.93 |
| vllm_w4a_mbt2048 | w2b | True | 644.3 | 274.25 | 4499.53 | 9.63 | 153.95 | 15.60 | 2500.16 |

## nano's step trace: nano_w4a_mbt8192 (1 sessions, one per workload)

### Session 0

Session: 37.66 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1458 | 14.10 | 37% | 9.7 | 0.8 / 2.0 | 0 | 15.9 |
| prompt rows 1-256 | 41 | 2.88 | 8% | 70.1 | 42.9 / 53.0 | 10,496 | 10.9 |
| 257-896 | 21 | 1.27 | 3% | 60.5 | 44.4 / 48.1 | 11,777 | 11.8 |
| 897-2,048 | 8 | 0.94 | 3% | 117.9 | 49.2 / 658.9 | 9,519 | 10.0 |
| past 2,048 | 38 | 18.47 | 49% | 486.1 | 64.4 / 612.2 | 227,286 | 9.6 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 142 | 28.1 / 27.9 / 29.5 | 78.8 / 30.3 / 303.5 | 112.2 / 5.9 / 410.7 | 1.0 | 201.7 / 113.5 / 466.8 | 9.6 / 3.3 / 20.3 | 430.5 / 228.7 / 1092.5 |
| miss | 50 | 35.5 / 27.8 / 30.2 | 242.8 / 314.3 / 564.9 | 426.8 / 24.4 / 1248.3 | 1.3 | 925.8 / 762.8 / 1759.8 | 6.4 / 2.9 / 10.2 | 1637.2 / 1631.7 / 3079.9 |

## nano's step trace: nano_w4a (1 sessions, one per workload)

### Session 0

Session: 40.68 s from its first request to its last step.

| steps | count | s (tokens to tokens) | share | mean ms | launch ms p50 / p90 | prompt tokens | decode rows / step |
|---|---|---|---|---|---|---|---|
| decode only | 1390 | 19.04 | 47% | 13.7 | 0.8 / 2.4 | 0 | 15.7 |
| prompt rows 1-256 | 58 | 0.99 | 2% | 17.0 | 37.5 / 44.0 | 14,604 | 14.2 |
| 257-896 | 36 | 1.14 | 3% | 31.6 | 40.6 / 181.9 | 18,803 | 13.6 |
| 897-2,048 | 111 | 19.51 | 48% | 175.8 | 176.7 / 182.9 | 217,479 | 11.7 |

Requests, ms (mean / p50 / p90): hit = its prompt started from a cached prefix.

| requests | count | tokenize | to the core | queue | prompt's steps | prefill | token back | TTFT at the frontend |
|---|---|---|---|---|---|---|---|---|
| hit | 144 | 31.6 / 32.6 / 33.4 | 33.2 / 11.5 / 115.2 | 94.6 / 2.7 / 146.2 | 1.0 | 89.9 / 65.5 / 191.8 | 9.3 / 2.7 / 36.9 | 258.5 / 138.6 / 446.7 |
| miss | 48 | 33.4 / 33.4 / 34.7 | 92.1 / 105.8 / 151.6 | 570.8 / 0.3 / 2764.4 | 3.0 | 618.0 / 599.8 / 730.7 | 4.1 / 2.1 / 3.8 | 1318.5 / 877.3 / 3683.4 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_w4a_mbt8192_w2b | 835590 | 576512 | 69.0% | 142 | 390 | 156 | 234 / 234 |
| nano_w4a_w2b | 835590 | 584704 | 70.0% | 144 | 389 | 148 | 241 / 241 |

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
(APIServer pid=4102) INFO 11-23 10:47:16 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=4102) INFO 11-23 10:47:41 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=4102) INFO 11-23 10:47:42 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=4102) INFO 11-23 10:47:42 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=4395) INFO 11-23 10:47:58 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=4395) INFO 11-23 10:48:02 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=4395) INFO 11-23 10:48:02 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=4395) INFO 11-23 10:48:02 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=4395) INFO 11-23 10:48:03 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=4395) INFO 11-23 10:48:03 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=4395) INFO 11-23 10:48:07 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=4395) INFO 11-23 10:48:07 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=4395) INFO 11-23 10:48:07 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=4395) INFO 11-23 10:50:00 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=4395) INFO 11-23 10:50:00 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=4395) INFO 11-23 10:50:00 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=4395) INFO 11-23 10:50:20 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.34it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.04it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.34it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<
```

### vllm_w4a_mbt2048

```text
(APIServer pid=5782) INFO 11-23 10:51:51 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=5782) INFO 11-23 10:51:51 [startup.py:96] non-default args: {'model_tag': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'host': '127.0.0.1', 'model': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'max_model_len': 8192, 'served_model_name': ['/content/p0/q35/models/Qwen3.5-9B'], 'generation_config': 'vllm', 'language_model_only': True, 'max_num_batched_tokens': 2048}
(APIServer pid=5782) INFO 11-23 10:51:55 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=5782) INFO 11-23 10:51:55 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=5782) INFO 11-23 10:51:55 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=5930) INFO 11-23 10:52:12 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downlo
(EngineCore pid=5930) INFO 11-23 10:52:15 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=5930) INFO 11-23 10:52:15 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=5930) INFO 11-23 10:52:15 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=5930) INFO 11-23 10:52:16 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=5930) INFO 11-23 10:52:16 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=5930) INFO 11-23 10:52:20 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=5930) INFO 11-23 10:52:20 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=5930) INFO 11-23 10:52:20 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=5930) INFO 11-23 10:52:24 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=5930) INFO 11-23 10:52:24 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=5930) INFO 11-23 10:52:24 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=5930) INFO 11-23 10:52:26 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?
```


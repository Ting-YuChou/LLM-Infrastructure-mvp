# Q0 run serve-20261121-115000-colab

## Steps

| step | exit | seconds |
|---|---|---|
| serve | 0 | 1899 |
| quality | 1 | 24 |
| environment | 0 | 15 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| vllm_bf16 | warmup | True | 486.2 | 431.34 | 1238.38 | 15.11 | 109.27 | 25.16 | 2034.58 |
| vllm_bf16 | w1_c1 | True | 71.8 | 55.91 | 64.85 | 13.75 | 14.12 | 13.75 | 3563.17 |
| vllm_bf16 | w1_c4 | True | 280.9 | 146.85 | 190.26 | 13.68 | 14.07 | 13.68 | 3634.79 |
| vllm_bf16 | w1_c16 | True | 872.8 | 363.96 | 945.46 | 15.15 | 104.74 | 16.31 | 4536.88 |
| vllm_bf16 | w1_c64 | True | 1789.6 | 591.68 | 3409.12 | 20.95 | 121.82 | 34.90 | 9448.83 |
| vllm_bf16 | w1u_c1 | True | 68.5 | 121.74 | 129.79 | 13.75 | 13.99 | 13.75 | 1867.38 |
| vllm_bf16 | w1u_c16 | True | 674.8 | 429.02 | 1220.12 | 15.13 | 108.87 | 20.20 | 2993.92 |
| vllm_w4a | warmup | True | 514.2 | 662.20 | 1489.37 | 8.46 | 137.91 | 20.71 | 1953.89 |
| vllm_w4a | w1_c1 | True | 150.7 | 58.12 | 67.68 | 6.43 | 6.97 | 6.42 | 1695.97 |
| vllm_w4a | w1_c4 | True | 525.4 | 173.05 | 219.69 | 6.91 | 7.47 | 6.91 | 1937.64 |
| vllm_w4a | w1_c16 | True | 1270.1 | 511.46 | 1280.90 | 8.50 | 129.22 | 10.05 | 2959.59 |
| vllm_w4a | w1_c64 | True | 1794.0 | 742.88 | 4150.86 | 16.45 | 152.45 | 35.23 | 9737.68 |
| vllm_w4a | w1u_c1 | True | 134.4 | 133.51 | 152.20 | 6.43 | 6.87 | 6.42 | 948.59 |
| vllm_w4a | w1u_c16 | True | 815.7 | 664.08 | 1481.05 | 8.47 | 137.74 | 14.39 | 2497.08 |
| vllm_w4a | w1s_c1 | True | 125.2 | 133.77 | 2477.01 | 6.51 | 6.93 | 6.51 | 1793.18 |
| vllm_w4a | w1s_c16 | True | 1153.2 | 652.43 | 1088.05 | 8.72 | 129.84 | 11.62 | 3575.58 |
| vllm_w4a | w1s_c64 | True | 1754.3 | 742.85 | 4022.70 | 17.32 | 151.98 | 36.46 | 9959.10 |
| vllm_w4a | w2b | True | 639.6 | 278.13 | 4594.04 | 9.59 | 154.82 | 15.68 | 2530.75 |
| vllm_w4a | w3_bg | True | 2777.6 | 388.67 | 808.82 | 10.44 | 12.97 | 11.13 | 11769.92 |
| vllm_w4a | w3_fg | True | 2.0 | 446.23 | 812.56 | 6.59 | 64.62 | 5.87 | 488.19 |
| sglang_bf16 | warmup | True | 491.4 | 717.97 | 1181.35 | 14.94 | 211.11 | 21.64 | 2080.86 |
| sglang_bf16 | w1_c1 | True | 72.1 | 89.84 | 116.66 | 13.55 | 14.02 | 13.56 | 3547.53 |
| sglang_bf16 | w1_c4 | True | 276.1 | 211.41 | 497.58 | 13.44 | 14.05 | 13.45 | 3681.45 |
| sglang_bf16 | w1_c16 | True | 872.0 | 659.62 | 1086.19 | 14.97 | 15.81 | 15.64 | 4910.87 |
| sglang_bf16 | w1_c64 | True | 991.5 | 11688.35 | 12744.47 | 16.25 | 17.13 | 17.99 | 17028.97 |
| sglang_bf16 | w1u_c1 | True | 70.5 | 92.07 | 109.16 | 13.56 | 13.88 | 13.56 | 1813.67 |
| sglang_bf16 | w1u_c16 | True | 680.8 | 686.56 | 1125.92 | 14.97 | 22.58 | 18.34 | 2997.95 |
| sglang_w4a | warmup | True | 523.7 | 897.35 | 1452.39 | 8.28 | 217.27 | 17.15 | 1952.75 |
| sglang_w4a | w1_c1 | True | 151.2 | 105.44 | 123.98 | 6.22 | 6.42 | 6.22 | 1690.60 |
| sglang_w4a | w1_c4 | True | 517.8 | 251.79 | 366.21 | 6.72 | 7.43 | 6.72 | 2004.43 |
| sglang_w4a | w1_c16 | True | 1265.9 | 840.97 | 1399.30 | 8.30 | 8.93 | 9.16 | 3522.65 |
| sglang_w4a | w1_c64 | True | 636.8 | 3612.30 | 19118.04 | 52.49 | 57.02 | 56.99 | 17338.94 |
| sglang_w4a | w1u_c1 | True | 142.2 | 107.69 | 124.70 | 6.22 | 6.80 | 6.22 | 897.00 |
| sglang_w4a | w1u_c16 | True | 825.7 | 880.61 | 1459.09 | 8.29 | 15.18 | 12.70 | 2465.15 |
| sglang_w4a | w1s_c1 | True | 21.0 | 105.42 | 95442.09 | 6.37 | 7.03 | 6.37 | 1729.91 |
| sglang_w4a | w1s_c16 | True | 1159.6 | 850.78 | 1405.87 | 8.55 | 9.37 | 10.08 | 3596.05 |
| sglang_w4a | w1s_c64 | True | 632.4 | 3616.33 | 19326.89 | 53.65 | 61.65 | 57.97 | 17336.34 |
| sglang_w4a | w2b | True | 540.3 | 1250.33 | 5013.47 | 9.37 | 18.31 | 13.65 | 3417.16 |
| sglang_w4a | w3_bg | True | 2655.5 | 523.49 | 793.98 | 10.73 | 13.28 | 11.66 | 12419.10 |
| sglang_w4a | w3_fg | True | 2.0 | 398.14 | 788.90 | 6.41 | 220.64 | 6.15 | 440.81 |

## What each server logged

### sglang_bf16

```text
[2026-11-21 11:35:01] Attention backend not specified. Use flashinfer backend by default.
[2026-11-21 11:35:04] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'context_length': 8192, '
[2026-11-21 11:35:21] Multimodal attention backend not set. Use triton_attn.
[2026-11-21 11:35:21] Using triton_attn as multimodal attention backend.
[2026-11-21 11:35:30] max_running_requests is capped to 23 by the mamba state cache (max_mamba_cache_size=116, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-21 11:35:30] Mamba Cache is allocated. max_mamba_cache_size: 116, conv_state size: 0.13GB, ssm_state size: 5.48GB 
[2026-11-21 11:35:31] Warmed fused Mamba slot copy kernel in 1461.676 ms
[2026-11-21 11:35:31] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 207519, K size: 3.17 GB, V size: 3.17 GB
[2026-11-21 11:35:32] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-21 11:35:32] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-21 11:35:32] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.95 GB
[2026-11-21 11:35:46] Capture target prefill CUDA graph end. elapsed=14.47 s, mem usage=1.08 GB, avail mem=7.88 GB.
[2026-11-21 11:35:46] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.88 GB

  0%|          | 0/7 [00:00<?, ?it/s]
Capturing batches (bs=23 avail_mem=7.88 GB):   0%|          | 0/7 [00:00<?, ?it/s][2026-11-21 11:35:47] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-21 11:35:48] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 23], elapsed=2.15 s, mem usage=0.09 GB, avail mem=7.79 GB.
[2026-11-21 11:35:48] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
```

### sglang_w4a

```text
[2026-11-21 11:40:45] Attention backend not specified. Use flashinfer backend by default.
[2026-11-21 11:40:47] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-21 11:41:05] Multimodal attention backend not set. Use triton_attn.
[2026-11-21 11:41:05] Using triton_attn as multimodal attention backend.
[2026-11-21 11:41:05] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-21 11:41:10] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-21 11:41:10] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-21 11:41:12] Warmed fused Mamba slot copy kernel in 1485.299 ms
[2026-11-21 11:41:12] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-21 11:41:12] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-21 11:41:12] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-21 11:41:12] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-21 11:41:29] Capture target prefill CUDA graph end. elapsed=17.13 s, mem usage=1.12 GB, avail mem=7.86 GB.
[2026-11-21 11:41:29] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.86 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.86 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-21 11:41:30] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-21 11:41:31] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=2.43 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-21 11:41:31] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
```

### vllm_bf16

```text
(APIServer pid=27203) INFO 11-21 11:21:36 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=27203) INFO 11-21 11:21:39 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=27203) INFO 11-21 11:21:39 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=27203) INFO 11-21 11:21:39 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=27351) INFO 11-21 11:21:54 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, download_dir=None, load
(EngineCore pid=27351) INFO 11-21 11:22:00 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=27351) INFO 11-21 11:22:00 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=27351) INFO 11-21 11:22:00 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=27351) INFO 11-21 11:22:07 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=27351) INFO 11-21 11:22:07 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=27351) INFO 11-21 11:22:07 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=27351) INFO 11-21 11:22:10 [gpu_worker.py:795] Available KV cache memory: 22.02 GiB
(EngineCore pid=27351) INFO 11-21 11:22:10 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=27351) INFO 11-21 11:22:10 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=27351) INFO 11-21 11:22:12 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  7.14it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.23it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.76it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<?, ?it/s]
Capturing CUDA graphs (FULL):   6%|▌         | 2/35 [00:00<00:02, 11.92it/s]
Capturing CUDA graphs (FULL):  11%|█▏        | 4/35 [00:00<00:02, 12.35it/s]
Capturing CUDA graphs (FULL):  17%|█▋        | 6/35 [00:00<00:
```

### vllm_w4a

```text
(APIServer pid=29022) INFO 11-21 11:26:41 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=29022) INFO 11-21 11:26:44 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=29022) INFO 11-21 11:26:44 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=29022) INFO 11-21 11:26:44 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=29170) INFO 11-21 11:27:01 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=29170) INFO 11-21 11:27:05 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=29170) INFO 11-21 11:27:05 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=29170) INFO 11-21 11:27:05 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=29170) INFO 11-21 11:27:05 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=29170) INFO 11-21 11:27:05 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=29170) INFO 11-21 11:27:09 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=29170) INFO 11-21 11:27:09 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=29170) INFO 11-21 11:27:09 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=29170) INFO 11-21 11:27:13 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=29170) INFO 11-21 11:27:13 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=29170) INFO 11-21 11:27:13 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=29170) INFO 11-21 11:27:15 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.44it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.07it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.43it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```


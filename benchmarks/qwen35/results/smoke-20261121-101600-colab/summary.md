# Q0 run smoke-20261121-101600-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4b | 0 | 126 |
| install_venv | 0 | 143 |
| download_bf16 | 0 | 145 |
| download_w4a | 0 | 146 |
| install_sglang | 0 | 155 |
| smoke | 1 | 2010 |
| environment | 0 | 17 |

## Offline decode (vLLM engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| smoke_vllm_bf16 | Qwen3.5-9B | 1 | 64/32 | 13.71 | 13.76 | 73 | engine_step |
| smoke_vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 64/32 | 6.38 | 6.42 | 157 | engine_step |
| smoke_vllm_w4b | Qwen3.5-9B-AWQ | 1 | 64/32 | 8.67 | 8.72 | 115 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| smoke_vllm_bf16 | smoke | True | 67.1 | 49.19 | 55.95 | 13.76 | 14.44 | 13.71 | 474.10 |
| smoke_vllm_w4a | smoke | True | 128.3 | 47.74 | 53.34 | 6.42 | 7.16 | 6.37 | 245.09 |
| smoke_sglang_bf16 | smoke | True | 66.5 | 58.37 | 68.46 | 13.57 | 14.28 | 13.49 | 476.19 |
| smoke_sglang_w4a | smoke | True | 127.3 | 54.77 | 71.45 | 6.22 | 6.99 | 6.15 | 245.31 |

## What each server logged

### smoke_sglang_bf16

```text
[2026-11-21 10:32:03] Attention backend not specified. Use flashinfer backend by default.
[2026-11-21 10:32:10] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_forma
[2026-11-21 10:32:28] Multimodal attention backend not set. Use triton_attn.
[2026-11-21 10:32:28] Using triton_attn as multimodal attention backend.
[2026-11-21 10:32:36] max_running_requests is capped to 23 by the mamba state cache (max_mamba_cache_size=116, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-21 10:32:36] Mamba Cache is allocated. max_mamba_cache_size: 116, conv_state size: 0.13GB, ssm_state size: 5.48GB 
[2026-11-21 10:32:38] Warmed fused Mamba slot copy kernel in 1903.868 ms
[2026-11-21 10:32:38] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 207519, K size: 3.17 GB, V size: 3.17 GB
[2026-11-21 10:32:39] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-21 10:32:39] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-21 10:32:39] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304,
[2026-11-21 10:34:26] Capture target prefill CUDA graph end. elapsed=107.33 s, mem usage=1.08 GB, avail mem=7.88 GB.
[2026-11-21 10:34:26] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.88 GB

  0%|          | 0/7 [00:00<?, ?it/s]
Capturing batches (bs=23 avail_mem=7.88 GB):   0%|          | 0/7 [00:00<?, ?it/s][2026-11-21 10:34:27] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-21 10:34:31] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 23], elapsed=4.80 s, mem usage=0.09 GB, avail mem=7.79 GB.
[2026-11-21 10:34:31] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-21 10:34:49] Prefill batch, #new-seq: 1, #new-token: 80, #cached-token: 0, full token usage: 0.00, mamba usage: 0.03, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 4.49
[2026-11-21 10:34:51] Prefill batch, #new-seq: 1, #new-token: 1, #cached-token: 0, full token usage: 0.00, mamba usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: False, input throughput (token/s): 0.44
[2026-11-21 10:35:05] Prefill batch, #new-seq: 1, #new-token: 128, #cached-token: 0, full token usage: 0.00, mamba usage: 0.03, #running-req: 0, #queue-req: 0, #pending-token: 0
```

### smoke_sglang_w4a

```text
[2026-11-21 10:35:28] Attention backend not specified. Use flashinfer backend by default.
[2026-11-21 10:35:30] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': 
[2026-11-21 10:35:48] Multimodal attention backend not set. Use triton_attn.
[2026-11-21 10:35:48] Using triton_attn as multimodal attention backend.
[2026-11-21 10:35:48] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-21 10:36:03] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-21 10:36:03] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-21 10:36:04] Warmed fused Mamba slot copy kernel in 1471.319 ms
[2026-11-21 10:36:04] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-21 10:36:04] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-21 10:36:04] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-21 10:36:04] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304,
[2026-11-21 10:42:18] Capture target prefill CUDA graph end. elapsed=373.89 s, mem usage=1.12 GB, avail mem=7.86 GB.
[2026-11-21 10:42:18] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.86 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.86 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-21 10:42:19] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-21 10:42:21] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=2.64 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-21 10:42:21] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-21 10:42:25] Prefill batch, #new-seq: 1, #new-token: 80, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 18.49
[2026-11-21 10:42:27] Prefill batch, #new-seq: 1, #new-token: 1, #cached-token: 0, full token usage: 0.00, mamba usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: False, input throughput (token/s): 0.68
[2026-11-21 10:42:41] Prefill b
```

### smoke_vllm_bf16

```text
(APIServer pid=4364) INFO 11-21 10:28:52 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=4364) INFO 11-21 10:28:55 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=4364) INFO 11-21 10:28:55 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=4364) INFO 11-21 10:28:55 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=4512) INFO 11-21 10:29:10 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revi
(EngineCore pid=4512) INFO 11-21 10:29:15 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=4512) INFO 11-21 10:29:16 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=4512) INFO 11-21 10:29:16 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.0.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.1.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.10.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.12.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.13.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.14.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.16.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.17.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torch.bfloat16
(EngineCore pid=4512) WARNING 11-21 10:29:29 [utils.py:345] Attempted to load weight layers.18.linear_attn.norm.weight with dtype torch.float32 into parameter with dtype torc
```

### smoke_vllm_w4a

```text
(APIServer pid=4997) INFO 11-21 10:30:25 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=4997) INFO 11-21 10:30:28 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=4997) INFO 11-21 10:30:29 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=4997) INFO 11-21 10:30:29 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=5148) INFO 11-21 10:30:45 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=No
(EngineCore pid=5148) INFO 11-21 10:30:49 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=5148) INFO 11-21 10:30:49 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=5148) INFO 11-21 10:30:49 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=5148) INFO 11-21 10:30:49 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=5148) INFO 11-21 10:30:49 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=5148) INFO 11-21 10:30:59 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=5148) INFO 11-21 10:30:59 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=5148) INFO 11-21 10:30:59 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=5148) INFO 11-21 10:31:03 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=5148) INFO 11-21 10:31:03 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=5148) INFO 11-21 10:31:03 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=5148) INFO 11-21 10:31:05 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.40it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.06it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/5

Capturing CUDA graphs (FULL):   0%|          | 0/35 [00:00<?, ?it/s]
Capturing CUDA graphs (FULL):   3%|▎         | 1/35 [00:00<00:03,  9.19it/s]
Capturing CUDA graphs (FULL):   6%|▌         | 2/35 [00:00<00:03,  9.48it/s]
Capturing CUDA graphs (FULL):   9%
```


# Run q7f-20261130-163026-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 90 |
| download_bf16 | 0 | 97 |
| install_venv | 0 | 122 |
| nano_deps | 0 | 13 |
| serve | 0 | 1055 |
| environment | 0 | 7 |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7f | warmup | True | 363.4 | 2768.96 | 5338.80 | 118.29 | 123.05 | 86.51 | 5450.80 |
| nano_q7f | w4_c64 | True | 2936.9 | 2705.50 | 5289.49 | 21.18 | 27.70 | 21.43 | 178269.31 |
| vllm_q7f | warmup | True | 329.2 | 3070.29 | 5876.57 | 134.16 | 144.41 | 95.53 | 6031.66 |
| vllm_q7f | w4_c64 | True | 2748.9 | 3086.14 | 5932.37 | 22.58 | 29.08 | 22.88 | 190468.08 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 |
|---|---|---|---|---|---|---|---|
| nano_q7f_w4_c64 | 64 | 524288 | 1.00 | exact | 17.857 | 19.710 | 24.063 |
| vllm_q7f_w4_c64 | 64 | 524288 | 1.00 | exact | 19.009 | 20.962 | 25.750 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7f_w4_c64 | 65536 | 0 | 0.0% | 0 | 64 | 64 | 64 / 442 |
| nano_q7f_w4c64 | 131072 | 0 | 0.0% | 0 | 128 | 64 | 64 / 442 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q7f_w4_c64 | 65536 | 0 | 0.0% |
| vllm_q7f_w4c64 | 131072 | 0 | 0.0% |

## What each server logged

### nano_q7f

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 43852 blocks (701632 tokens, 21.41 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 7.2 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### vllm_q7f

```text
(APIServer pid=4699) INFO 12-01 00:59:35 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=4699) INFO 12-01 01:00:00 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=4699) INFO 12-01 01:00:00 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=4699) INFO 12-01 01:00:00 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=4988) INFO 12-01 01:00:17 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=20480, downl
(EngineCore pid=4988) INFO 12-01 01:00:21 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=4988) INFO 12-01 01:00:21 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=4988) INFO 12-01 01:00:21 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=4988) INFO 12-01 01:00:21 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=4988) INFO 12-01 01:00:21 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=4988) INFO 12-01 01:00:26 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=4988) INFO 12-01 01:00:26 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=4988) INFO 12-01 01:00:26 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=4988) INFO 12-01 01:02:16 [gpu_worker.py:795] Available KV cache memory: 29.01 GiB
(EngineCore pid=4988) INFO 12-01 01:02:16 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=4988) INFO 12-01 01:02:16 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=4988) INFO 12-01 01:02:16 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=4988) INFO 12-01 01:02:16 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=4988) INFO 12-01 01:02:36 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.40it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.49it/s]
Capturing CUDA grap
```


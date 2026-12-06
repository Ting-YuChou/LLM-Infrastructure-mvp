# Run q7a-20261129-054740-colab

## Steps

| step | exit | seconds |
|---|---|---|
| install_nsys | 0 | 0 |
| download_w4a | 0 | 128 |
| download_bf16 | 0 | 129 |
| install_venv | 0 | 131 |
| install_sglang | 0 | 142 |
| nano_deps | 0 | 14 |
| tests | 0 | 57 |
| nano | 0 | 721 |
| offline | 0 | 320 |
| serve | 0 | 3244 |
| longctx | 0 | 284 |
| environment | 0 | 17 |

## Tests on the GPU

```text
16 passed in 54.78s
```

## nano_vllm against its own dequantized weights (the hf keys read: that reference)

| | |
|---|---|
| model | Qwen3.5-9B-AWQ-4bit |
| reference | dequant |
| hf_class | nano, dequantized weights |
| dtype | bfloat16 |
| positions | 2048 |
| top1_agreement | 0.989258 |
| max_abs_logit_diff | 5.574219 |
| mean_abs_logit_diff | 0.024104 |
| kl_hf_to_nano | 0.000681 |
| hf_forward_s | 2.020000 |
| nano_forward_s | 4.780000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.986979 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.027521 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.026522 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 4096/256 | 6.20 | 6.20 | 161 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.18 ms; the host's own work 0.41 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 16384/256 | 6.56 | 6.55 | 152 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.52 ms; the host's own work 0.46 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 32768/256 | error: its process exited with code -6 and no result | | | |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 8192/256 | 10.70 | 10.69 | 1496 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 10.68 ms; the host's own work 0.99 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 16384/256 | 13.67 | 13.65 | 1170 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 13.63 ms; the host's own work 1.35 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 32 | 8192/256 | 15.59 | 15.58 | 2052 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.58 ms; the host's own work 1.52 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 4096/256 | 19.79 | 19.78 | 3234 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 19.77 ms; the host's own work 1.93 ms a step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 4096/256 | 6.53 | 6.55 | 153 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 16384/256 | 6.86 | 6.88 | 146 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 32768/256 | 7.29 | 7.29 | 137 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 8192/256 | 11.05 | 11.03 | 1448 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 16384/256 | 14.04 | 14.02 | 1139 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 32 | 8192/256 | 15.91 | 15.88 | 2011 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 64 | 4096/256 | 21.14 | 21.13 | 3028 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_q7 | warmup | True | 364.5 | 2758.90 | 5324.70 | 118.25 | 122.60 | 86.30 | 5434.23 |
| nano_q7 | w4_c1 | True | 174.7 | 113.35 | 120.76 | 5.72 | 6.00 | 5.72 | 93786.43 |
| nano_q7 | w4_c16 | True | 1530.4 | 805.57 | 1345.54 | 10.37 | 13.60 | 10.40 | 171248.38 |
| nano_q7 | w4_c64 | True | 2401.9 | 2701.89 | 5276.00 | 19.69 | 56.84 | 20.41 | 169920.73 |
| nano_q7_ck16 | warmup | True | 368.1 | 2702.69 | 5263.90 | 117.91 | 122.57 | 86.30 | 5378.13 |
| nano_q7_ck16 | w4_c64 | True | 2933.5 | 2687.11 | 5257.11 | 21.23 | 27.68 | 21.46 | 178474.69 |
| vllm_q7 | warmup | True | 327.1 | 3092.13 | 5913.59 | 134.39 | 146.13 | 96.09 | 6070.95 |
| vllm_q7 | w4_c1 | True | 149.2 | 139.02 | 144.76 | 6.70 | 6.98 | 6.70 | 109836.59 |
| vllm_q7 | w4_c16 | True | 1392.0 | 933.26 | 1502.69 | 11.39 | 14.38 | 11.44 | 188274.83 |
| vllm_q7 | w4_c64 | True | 2745.2 | 3106.87 | 5975.69 | 22.59 | 29.03 | 22.91 | 190730.64 |
| sglang_q7 | warmup | True | 254.3 | 3023.53 | 7537.17 | 50.34 | 2063.10 | 82.09 | 5570.40 |
| sglang_q7 | w4_c1 | True | 155.1 | 119.89 | 130.15 | 6.45 | 6.70 | 6.44 | 105606.96 |
| sglang_q7 | w4_c16 | True | 1412.2 | 900.25 | 1453.39 | 11.22 | 14.24 | 11.27 | 185617.35 |
| sglang_q7 | w4_c64 | True | 999.7 | 2985.92 | 423422.36 | 50.02 | 54.36 | 51.08 | 421361.83 |

## Long outputs: ms a token by output position (long_positions.py)

| result | requests | output tokens | tokens a chunk | positions | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|---|---|
| nano_q7_w4_c1 | 2 | 32768 | 1.00 | exact | 5.532 | 5.574 | 5.663 | 5.827 |
| nano_q7_w4_c16 | 16 | 262144 | 1.00 | exact | 8.031 | 8.529 | 9.639 | 11.847 |
| nano_q7_w4_c64 | 64 | 524288 | 1.00 | exact | 17.854 | 19.681 | 25.235 | - |
| nano_q7_ck16_w4_c64 | 64 | 524288 | 1.00 | exact | 17.869 | 19.746 | 24.094 | - |
| vllm_q7_w4_c1 | 2 | 32768 | 1.00 | exact | 6.501 | 6.560 | 6.648 | 6.802 |
| vllm_q7_w4_c16 | 16 | 262144 | 1.00 | exact | 9.090 | 9.542 | 10.649 | 12.887 |
| vllm_q7_w4_c64 | 64 | 524288 | 1.00 | exact | 19.044 | 20.982 | 25.781 | - |
| sglang_q7_w4_c1 | 2 | 32768 | 1.00 | exact | 6.251 | 6.304 | 6.395 | 6.541 |
| sglang_q7_w4_c16 | 16 | 262144 | 1.00 | exact | 8.879 | 9.381 | 10.501 | 12.727 |
| sglang_q7_w4_c64 | 64 | 524288 | 1.00 | exact | 37.258 | 36.790 | 37.558 | - |

## Positions past 8,192 (nano_q35.py longctx)

| checkpoint | length | chunks | ppl | ppl by position | decode vs prompt batches: top-1 | max abs logit diff | KL | greedy, graphs vs eager: same tokens |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B-AWQ-4bit | 16384 | 4 | 8.267 | 0-2048: 9.446, 2048-4096: 9.255, 4096-8192: 9.807, 8192-16384: 7.137 | 0.9902 | 3.836 | 0.000976 | 256 / 256 |
| Qwen3.5-9B-AWQ-4bit | 32768 | 1 | 7.226 | 0-2048: 7.175, 2048-4096: 10.161, 4096-8192: 9.602, 8192-16384: 4.849, 16384-32768: 7.880 | 0.9922 | 2.125 | 0.000735 | 256 / 256 |

## nano's prefix cache over each workload (/stats before and after)

| server and workload | prompt tokens | from the cache | share | state checkpoints: hits | written | evicted | in use / all |
|---|---|---|---|---|---|---|---|
| nano_q7_ck16_w4_c64 | 65536 | 0 | 0.0% | 0 | 64 | 64 | 16 / 16 |
| nano_q7_ck16_w4c64 | 131072 | 0 | 0.0% | 0 | 128 | 112 | 16 / 16 |
| nano_q7_w4 | 149504 | 0 | 0.0% | 0 | 332 | 101 | 231 / 231 |
| nano_q7_w4_c16 | 16384 | 0 | 0.0% | 0 | 16 | 0 | 82 / 231 |
| nano_q7_w4_c1 | 2048 | 0 | 0.0% | 0 | 2 | 0 | 66 / 231 |
| nano_q7_w4_c64 | 65536 | 0 | 0.0% | 0 | 250 | 101 | 231 / 231 |

## vLLM's prefix cache over each workload (/metrics before and after)

| server and workload | prompt tokens | from the cache | share |
|---|---|---|---|
| vllm_q7_w4 | 149504 | 0 | 0.0% |
| vllm_q7_w4_c16 | 16384 | 0 | 0.0% |
| vllm_q7_w4_c1 | 2048 | 0 | 0.0% |
| vllm_q7_w4_c64 | 65536 | 0 | 0.0% |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 8.267 | reference |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.277 | 98.79% vs nano_w4a |
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 7.226 | reference |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 7.206 | 98.84% vs nano_w4a |

## What each server logged

### nano_q7_ck16

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 16 state checkpoints, 0.77 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 43951 blocks (703216 tokens, 21.46 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### nano_q7

```text
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; 231 state checkpoints, 11.08 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 22827 blocks (365232 tokens, 11.15 GiB); 9.30 GiB already on the GPU of 39.49 GiB (PyTorch reserved 8.79, allocated 8.43), activation peak 0.37 GiB for 1536 tokens (allocated before: 8.43 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM compiled the eager step's kernels for 0-64 decode rows in 1.8 s
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.4 s
```

### sglang_q7

```text
[2026-11-29 14:48:10] Attention backend not specified. Use flashinfer backend by default.
[2026-11-29 14:48:17] server_args={'model_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_path': '/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', 'tokenizer_mode': 'auto', 'tokenizer_backend': 'huggingface', 'tokenizer_worker_num': 1, 'detokenizer_worker_num': 1, 'skip_tokenizer_init': False, 'load_format': 'auto', 'model_loader_extra_config': '{}', 'trust_remote_code': False, 'contex
[2026-11-29 14:48:35] Multimodal attention backend not set. Use triton_attn.
[2026-11-29 14:48:35] Using triton_attn as multimodal attention backend.
[2026-11-29 14:48:35] Acceleration for non-quantized schemes is not supported by Compressed Tensors. Falling back to UnquantizedLinearMethod
[2026-11-29 14:48:49] max_running_requests is capped to 41 by the mamba state cache (max_mamba_cache_size=207, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio or --max-mamba-cache-size, or halve the state size with --mamba-ssm-dtype bfloat16.
[2026-11-29 14:48:49] Mamba Cache is allocated. max_mamba_cache_size: 207, conv_state size: 0.23GB, ssm_state size: 9.75GB 
[2026-11-29 14:48:51] Warmed fused Mamba slot copy kernel in 1953.027 ms
[2026-11-29 14:48:51] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 365459, K size: 5.58 GB, V size: 5.58 GB
[2026-11-29 14:48:51] Using hybrid linear attention backend for hybrid GDN models.
[2026-11-29 14:48:51] GDN kernel dispatcher: decode=TritonGDNKernel, extend=TritonGDNKernel, verify=TritonGDNKernel packed_decode=True
[2026-11-29 14:48:51] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096], avail mem=8.98 GB
[2026-11-29 14:56:25] Capture target prefill CUDA graph end. elapsed=453.22 s, mem usage=1.13 GB, avail mem=7.85 GB.
[2026-11-29 14:56:25] Capture target decode CUDA graph begin. backend=full, num_tokens_per_req=1, avail mem=7.85 GB

  0%|          | 0/8 [00:00<?, ?it/s]
Capturing batches (bs=32 avail_mem=7.85 GB):   0%|          | 0/8 [00:00<?, ?it/s][2026-11-29 14:56:25] Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.
[2026-11-29 14:56:29] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32], elapsed=4.79 s, mem usage=0.11 GB, avail mem=7.74 GB.
[2026-11-29 14:56:29] Init Unified Radix Cache. Components: (<ComponentType.FULL: 0>, <ComponentType.MAMBA: 2>). Tree Core: RustUnifiedTreeCore
[2026-11-29 14:56:29] Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=True hicache_attached=False
[2026-11-29 15:11:27] KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_tokens_gained: 7889, #mamba_num_gained: 3, #new_token_ratio: 0.0980 -> 0.9655
[2026-11-29 15:11:39] K
```

### vllm_q7

```text
(APIServer pid=11478) INFO 11-29 14:35:35 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11478) INFO 11-29 14:35:39 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11478) INFO 11-29 14:35:39 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11478) INFO 11-29 14:35:39 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=11626) INFO 11-29 14:35:55 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=20480, down
(EngineCore pid=11626) INFO 11-29 14:35:59 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11626) INFO 11-29 14:35:59 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11626) INFO 11-29 14:35:59 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11626) INFO 11-29 14:36:00 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11626) INFO 11-29 14:36:00 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11626) INFO 11-29 14:36:04 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=11626) INFO 11-29 14:36:04 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=11626) INFO 11-29 14:36:04 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=11626) INFO 11-29 14:36:08 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=11626) INFO 11-29 14:36:08 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=11626) INFO 11-29 14:36:08 [kernel_warmup.py:294] JIT kernel warmup starting.
(EngineCore pid=11626) INFO 11-29 14:36:08 [kernel_warmup.py:304] JIT kernel warmup finished in 0.00s.
(EngineCore pid=11626) INFO 11-29 14:36:08 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=11626) INFO 11-29 14:36:10 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:08,  6.20it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.41it/s]
C
```


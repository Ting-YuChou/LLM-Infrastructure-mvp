# Run k4b-20261121-230146-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 0 | 181 |
| nano | 0 | 179 |
| prefill | 0 | 314 |
| nsys | 0 | 49 |
| serve | 0 | 731 |
| quality | 0 | 108 |
| environment | 0 | 4 |

## Tests on the GPU

```text
49 passed in 178.93s (0:02:58)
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
| hf_forward_s | 1.960000 |
| nano_forward_s | 4.950000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.984375 |
| paged_triton_cuda_decode_top1 | 0.992188 |
| paged_triton_cuda_mean_abs_logit_diff | 0.027376 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.027956 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Prefill (engine steps, one output token a prompt)

| label | prompts | tokens each | max_num_batched_tokens | Gated DeltaNet prefill | s | tok/s | steps | KV blocks |
|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 0.115 | 8917 | 1 | 53152 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 0.115 | 8903 | 1 | 52799 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1.466 | 11179 | 8 | 51636 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 1.254 | 13061 | 2 | 51204 |
| nano_w4a_triton_cuda | 64 | 1024 | 2048 | kernel 8:1 | 5.891 | 11125 | 32 | 46914 |
| nano_w4a_triton_cuda | 64 | 1024 | 8192 | kernel 8:1 | 5.068 | 12932 | 8 | 46478 |
| nano_w4a_triton_cuda | 64 | 256-1024 | 2048 | kernel 8:1 | 3.518 | 10948 | 19 | 46914 |
| nano_w4a_triton_cuda | 64 | 256-1024 | 8192 | kernel 8:1 | 3.044 | 12652 | 5 | 46478 |

The same rows' timed pass (every stage between synchronizes), exclusive ms:

| label | prompts | tokens each | budget | Gated DeltaNet prefill | GEMMs | GDN inputs | GDN rule | GDN rest | attention | norms and adds | SiLU-mul | rest of the pass | of the GEMMs: dequantizing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | 1 | 1024 | 2048 | kernel 8:1 | 88 | 5 | 28 | 4 | 11 | 10 | 5 | 5 | 19 |
| nano_w4a_triton_cuda | 1 | 1024 | 8192 | kernel 8:1 | 88 | 5 | 28 | 4 | 11 | 9 | 5 | 5 | 19 |
| nano_w4a_triton_cuda | 16 | 1024 | 2048 | kernel 8:1 | 1102 | 51 | 277 | 30 | 128 | 88 | 56 | 46 | 155 |
| nano_w4a_triton_cuda | 16 | 1024 | 8192 | kernel 8:1 | 884 | 34 | 201 | 8 | 94 | 43 | 36 | 25 | 39 |
| nano_w4a_triton_cuda | 64 | 1024 | 2048 | kernel 8:1 | 4404 | 202 | 1110 | 120 | 508 | 352 | 225 | 183 | 618 |
| nano_w4a_triton_cuda | 64 | 1024 | 8192 | kernel 8:1 | 3550 | 137 | 808 | 33 | 378 | 171 | 143 | 105 | 157 |
| nano_w4a_triton_cuda | 64 | 256-1024 | 2048 | kernel 8:1 | 2579 | 118 | 715 | 68 | 280 | 201 | 130 | 108 | 363 |
| nano_w4a_triton_cuda | 64 | 256-1024 | 8192 | kernel 8:1 | 2097 | 81 | 561 | 19 | 205 | 102 | 84 | 62 | 97 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/128 | 6.80 | 6.73 | 147 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 6.48 ms |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/128 | 8.93 | 8.91 | 1793 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 8.12 ms |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/128 | 16.77 | 16.78 | 3817 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 14.23 ms |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/128 | 28.24 | 28.24 | 4532 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 23.43 ms |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.70 | 6.70 | 149 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 6.45 ms |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.94 | 16.94 | 3778 | nano decode CUDA graphs, attention triton, linear cuda, GDN decode kernel, norms kernels; the graph alone 14.29 ms |
| vllm_w4a_uncached | Qwen3.5-9B-AWQ-4bit | 1 | 1024/16 | 6.33 | 6.40 | 158 | engine_step |
| vllm_w4a_uncached | Qwen3.5-9B-AWQ-4bit | 16 | 1024/16 | 8.30 | 8.45 | 1927 | engine_step |
| vllm_w4a_uncached | Qwen3.5-9B-AWQ-4bit | 64 | 1024/16 | 13.69 | 14.88 | 4674 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 475.3 | 716.94 | 1689.84 | 8.51 | 190.68 | 22.60 | 2119.00 |
| nano_w4a | w1_c1 | True | 142.5 | 121.76 | 146.96 | 6.55 | 6.84 | 6.55 | 1792.38 |
| nano_w4a | w1_c4 | True | 454.2 | 321.30 | 470.36 | 7.01 | 7.75 | 7.61 | 2258.87 |
| nano_w4a | w1_c16 | True | 1090.4 | 571.06 | 1610.85 | 8.54 | 187.95 | 12.18 | 3740.39 |
| nano_w4a | w1_c64 | True | 1619.9 | 774.54 | 6353.61 | 15.93 | 195.17 | 36.54 | 10094.00 |
| nano_w4a | w1u_c1 | True | 133.4 | 124.46 | 150.02 | 6.55 | 6.84 | 6.55 | 956.28 |
| nano_w4a | w1u_c16 | True | 770.3 | 571.56 | 1604.29 | 8.53 | 190.23 | 15.81 | 2644.01 |
| nano_w4a_mbt8192 | warmup | True | 542.6 | 1063.78 | 1382.27 | 8.52 | 52.66 | 13.03 | 1875.43 |
| nano_w4a_mbt8192 | w1_c1 | True | 142.6 | 121.59 | 143.43 | 6.55 | 6.83 | 6.55 | 1792.04 |
| nano_w4a_mbt8192 | w1_c4 | True | 470.4 | 371.88 | 429.14 | 7.01 | 7.37 | 7.02 | 2162.68 |
| nano_w4a_mbt8192 | w1_c16 | True | 1165.5 | 1001.98 | 1328.70 | 8.54 | 9.98 | 9.85 | 3521.76 |
| nano_w4a_mbt8192 | w1_c64 | True | 1778.3 | 1899.67 | 5407.59 | 15.90 | 628.30 | 28.16 | 9103.52 |
| nano_w4a_mbt8192 | w1u_c1 | True | 133.5 | 124.82 | 147.88 | 6.55 | 6.79 | 6.55 | 956.29 |
| nano_w4a_mbt8192 | w1u_c16 | True | 845.2 | 1010.58 | 1336.76 | 8.53 | 54.83 | 11.13 | 2428.97 |
| vllm_w4a | warmup | True | 514.1 | 660.94 | 1510.41 | 8.44 | 136.65 | 20.44 | 1954.61 |
| vllm_w4a | w1_c1 | True | 150.9 | 57.21 | 69.99 | 6.42 | 6.70 | 6.42 | 1693.71 |
| vllm_w4a | w1_c4 | True | 527.3 | 171.89 | 207.14 | 6.92 | 7.24 | 6.91 | 1933.83 |
| vllm_w4a | w1_c16 | True | 1279.8 | 502.29 | 1266.84 | 8.48 | 127.56 | 10.00 | 2917.23 |
| vllm_w4a | w1_c64 | True | 1802.2 | 737.29 | 4117.16 | 16.45 | 151.29 | 35.04 | 9679.52 |
| vllm_w4a | w1u_c1 | True | 134.9 | 132.07 | 144.08 | 6.42 | 6.85 | 6.41 | 946.09 |
| vllm_w4a | w1u_c16 | True | 816.3 | 635.85 | 1486.48 | 8.46 | 137.13 | 14.56 | 2484.81 |

## Quality (wikitext-2, teacher forced)

| label | checkpoint | perplexity | top-1 agreement |
|---|---|---|---|
| nano_w4a | Qwen3.5-9B-AWQ-4bit | 8.692 | reference |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.695 | 98.70% vs nano_w4a |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 46855 blocks (749680 tokens, 22.88 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```

### nano_w4a_mbt8192

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 45464 blocks (727424 tokens, 22.20 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 1.03 GiB for 8192 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.6 s
```

### vllm_w4a

```text
(APIServer pid=11222) INFO 11-22 07:22:03 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11222) INFO 11-22 07:22:06 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11222) INFO 11-22 07:22:06 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11222) INFO 11-22 07:22:06 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=11370) INFO 11-22 07:22:23 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=11370) INFO 11-22 07:22:26 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11370) INFO 11-22 07:22:26 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11370) INFO 11-22 07:22:26 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11370) INFO 11-22 07:22:26 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11370) INFO 11-22 07:22:26 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11370) INFO 11-22 07:22:31 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=11370) INFO 11-22 07:22:31 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=11370) INFO 11-22 07:22:31 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=11370) INFO 11-22 07:22:35 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=11370) INFO 11-22 07:22:35 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=11370) INFO 11-22 07:22:35 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=11370) INFO 11-22 07:22:38 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.55it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:09,  5.43it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.66it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```


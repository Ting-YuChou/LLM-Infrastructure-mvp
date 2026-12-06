# Run k8c-20261122-020233-colab

## Steps

| step | exit | seconds |
|---|---|---|
| nano_deps | 0 | 7 |
| tests | 0 | 116 |
| nano | 0 | 346 |
| offline | 0 | 256 |
| nsys | 0 | 57 |
| serve | 0 | 681 |
| environment | 0 | 4 |

## Tests on the GPU

```text
148 passed in 114.70s (0:01:54)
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
| hf_forward_s | 1.950000 |
| nano_forward_s | 4.630000 |
| greedy_tokens | 128 |
| greedy_static_same_as_hf | 128 |
| paged_triton_cuda_prefill_top1 | 0.989583 |
| paged_triton_cuda_decode_top1 | 1.000000 |
| paged_triton_cuda_mean_abs_logit_diff | 0.028521 |
| paged_triton_cuda_decode_mean_abs_logit_diff | 0.029067 |
| greedy_engine_triton_cuda_same_as_static | 128 |

## Offline decode (engine steps)

| label | checkpoint | batch | in/out | ms/step | p50 | tok/s | method |
|---|---|---|---|---|---|---|---|
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.26 | 6.28 | 160 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.25 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.17 | 8.20 | 1957 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.21 ms; the host's own work 0.62 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.83 | 15.49 | 4043 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.55 ms; the host's own work 1.32 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.22 | 26.30 | 4881 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.41 ms; the host's own work 2.35 ms a step |
| nano_w4a_triton_cuda_sync | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.50 | 6.49 | 154 | nano decode CUDA graphs, sync scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.25 ms; the host's own work 0.38 ms a step |
| nano_w4a_triton_cuda_sync | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.62 | 8.62 | 1855 | nano decode CUDA graphs, sync scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 8.21 ms; the host's own work 0.62 ms a step |
| nano_w4a_triton_cuda_sync | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.53 | 16.54 | 3871 | nano decode CUDA graphs, sync scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.55 ms; the host's own work 1.32 ms a step |
| nano_w4a_triton_cuda_sync | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 28.25 | 28.26 | 4532 | nano decode CUDA graphs, sync scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 26.40 ms; the host's own work 2.36 ms a step |
| nano_w4a_triton_cuda_sampled | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.29 | 6.31 | 159 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels, temperature 0.7, top-p 0.8, top-k 20; the graph alone 6.25 ms; the host's own work 0.41 ms a step |
| nano_w4a_triton_cuda_sampled | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.23 | 8.26 | 1944 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels, temperature 0.7, top-p 0.8, top-k 20; the graph alone 8.21 ms; the host's own work 0.65 ms a step |
| nano_w4a_triton_cuda_sampled | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.98 | 15.65 | 4004 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels, temperature 0.7, top-p 0.8, top-k 20; the graph alone 15.55 ms; the host's own work 1.35 ms a step |
| nano_w4a_triton_cuda_sampled | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.52 | 26.58 | 4827 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels, temperature 0.7, top-p 0.8, top-k 20; the graph alone 26.42 ms; the host's own work 2.35 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.25 | 6.27 | 160 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 6.25 ms; the host's own work 0.40 ms a step |
| nano_w4a_triton_cuda | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 15.85 | 15.51 | 4038 | nano decode CUDA graphs, async scheduling, attention triton, linear cuda, GDN decode kernel, norms kernels, small steps kernels; the graph alone 15.58 ms; the host's own work 1.36 ms a step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 1 | 128/256 | 6.38 | 6.39 | 157 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 16 | 1024/256 | 8.46 | 8.47 | 1891 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 64 | 1024/256 | 16.30 | 16.34 | 3927 | engine_step |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 128 | 1024/256 | 26.94 | 27.12 | 4751 | engine_step |

## Serving

| server | workload | ok | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | TPOT p50 | e2e p50 |
|---|---|---|---|---|---|---|---|---|---|
| nano_w4a | warmup | True | 480.7 | 711.25 | 1700.13 | 8.19 | 189.21 | 22.13 | 2096.00 |
| nano_w4a | w1_c1 | True | 147.4 | 120.57 | 144.52 | 6.32 | 6.54 | 6.32 | 1733.33 |
| nano_w4a | w1_c4 | True | 472.2 | 321.86 | 443.62 | 6.72 | 7.91 | 7.29 | 2178.59 |
| nano_w4a | w1_c16 | True | 1119.8 | 566.32 | 1588.93 | 8.22 | 185.09 | 11.83 | 3647.16 |
| nano_w4a | w1_c64 | True | 1640.4 | 768.86 | 6301.66 | 15.58 | 194.37 | 36.04 | 9962.48 |
| nano_w4a | w1u_c1 | True | 137.5 | 123.24 | 145.76 | 6.32 | 6.89 | 6.32 | 926.60 |
| nano_w4a | w1u_c16 | True | 786.5 | 565.52 | 1591.40 | 8.20 | 188.40 | 15.44 | 2591.41 |
| nano_w4a | w1s_c1 | True | 147.0 | 120.70 | 142.76 | 6.35 | 6.63 | 6.35 | 1739.19 |
| nano_w4a | w1s_c16 | True | 1114.2 | 567.35 | 1613.15 | 8.27 | 186.66 | 11.88 | 3660.72 |
| nano_w4a | w1s_c64 | True | 1635.5 | 768.80 | 6306.67 | 15.71 | 193.38 | 36.18 | 9998.17 |
| vllm_w4a | warmup | True | 510.7 | 665.77 | 1521.23 | 8.47 | 138.08 | 20.53 | 1967.52 |
| vllm_w4a | w1_c1 | True | 150.5 | 57.09 | 66.56 | 6.44 | 6.68 | 6.44 | 1698.48 |
| vllm_w4a | w1_c4 | True | 525.2 | 171.04 | 217.21 | 6.94 | 7.20 | 6.93 | 1938.71 |
| vllm_w4a | w1_c16 | True | 1272.7 | 509.42 | 1281.89 | 8.51 | 129.21 | 10.05 | 2947.38 |
| vllm_w4a | w1_c64 | True | 1801.0 | 734.12 | 4010.77 | 16.46 | 152.83 | 35.38 | 9714.67 |
| vllm_w4a | w1s_c1 | True | 129.9 | 55.21 | 2344.49 | 6.52 | 6.74 | 6.52 | 1718.81 |
| vllm_w4a | w1s_c16 | True | 1420.3 | 403.01 | 698.63 | 8.78 | 10.34 | 9.76 | 2867.83 |
| vllm_w4a | w1s_c64 | True | 1924.0 | 1384.91 | 2665.68 | 17.30 | 165.17 | 27.93 | 8516.02 |

## What each server logged

### nano_w4a

```text
INFO:src.serving.nano_vllm.core:nano-vLLM: prefix cache off (hybrid model: cached KV has no state)
INFO:src.serving.nano_vllm.core:nano-vLLM state pool: 64 slots, 3.12 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
INFO:src.serving.nano_vllm.core:nano-vLLM KV cache: 46859 blocks (749744 tokens, 22.88 GiB); 8.66 GiB already on the GPU of 39.49 GiB (PyTorch reserved 7.87, allocated 7.46), activation peak 0.35 GiB for 2048 tokens (allocated before: 7.46 GiB)
INFO:src.serving.nano_vllm.model_runner:nano-vLLM captured decode CUDA graphs for batch sizes [1, 2, 4, 8, 16, 24, 32, 48, 64] in 0.5 s
```

### vllm_w4a

```text
(APIServer pid=11474) INFO 11-22 10:21:40 [startup.py:38]  ▄▄ ▄█ █     █     █ ▀▄▀ █  version 0.34.0
(APIServer pid=11474) INFO 11-22 10:21:44 [model.py:1041] Disabled mm_prefix attention mode because multimodal inputs are configuration-disabled. Attention backends without mm_prefix support may now be selected.
(APIServer pid=11474) INFO 11-22 10:21:44 [config.py:1097] Mamba cache mode is set to 'align' for Qwen3_5ForConditionalGeneration by default when prefix caching is enabled
(APIServer pid=11474) INFO 11-22 10:21:44 [vllm.py:815] Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.
(EngineCore pid=11622) INFO 11-22 10:22:00 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', speculative_config=None, tokenizer='/content/p0/q35/models/Qwen3.5-9B-AWQ-4bit', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=8192, downl
(EngineCore pid=11622) INFO 11-22 10:22:04 [__init__.py:949] Using MarlinLinearKernel for mixed-precision linear
(EngineCore pid=11622) INFO 11-22 10:22:04 [compressed_tensors_wNa16.py:151] Using MarlinLinearKernel for CompressedTensorsWNA16
(EngineCore pid=11622) INFO 11-22 10:22:04 [qwen_gdn_linear_attn.py:379] Using Triton/FLA GDN prefill kernel (requested=auto, head_k_dim=128).
(EngineCore pid=11622) INFO 11-22 10:22:04 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
(EngineCore pid=11622) INFO 11-22 10:22:04 [flash_attn.py:1131] Using FlashAttention version 2
(EngineCore pid=11622) INFO 11-22 10:22:09 [interface.py:1120] Setting attention block size to 576 tokens to ensure that attention page size is >= mamba page size.
(EngineCore pid=11622) INFO 11-22 10:22:09 [interface.py:1144] Padding mamba page size by 9.92% to ensure that mamba page size and attention page size are exactly equal.
(EngineCore pid=11622) INFO 11-22 10:22:09 [utils.py:419] Using LBNHC KV cache layout.
(EngineCore pid=11622) INFO 11-22 10:22:13 [gpu_worker.py:795] Available KV cache memory: 31.22 GiB
(EngineCore pid=11622) INFO 11-22 10:22:13 [kv_cache_utils.py:861] kv cache group sizes (576, 576, 576, 576)
(EngineCore pid=11622) INFO 11-22 10:22:13 [qwen_triton_warmup.py:405] Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.
(EngineCore pid=11622) INFO 11-22 10:22:15 [breakable_cudagraph.py:302] Breakable CUDA graph enabled

Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]
Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:00<00:07,  6.38it/s]
Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:08,  5.48it/s]
Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:00<00:08,  5.67it/s]
Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:08, 

Capturing CUDA graphs (FULL):   0%|        
```


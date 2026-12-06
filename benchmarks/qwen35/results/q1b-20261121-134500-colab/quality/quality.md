| label | checkpoint | perplexity | top-1 agreement | tokens |
|---|---|---|---|---|
| vllm_bf16 | Qwen3.5-9B | 8.309 | reference | 131008 |
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.695 | 89.86% vs vllm_bf16 | 131008 |
| nano_bf16 | Qwen3.5-9B | 8.305 | 98.72% vs vllm_bf16 | 131008 |

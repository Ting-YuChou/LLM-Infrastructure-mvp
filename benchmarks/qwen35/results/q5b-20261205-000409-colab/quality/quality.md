| label | checkpoint | perplexity | top-1 agreement | tokens |
|---|---|---|---|---|
| vllm_w4a | Qwen3.5-9B-AWQ-4bit | 8.699 | reference | 131008 |
| paged_w4a | Qwen3.5-9B-AWQ-4bit | 8.689 | 98.71% vs vllm_w4a | 131008 |
| paged_w4a_kvfp8 | Qwen3.5-9B-AWQ-4bit | 8.688 | 98.20% vs vllm_w4a | 131008 |
| paged_w4a_kvint8 | Qwen3.5-9B-AWQ-4bit | 8.689 | 98.59% vs vllm_w4a | 131008 |

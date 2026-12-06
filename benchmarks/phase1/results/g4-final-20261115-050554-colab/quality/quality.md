# Teacher-forced quality (288627 tokens, chunks of 2048)

| config | attention | linear | weights | KV cache | weight GiB | perplexity | top-1 agreement |
|---|---|---|---|---|---:|---:|---:|
| bf16_triton | triton | triton | none | auto | 15.0 | 7.233 | - |
| awq_triton | triton | triton | awq | auto | 5.4 | 7.563 | 90.06% vs bf16_triton |
| vllm_bf16 | vllm | vllm | none | auto | - | 7.232 | 98.82% vs bf16_triton |
| vllm_awq | vllm | vllm | awq_marlin | auto | - | 7.560 | 90.10% vs bf16_triton |

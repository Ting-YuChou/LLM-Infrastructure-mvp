# Teacher-forced quality (288915 tokens, chunks of 256)

| config | attention | linear | weights | KV cache | weight GiB | perplexity | top-1 agreement |
|---|---|---|---|---|---:|---:|---:|
| bf16_triton | triton | triton | none | auto | 15.0 | 12.419 | - |
| awq_triton | triton | triton | awq | auto | 5.4 | 12.984 | 88.67% vs bf16_triton |
| vllm_bf16 | vllm | vllm | none | auto | - | 12.416 | 98.73% vs bf16_triton |
| vllm_awq | vllm | vllm | awq_marlin | auto | - | 12.977 | 88.67% vs bf16_triton |

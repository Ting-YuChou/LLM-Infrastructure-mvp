# GEMM time per projection inside decode (nsys, median µs per call)

| run | qkv | o_proj | gate_up | down | per layer | calls per projection |
|---|---:|---:|---:|---:|---:|---:|
| vllm_awq_b1 | 14.0 | 10.0 | 44.7 | 24.1 | 92.9 | 1024 |
| vllm_awq_b16 | 14.6 | 10.3 | 46.9 | 24.6 | 96.5 | 1024 |
| vllm_awq_b64 | 20.6 | 17.5 | 55.2 | 35.2 | 128.5 | 1024 |

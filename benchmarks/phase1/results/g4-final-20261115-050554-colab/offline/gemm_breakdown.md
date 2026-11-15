# GEMM time per projection inside decode (nsys, median µs per call)

| run | qkv | o_proj | gate_up | down | per layer | calls per projection |
|---|---:|---:|---:|---:|---:|---:|
| nano_b1 | 12.2 | 9.3 | 43.1 | 23.7 | 88.3 | 1984 |
| vllm_awq_b1 | 13.9 | 10.0 | 44.7 | 24.0 | 92.6 | 1024 |
| nano_b64 | 21.7 | 17.4 | 55.6 | 35.7 | 130.4 | 1984 |
| vllm_awq_b64 | 20.5 | 17.5 | 55.3 | 35.2 | 128.5 | 1024 |

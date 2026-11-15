# GEMM time per projection inside decode (nsys, median µs per call)

| run | qkv | o_proj | gate_up | down | per layer | calls per projection |
|---|---:|---:|---:|---:|---:|---:|
| nano_b1 | 13.1 | 10.6 | 44.7 | 26.8 | 95.1 | 2016 |
| vllm_awq_b1 | 14.0 | 10.0 | 44.7 | 24.1 | 92.9 | 1024 |
| nano_b16 | 13.9 | 11.8 | 47.2 | 27.8 | 100.6 | 2016 |
| vllm_awq_b16 | 14.7 | 10.3 | 47.0 | 24.6 | 96.7 | 1024 |
| nano_b64 | 21.8 | 19.5 | 55.9 | 35.9 | 133.1 | 2016 |
| vllm_awq_b64 | 20.6 | 17.5 | 55.4 | 35.4 | 128.8 | 1024 |

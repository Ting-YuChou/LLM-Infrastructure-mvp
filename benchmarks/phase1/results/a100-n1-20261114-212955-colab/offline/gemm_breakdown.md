# GEMM time per projection inside decode (nsys, median µs per call)

| run | qkv | o_proj | gate_up | down | per layer | calls per projection |
|---|---:|---:|---:|---:|---:|---:|
| nano_b1 | 16.2 | 14.7 | 52.3 | 30.1 | 113.3 | 2016 |
| vllm_awq_b1 | 16.4 | 14.7 | 55.6 | 31.0 | 117.8 | 1024 |
| nano_b16 | 16.2 | 15.2 | 55.9 | 32.5 | 119.9 | 2016 |
| vllm_awq_b16 | 17.9 | 16.3 | 58.6 | 33.2 | 126.1 | 1024 |
| nano_b64 | 32.7 | 28.3 | 87.3 | 56.3 | 204.6 | 2016 |
| vllm_awq_b64 | 35.0 | 30.3 | 89.8 | 65.9 | 220.9 | 1024 |

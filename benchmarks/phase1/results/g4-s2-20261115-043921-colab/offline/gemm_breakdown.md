# GEMM time per projection inside decode (nsys, median µs per call)

| run | qkv | o_proj | gate_up | down | per layer | calls per projection |
|---|---:|---:|---:|---:|---:|---:|
| nano_b1 | 12.2 | 9.3 | 43.1 | 23.7 | 88.3 | 1984 |
| nano_b32 | 15.1 | 12.0 | 45.6 | 26.1 | 98.8 | 1984 |
| nano_b64 | 21.7 | 17.4 | 55.6 | 35.7 | 130.4 | 1984 |
| nano_b256 | 47.0 | 34.5 | 186.3 | 98.2 | 366.0 | 1984 |

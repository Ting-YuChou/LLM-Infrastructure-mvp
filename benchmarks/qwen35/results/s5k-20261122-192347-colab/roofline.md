# Qwen3.5-9B decode roofline, A100 40GB

HBM 1555 GB/s, 312 BF16 TFLOPs, context 1024 tokens.

| quantity | value |
|---|---|
| linear parameters | 6.92 B (24 GDN + 8 attention layers) |
| lm_head | 1.02 B = 2.03 GB in BF16 |
| recurrent state per sequence | 48 MiB (fp32) |
| conv state per sequence | 1.12 MiB (bf16) |
| KV per token | 32 KiB (bf16) |

## bf16

Weights per step (GB): gdn_proj 3.22, gdn_gates 0.01, attn_proj 0.94, mlp 9.66, lm_head 2.03.

| batch | weights GB | state GB | KV GB | memory ms | compute ms | floor ms | tok/s | bound |
|---|---|---|---|---|---|---|---|---|
| 1 | 15.87 | 0.10 | 0.03 | 10.29 | 0.05 | 10.29 | 97 | memory |
| 16 | 15.87 | 1.61 | 0.54 | 11.59 | 0.82 | 11.59 | 1381 | memory |
| 64 | 15.87 | 6.44 | 2.15 | 15.73 | 3.28 | 15.73 | 4068 | memory |
| 128 | 15.87 | 12.88 | 4.29 | 21.25 | 6.57 | 21.25 | 6022 | memory |
| 256 | 15.87 | 25.77 | 8.59 | 32.30 | 13.13 | 32.30 | 7925 | memory |

## w4_all_g32

Weights per step (GB): gdn_proj 0.91, gdn_gates 0.01, attn_proj 0.26, mlp 2.72, lm_head 2.03.

| batch | weights GB | state GB | KV GB | memory ms | compute ms | floor ms | tok/s | bound |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.93 | 0.10 | 0.03 | 3.90 | 0.05 | 3.90 | 256 | memory |
| 16 | 5.93 | 1.61 | 0.54 | 5.20 | 0.82 | 5.20 | 3078 | memory |
| 64 | 5.93 | 6.44 | 2.15 | 9.34 | 3.28 | 9.34 | 6852 | memory |
| 128 | 5.93 | 12.88 | 4.29 | 14.86 | 6.57 | 14.86 | 8611 | memory |
| 256 | 5.93 | 25.77 | 8.59 | 25.91 | 13.13 | 25.91 | 9879 | memory |

## w4_mlp_g128

Weights per step (GB): gdn_proj 3.22, gdn_gates 0.01, attn_proj 0.94, mlp 2.73, lm_head 2.03.

| batch | weights GB | state GB | KV GB | memory ms | compute ms | floor ms | tok/s | bound |
|---|---|---|---|---|---|---|---|---|
| 1 | 8.94 | 0.10 | 0.03 | 5.84 | 0.05 | 5.84 | 171 | memory |
| 16 | 8.94 | 1.61 | 0.54 | 7.13 | 0.82 | 7.13 | 2244 | memory |
| 64 | 8.94 | 6.44 | 2.15 | 11.27 | 3.28 | 11.27 | 5677 | memory |
| 128 | 8.94 | 12.88 | 4.29 | 16.80 | 6.57 | 16.80 | 7620 | memory |
| 256 | 8.94 | 25.77 | 8.59 | 27.85 | 13.13 | 27.85 | 9193 | memory |

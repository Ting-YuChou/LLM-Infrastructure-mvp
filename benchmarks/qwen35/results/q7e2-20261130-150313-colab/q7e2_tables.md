# Q7e2 tables: q7e2-20261130-150313-colab

## Memory at startup (each server's log)

**nano_q7e2_dslots**
- state pool: 64 slots, 3.12 GiB; 176 state checkpoints, 8.44 GiB; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 9954 blocks (159264 tokens, 8.51 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)

**nano_q7e2_dkv**
- state pool: 64 slots and 16 staging slots, 3.93 GiB with a checkpoint's buffer; state checkpoints in KV blocks; a decode step's peak 0.03 GiB (kept by the decode graphs)
- KV cache: 18880 blocks (302080 tokens, 16.13 GiB); 12.61 GiB already on the GPU of 39.49 GiB (PyTorch reserved 12.08, allocated 12.04), activation peak 1.17 GiB for 1536 tokens (allocated before: 12.02 GiB)

## specpchi, slots against kv (same VM)

| workload | tok/s slots | tok/s kv | TTFT p50 slots | TTFT p50 kv | TTFT p99 slots | TTFT p99 kv | TPOT p50 slots | TPOT p50 kv | ITL p99 slots | ITL p99 kv | E2EL mean slots | E2EL mean kv | kv tok/s / slots | accept slots | accept kv | output tokens slots / kv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fewshot_c16 | 2,298 | 2,315 | 68.39 | 69.25 | 530.72 | 501.11 | 5.19 | 5.12 | 35.99 | 33.73 | 820.66 | 814.03 | 1.007 | 4.67 | 4.73 | 8204 / 8228 |
| fewshot_c64 | 3,452 | 3,437 | 149.95 | 137.40 | 672.18 | 693.94 | 16.22 | 16.20 | 90.85 | 90.83 | 2,240 | 2,229 | 0.996 | 4.27 | 4.08 | 33325 / 33088 |
| docqa_c16 | 1,234 | 1,231 | 88.17 | 100.59 | 3,767 | 3,808 | 7.13 | 7.10 | 125.41 | 128.11 | 2,485 | 2,498 | 0.998 | 3.09 | 3.06 | 12652 / 12678 |
| docqa_c64 | 2,195 | 2,170 | 122.22 | 123.92 | 9,782 | 9,838 | 18.00 | 18.36 | 132.49 | 133.58 | 6,360 | 6,424 | 0.989 | 2.65 | 2.73 | 57120 / 57019 |

Q6's nano_q6s (another VM, checkpoint slots), for scale:

| workload | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean |
|---|---|---|---|---|---|---|
| fewshot_c16 | 2,449 | 66.33 | 229.97 | 5.34 | 35.93 | 759.41 |
| fewshot_c64 | 3,419 | 148.24 | 659.15 | 16.31 | 86.68 | 2,267 |
| docqa_c16 | 1,219 | 93.22 | 3,756 | 7.47 | 123.84 | 2,505 |
| docqa_c64 | 2,187 | 130.73 | 9,975 | 17.98 | 134.45 | 6,366 |

## Counters around each workload (/stats)

| workload | server | preemptions | prefix hit tokens | tokens recomputed (queried) | checkpoints written | checkpoint hits | checkpoints evicted | checkpoint blocks after | checkpoints after (most) |
|---|---|---|---|---|---|---|---|---|---|
| fewshot_c16 | nano_q7e2_dslots | 0 | 131840 | 0 | 68 | 63 | 0 | 0 | 84 (176) |
| fewshot_c16 | nano_q7e2_dkv | 0 | 132320 | 0 | 68 | 63 | 0 | 4788 | 84 (331) |
| fewshot_c64 | nano_q7e2_dslots | 0 | 544768 | 0 | 256 | 256 | 164 | 0 | 176 (176) |
| fewshot_c64 | nano_q7e2_dkv | 0 | 544768 | 0 | 256 | 256 | 71 | 15333 | 269 (331) |
| docqa_c16 | nano_q7e2_dslots | 0 | 129760 | 0 | 116 | 48 | 116 | 0 | 176 (176) |
| docqa_c16 | nano_q7e2_dkv | 0 | 129760 | 0 | 116 | 48 | 163 | 12654 | 222 (331) |
| docqa_c64 | nano_q7e2_dslots | 0 | 647616 | 0 | 369 | 224 | 369 | 0 | 176 (176) |
| docqa_c64 | nano_q7e2_dkv | 0 | 645824 | 0 | 370 | 224 | 423 | 9633 | 169 (331) |

## GPU tests (the Qwen engine tests under the kv default, the spec file's engine tests)

`114 passed in 783.27s (0:13:03)`


## checks (kv against slots; positive: kv better, |change| < 2%: a tie)

- fewshot_c16: tok/s +0.7%, TTFT p50 -1.2%, TTFT p99 +5.9%, TPOT p50 +1.4%, ITL p99 +6.7%, E2EL mean +0.8%; checkpoint hits slots 63, kv 63; preemptions slots 0, kv 0
- fewshot_c64: tok/s -0.4%, TTFT p50 +9.1%, TTFT p99 -3.1%, TPOT p50 +0.1%, ITL p99 +0.0%, E2EL mean +0.5%; checkpoint hits slots 256, kv 256; preemptions slots 0, kv 0
- docqa_c16: tok/s -0.2%, TTFT p50 -12.3%, TTFT p99 -1.1%, TPOT p50 +0.5%, ITL p99 -2.1%, E2EL mean -0.5%; checkpoint hits slots 48, kv 48; preemptions slots 0, kv 0
- docqa_c64: tok/s -1.1%, TTFT p50 -1.4%, TTFT p99 -0.6%, TPOT p50 -1.9%, ITL p99 -0.8%, E2EL mean -1.0%; checkpoint hits slots 224, kv 224; preemptions slots 0, kv 0

- tok/s: kv within 2% of slots or better in every cell


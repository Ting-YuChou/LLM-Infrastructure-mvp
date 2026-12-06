# Q7b tables: q7b-20261129-162119-colab

## No drafter

| level | server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | lengths min / median / max | accept length | preemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1 | nano_q7t | **177.21** | **27.15** | **29.77** | **5.62** | **5.97** | **63,874** | 45276 | 5,988 / 11,452 / 16,384 (1 at 16,384) | — | 0 |
| c1 | vllm_q7t | 150.53 | 50.12 | 51.43 | 6.65 | 6.99 | 96,969 | 58389 | 9,237 / 16,384 / 16,384 (3 at 16,384) | — | 0 |
| c16 | nano_q7t | **1,388** | **131.33** | **183.75** | **9.52** | **12.51** | **121,525** | 411295 | 3,075 / 16,384 / 16,384 (18 at 16,384) | — | 0 |
| c16 | vllm_q7t | 1,323 | 218.21 | 242.51 | 10.54 | 13.67 | 149,612 | 453866 | 2,371 / 16,384 / 16,384 (23 at 16,384) | — | 0 |

**Bold**: nano's best of the group, as good as or better than every opponent of the group.

## Drafter

| level | server | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 | E2EL mean | output tokens | lengths min / median / max | accept length | preemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1 | nano_q7ts | **619.44** | **27.44** | **31.23** | **1.43** | **8.94** | **18,687** | 46303 | 6,526 / 11,696 / 16,384 (2 at 16,384) | 5.20 | 0 |
| c1 | vllm_q7t_df15 | 530.65 | 76.82 | 77.74 | 1.85 | 19.68 | 21,799 | 46272 | 5,578 / 12,155 / 16,384 (2 at 16,384) | 8.48 | 0 |
| c1 | vllm_q7t_df7 | 427.63 | 74.34 | 76.47 | 2.30 | 18.10 | 35,473 | 60678 | 11,526 / 16,384 / 16,384 (3 at 16,384) | 6.27 | 0 |
| c1 | vllm_q7t_mtp2 | 223.83 | 66.45 | 69.91 | 4.38 | 16.71 | 51,606 | 46205 | 5,966 / 11,928 / 16,384 (2 at 16,384) | 2.87 | 0 |
| c16 | nano_q7ts | 1,876 | 200.39 | 12,538 | 6.47 | 37.35 | 99,224 | 434661 | 4,368 / 16,384 / 16,384 (20 at 16,384) | 3.88 | 13 |
| c16 | nano_q7ts_ck16 | 2,233 | **125.11** | **201.49** | 5.90 | **30.27** | 81,453 | 435118 | 2,544 / 16,384 / 16,384 (20 at 16,384) | 3.94 | 0 |
| c16 | vllm_q7t_df15 | 2,367 | 201.39 | 267.79 | 5.84 | 60.15 | 78,113 | 428005 | 2,545 / 16,384 / 16,384 (20 at 16,384) | 8.58 | 0 |
| c16 | vllm_q7t_df7 | 2,383 | 172.25 | 274.78 | 5.72 | 42.43 | 76,536 | 429055 | 2,830 / 15,953 / 16,384 (16 at 16,384) | 6.13 | 0 |
| c16 | vllm_q7t_mtp2 | 1,592 | 141.22 | 254.87 | 7.99 | 31.57 | 99,613 | 397180 | 1,839 / 16,132 / 16,384 (15 at 16,384) | 2.83 | 0 |

**Bold**: nano's best of the group, as good as or better than every opponent of the group.

## Every loss (nano's best server of a group, and its default where it is not the best)

| group | nano | level | metric | nano | opponent | who | worse by |
|---|---|---|---|---|---|---|---|
| drafter | nano's best | c16 | tok/s | 2,233 | 2,383 | vllm_q7t_df7 | 6.8% |
| drafter | nano default | c16 | tok/s | 1,876 | 2,383 | vllm_q7t_df7 | 27.1% |
| drafter | nano default | c16 | TTFT p50 | 200.39 | 141.22 | vllm_q7t_mtp2 | 41.9% |
| drafter | nano default | c16 | TTFT p99 | 12,538 | 254.87 | vllm_q7t_mtp2 | 4819.3% |
| drafter | nano's best | c16 | TPOT p50 | 5.90 | 5.72 | vllm_q7t_df7 | 3.0% |
| drafter | nano default | c16 | TPOT p50 | 6.47 | 5.72 | vllm_q7t_df7 | 13.1% |
| drafter | nano default | c16 | ITL p99 | 37.35 | 31.57 | vllm_q7t_mtp2 | 18.3% |
| drafter | nano's best | c16 | E2EL mean | 81,453 | 76,536 | vllm_q7t_df7 | 6.4% |
| drafter | nano default | c16 | E2EL mean | 99,224 | 76,536 | vllm_q7t_df7 | 29.6% |

## ms a token by output position (long_positions.py; estimated: chunks of several tokens)

**math_think_c1**

| server | positions | tokens a chunk | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|
| nano_q7t | exact | 1.00 | 5.504 (8,191) | 5.539 (8,191) | 5.614 (13,293) | 5.790 (15,597) |
| vllm_q7t | exact | 1.00 | 6.454 (8,188) | 6.519 (8,192) | 6.607 (16,384) | 6.759 (25,621) |
| nano_q7ts | exact | 1.00 | 1.070 (8,191) | 0.847 (8,191) | 1.234 (13,534) | 2.578 (16,383) |
| vllm_q7t_df15 | estimated | 8.58 | 1.567 (8,213) | 1.679 (8,188) | 1.866 (13,484) | 2.144 (16,383) |
| vllm_q7t_df7 | estimated | 6.27 | 1.891 (8,203) | 2.047 (8,185) | 2.252 (16,388) | 2.596 (27,898) |
| vllm_q7t_mtp2 | estimated | 2.86 | 3.651 (8,191) | 3.943 (8,191) | 4.341 (13,440) | 5.227 (16,380) |

Each cell: ms a token (the tokens in that bucket, all requests).

**math_think_c16**

| server | positions | tokens a chunk | 0-2048 | 2048-4096 | 4096-8192 | 8192-16384 |
|---|---|---|---|---|---|---|
| nano_q7t | exact | 1.00 | 8.313 (65,530) | 8.927 (63,991) | 9.671 (115,642) | 9.934 (166,101) |
| vllm_q7t | exact | 1.00 | 9.086 (65,504) | 9.676 (63,811) | 10.470 (122,841) | 11.315 (201,678) |
| nano_q7ts | exact | 1.00 | 5.217 (65,530) | 5.102 (65,530) | 6.652 (118,916) | 9.071 (184,652) |
| nano_q7ts_ck16 | exact | 1.00 | 4.811 (65,530) | 5.021 (63,979) | 5.464 (118,595) | 7.046 (186,982) |
| vllm_q7t_df15 | estimated | 8.61 | 5.912 (65,635) | 6.045 (63,963) | 6.031 (119,921) | 5.573 (178,454) |
| vllm_q7t_df7 | estimated | 6.11 | 5.314 (65,607) | 5.652 (64,261) | 5.918 (120,105) | 5.697 (179,051) |
| vllm_q7t_mtp2 | estimated | 2.82 | 7.035 (65,345) | 7.625 (63,473) | 8.409 (116,299) | 8.290 (152,031) |

Each cell: ms a token (the tokens in that bucket, all requests).

## Where greedy outputs part (characters of the same request's text)

| level | servers | requests | identical | common prefix min / median / max (characters) | lengths of the first (characters, median) |
|---|---|---|---|---|---|
| c1 | nano_q7t / vllm_q7t | 4 | 0 | 0 / 1,009 / 1,781 | 22,965 |
| c1 | nano_q7t / nano_q7ts | 4 | 0 | 383 / 988 / 1,632 | 22,965 |
| c1 | vllm_q7t / vllm_q7t_df15 | 4 | 0 | 390 / 1,448 / 2,646 | 40,058 |
| c1 | nano_q7ts / vllm_q7t_df15 | 4 | 0 | 0 / 1,150 / 1,549 | 23,096 |
| c16 | nano_q7t / vllm_q7t | 32 | 0 | 46 / 858 / 4,449 | 32,940 |
| c16 | nano_q7t / nano_q7ts | 32 | 0 | 7 / 755 / 2,303 | 32,940 |
| c16 | vllm_q7t / vllm_q7t_df15 | 32 | 0 | 55 / 934 / 4,972 | 36,824 |
| c16 | nano_q7ts / vllm_q7t_df15 | 32 | 0 | 7 / 671 / 5,013 | 35,308 |


# nano_vllm

An LLM inference engine written from scratch, with its own Triton and CUDA
kernels. It serves Llama 3.1 8B Instruct behind an OpenAI-compatible API, and
on one A100 it decodes faster than vLLM 0.19.1 in BF16, with an FP8 KV cache,
and with 4-bit weights, greedy or sampled. With the public DFlash drafter it
does lossless speculative decoding, and on the AWQ checkpoint it serves more
tokens per second than vLLM 0.33.0 with the same drafter at every load measured.

It also serves Qwen3.5-9B, a hybrid of Gated DeltaNet and attention layers.
Against vLLM 0.34.0 and SGLang 0.5.23, loading the same 4-bit checkpoint on the
same GPU, nano has the highest tok/s in every cell of the final comparison but
one tie, with or without speculative decoding
([results](#results-qwen35-9b)).

All numbers below come from a Google Colab A100-SXM4-40GB. Each Llama 3.1 8B
comparison was measured in a single run on a single VM, except the speculative
decoding baselines, which come from an earlier VM of the same type.

## Results: Llama 3.1 8B

### Speculative decoding (DFlash drafter)

nano loads `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`, the drafter vLLM and
SGLang load: 5 layers that draft a block of 9 tokens in one forward. The
target verifies the block in one step and keeps the drafts up to its first
disagreement, so the output is the target's own. Real prompts sent to
`/v1/completions`, requests stop at EOS or 256 tokens, output tok/s at
temperature 0 (vLLM 0.33.0, SGLang 0.5.23):

| workload | AWQ: nano + DFlash | nano, no drafter | vLLM + DFlash | BF16: nano + DFlash | vLLM + DFlash | SGLang + DFlash |
|---|---:|---:|---:|---:|---:|---:|
| alpaca c=1 | **455** | 207 | 380 | **224** | 220 | 196 |
| alpaca c=16 | **3252** | 2538 | 2084 | **2041** | 1910 | 1652 |
| alpaca c=64 | 5946 | **5978** | 2943 | **5190** | 3327 | 2915 |
| humaneval c=1 | **677** | 206 | 589 | **344** | 322 | 295 |
| humaneval c=16 | **3607** | 2523 | 2950 | 2772 | **2806** | 2456 |
| humaneval c=64 | **5697** | 5150 | 4204 | **5537** | 4576 | 4168 |
| gsm8k c=1 | **511** | 206 | 434 | **259** | 256 | 222 |
| long context c=1 | **304** | 177 | 245 | **174** | 161 | 157 |

- **AWQ target**: above vLLM + DFlash at all 16 (workload, load) points, by
  1.09× to 2.02×, and never below 0.99× of nano without a drafter. With the
  drafter's weights quantized to 4 bits at load, c=1 rises to 512 / 764 / 576
  / 333 tok/s.
- **BF16 target**: above SGLang everywhere. Against vLLM it is level (0.98× to
  1.02×) where every step verifies the whole block, and 1.04× to 1.56× ahead
  elsewhere.
- **Sampled requests** (temperature 0.7, top-p 0.9) give the tokens of the same
  seed without a drafter: the drafter draws with the target's noise for the
  same position. AWQ c=1: 436 tok/s on alpaca against vLLM's 371, 667 on
  humaneval against 556.
- **High load**: at c=64 a plain decode step yields as many tokens per
  millisecond as a cycle, and nano runs plain steps there. vLLM keeps
  drafting and falls below its own server without a drafter (AWQ alpaca
  c=64: 2943 with DFlash, 5092 without).
- **Cost**: with a drafter, TTFT p50 on alpaca (AWQ) is 9.6 / 28.4 / 41.7 /
  56.6 ms at c=1/4/16/64, against 9.7 / 15.9 / 18.9 / 47.5 without one (vLLM
  AWQ + DFlash: 24.1 / 31.0 / 71.8 / 214.3).

Where it comes from:

- A cycle (draft, draw, verify, draw, accept) is one CUDA graph: 7.19 ms for
  one AWQ sequence with 10 verify rows, against 4.80 ms for a plain decode step.
- Verify attention reads a sequence's KV once for all of its rows and query
  heads (`kernels/block_attention.py`).
- Each step picks its verify length (1, 3, 5 or 10 rows per sequence) from the
  graphs' step times measured at startup and the acceptance at each draft
  depth so far; a length of 1 is a plain decode step.
- A cycle computes its positions, KV slots and next anchor on the device, so
  the next cycle is launched before the one in flight reaches the host
  (1.01× to 1.09× serving).

### 4-bit weights: the same AWQ checkpoint as vLLM

nano loads vLLM's AutoAWQ checkpoint
(`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`) and runs it through its
own W4A16 GEMM; vLLM runs it through Marlin (`awq_marlin`). Offline decode, ms
per step, CUDA graphs on both sides:

| batch / prompt | nano AWQ | vLLM AWQ | speedup |
|---|---:|---:|---:|
| 1 / 128 | 4.80 | 5.55 | 1.16× |
| 16 / 1024 | 6.77 | 7.86 | 1.16× |
| 64 / 1024 | 14.95 | 16.20 | 1.08× |
| 128 / 1024 | 26.61 | 27.35 | 1.03× |
| 256 / 512 | 37.07 | 38.88 | 1.05× |

- Same quality: wikitext-2 perplexity 7.562 against vLLM's 7.560 (BF16:
  7.232; nano's earlier round-to-nearest W4A16 reached 8.023), and a real
  layer dequantizes to exactly vLLM's values.
- The GEMMs alone (nsys, inside the decode graph) run 1.03–1.07× faster than
  Marlin per layer from b=1 to 128.
- Up to 64 rows lm_head runs in int8 with a scale per vocab row, 0.30–0.36 ms
  less per step, at +0.001% perplexity and 99.01% top-1 agreement with BF16;
  past 64 rows it uses the BF16 weight.

Online (`vllm bench serve`, random 1024-token prompts, 256 output tokens),
nano serves 204 / 1,679 / 2,107 tok/s at c=1/16/64 against vLLM AWQ's
172 / 1,502 / 1,941, with ITL p50 4.85 / 6.79 / 15.01 ms against
5.75 / 7.88 / 16.35. An uncached 1024-token prompt's TTFT p50 is 89 ms
against 95 at c=1, and 350 ms against 645 at c=16.

### BF16 and FP8 KV cache

Offline decode, ms per step:

| | b=1 | b=16 | b=64 |
|---|---:|---:|---:|
| nano BF16 | **12.05** | **14.13** | **22.60** |
| vLLM BF16 (FlashAttention 2) | 12.60 | 14.82 | 23.04 |
| nano FP8 KV | **12.01** | **13.81** | **20.87** |
| vLLM FP8 KV (FlashInfer) | 13.05 | 14.50 | 21.30 |

FP8 KV holds 1.94× as many tokens (157,744 → 305,920) and raises wikitext-2
perplexity by only 0.22%. The A100 has no FP8 instructions, and Triton 3.6
rejects `float8e4nv` on sm80 (as does vLLM's Triton backend), so the kernels
decode e4m3 with integer ops. Under shared-prefix load that overflows the BF16
cache, nano's TTFT p50 is 160 ms against vLLM FP8's 259 ms.

### Sampling (temperature 0.7, top-p 0.9)

The server's default sampling, offline decode, ms per step:

| | b=1 | b=16 | b=64 |
|---|---:|---:|---:|
| nano W4A16 (round-to-nearest weights) | **5.11** | **7.11** | **15.13** |
| vLLM AWQ | 5.81 | 9.33 | 18.11 |
| nano BF16 | **12.03** | **14.14** | **22.68** |
| vLLM BF16 | 12.87 | 16.15 | 24.76 |

Sampling adds 0.02–0.13 ms to nano's decode step and 0.26–1.91 ms to vLLM's.
nano's sampler never sorts. It finds the exact top-k and top-p cutoffs with
radix histograms over the logits' 16-bit keys, splits each row across many
blocks, and draws with an exponential race from Philox, so a request's tokens
do not depend on the batch it runs in. On its own it runs 3.5–30× faster than
vLLM's sampling path at every batch size from 1 to 256.

Online with the same sampling (`vllm bench serve`, random 1024-token prompts,
BF16), nano's ITL p50 is 12.05 / 14.16 / 22.73 ms at c=1/16/64 against vLLM's
13.05 / 16.27 / 25.00, and nano serves 1,833 tok/s at c=64 against 1,692.

### Online serving vs vLLM and SGLang (BF16)

Load from `vllm bench serve`; random 1024-token prompts, 256 output tokens.

| | nano | vLLM | SGLang |
|---|---:|---:|---:|
| throughput, c=64 (tok/s) | **1,997** | 1,976 | 1,284 |
| TPOT p50, c=1 (ms) | **12.09** | 12.81 | 12.60 |
| TTFT p50, c=1 (ms) | **22.4** | 26.6 | – |
| TTFT p50, c=1, uncached prompt (ms) | **76.1** | 81.8 | – |
| shared 2k prefix: req/s · TTFT p50 | **7.84 · 165 ms** | 7.32 · 270 ms | 7.20 · 206 ms |
| ITL p50 with 4k prompts arriving (ms) | **16.36** | 17.22 | 17.05 |

The TTFT rows come from a later run with piecewise CUDA graphs; vLLM was
measured in that same run, and SGLang was not part of it.

### Kernels and starting point

- **Paged decode attention** (Triton): faster than vLLM's FA2 split-KV at 11 of
  12 (batch, context) points, up to 1.44×, and 86–93% of HBM peak at large
  batch × context.
- **Starting point**: the first version of nano took 44.1 ms per token at b=1
  and 619 ms per decode step at b=16. It now takes 12.05 and 14.13 ms.

## Results: Qwen3.5-9B

Qwen3.5-9B has 24 Gated DeltaNet layers, which keep a fixed-size recurrent
state per sequence, and 8 attention layers. nano, vLLM 0.34.0 and SGLang 0.5.23
load the same 4-bit checkpoint, `cyankiwi/Qwen3.5-9B-AWQ-4bit`. nano runs it
losslessly by default (bf16 KV cache, fp32 recurrent states, an exact bf16
`lm_head`): wikitext-2 perplexity 8.692 against vLLM's 8.698, top-1 agreement
98.68%
([q6 quality](../../../benchmarks/qwen35/results/q6-20261128-012931-colab/quality/quality.md)).
Every table links the run it comes from.

### Speculative decoding

nano loads the public DFlash drafter, `z-lab/Qwen3.5-9B-DFlash`, in 4 bits.
Each cell is nano's tok/s over the best opponent server: vLLM without a drafter,
with MTP 1, 2 and 3 and with DFlash 7 and 15, and SGLang without a drafter and
with NEXTN (the sampled and shared-prefix cells ran vLLM without a drafter, with
MTP 3 and with DFlash 7 and 15). Real prompts, up to 256 output tokens, greedy
unless marked, all servers on one VM
([q6 summary](../../../benchmarks/qwen35/results/q6-20261128-012931-colab/summary.md#speculative-decoding)):

| workload | c=1 | c=4 | c=16 | c=64 |
|---|---:|---:|---:|---:|
| alpaca | 1.44× | 1.41× | 1.31× | 1.15× |
| humaneval | 1.64× | 1.44× | 1.17× | 1.38× |
| gsm8k | 1.58× | | 1.33× | |
| gsm8k, thinking on | 1.58× | | 1.34× | |
| long prompts | 1.38× | | 1.15× | |
| alpaca, sampled | 1.35× | | 1.35× | |
| humaneval, sampled | 1.64× | | 1.18× | |
| docqa (shared prefixes) | 1.53× | | 1.27× | 1.28× |
| fewshot (shared prefixes) | 1.61× | | 1.79× | 2.09× |

Geometric mean 1.42×. For example, humaneval c=1: 1,110 tok/s against vLLM
DFlash 15's 677; humaneval c=64: 4,616 against vLLM DFlash 7's 3,336.

### Serving without a drafter

Random 1,024-token prompts and 256 output tokens unless noted, greedy, all
servers on one VM; each cell lists nano / vLLM / SGLang
([q6 summary](../../../benchmarks/qwen35/results/q6-20261128-012931-colab/summary.md#serving)):

| workload | tok/s | TTFT p50 (ms) | mean E2EL (ms) |
|---|---|---|---|
| c=1, prompts sent before | 179 / 151 / 151 | 25 / 57 / 105 | 1,426 / 1,698 / 1,695 |
| c=16, prompts sent before | 1,586 / 1,277 / 1,266 | 114 / 507 / 839 | 2,573 / 3,198 / 3,233 |
| c=64, prompts sent before | 2,106 / 1,804 / 644 | 491 / 733 / 3,611 | 7,728 / 9,027 / 23,963 |
| c=16, new prompts, 128 output tokens | 926 / 816 / 828 | 473 / 640 / 868 | 2,203 / 2,501 / 2,471 |
| c=64, sampled | 2,090 / 1,754 / 649 | 492 / 597 / 3,599 | 7,784 / 9,289 / 23,773 |
| c=16, shared 4,096-token prefixes, 128 output tokens | 718 / 643 / 560 | 209 / 275 / 1,157 | 2,845 / 3,174 / 3,657 |
| Poisson arrivals, 4 req/s | 966 / 954 / 958 | 118 / 225 / 125 | 3,020 / 4,034 / 3,632 |

Over the run's 13 cells, nano has the highest tok/s (geometric mean 1.12×; one
cell, a stream paced at 2 tok/s, is a tie) and the lowest TTFT p50 and mean
E2EL. It loses TPOT p50 and ITL p99 in some c=16 and c=64 cells, where the
winning server runs fewer sequences at a time and its queued requests pay for
it in TTFT and tok/s, and ITL p99 for a stream next to arriving long prompts
(121 ms against vLLM's 64).

### Offline decode

ms a decode step with async scheduling, both engines on one VM
([q6d](../../../benchmarks/qwen35/results/q6d-20261128-171658-colab/offline));
b=256 compares medians:

| batch | nano | vLLM | nano / vLLM |
|---|---:|---:|---:|
| 1 | 6.15 | 6.40 | 0.96 |
| 16 | 8.07 | 8.46 | 0.95 |
| 64 | 15.44 | 16.31 | 0.95 |
| 128 | 26.12 | 26.92 | 0.97 |
| 256 | 45.43 | 45.87 | 0.99 |

At 4,096 to 32,768 tokens of context (batch 1 to 64), nano's step takes 0.94×
to 0.98× of vLLM's
([q7a2 tables](../../../benchmarks/qwen35/results/q7a2-20261129-152311-colab/q7a2_tables.md)).

### Long outputs

| workload | nano tok/s | best opponent | nano / best | run |
|---|---:|---|---:|---|
| c=1, 2 × 16,384 output tokens | 174.7 | 155.1 (SGLang) | 1.13× | [q7a](../../../benchmarks/qwen35/results/q7a-20261129-054740-colab/q7a_tables.md) |
| c=16, 16 × 16,384 | 1,530 | 1,412 (SGLang) | 1.08× | [q7a](../../../benchmarks/qwen35/results/q7a-20261129-054740-colab/q7a_tables.md) |
| c=64, 64 × 8,192 | 2,937 | 2,749 (vLLM) | 1.07× | [q7f](../../../benchmarks/qwen35/results/q7f-20261130-163026-colab/q7f_tables.md) |
| long reasoning c=1, with drafters | 985 | 531 (vLLM DFlash 15) | 1.86× | [q7h](../../../benchmarks/qwen35/results/q7h-20261130-201409-colab/q7h_tables.md), [q7b](../../../benchmarks/qwen35/results/q7b-20261129-162119-colab/q7b_tables.md) |
| long reasoning c=16, with drafters | 3,058 | 2,383 (vLLM DFlash 7) | 1.28× | [q7h](../../../benchmarks/qwen35/results/q7h-20261130-201409-colab/q7h_tables.md), [q7b](../../../benchmarks/qwen35/results/q7b-20261129-162119-colab/q7b_tables.md) |

The first three rows: random 1,024-token prompts, a row's servers on one VM.
Long reasoning: MATH-500's level-5 problems, thinking on, greedy, up to 16,384
output tokens; nano comes from q7h and vLLM from q7b, two VMs (SGLang was not
run).

### int8 KV cache (opt-in)

`KV_CACHE_DTYPE=fp8` stores the attention layers' KV in 8 bits, as int8 codes by
default (`NANO_KV_CODEC=fp8` for e4m3): 16.25 KiB a token against bf16's 32.
Long outputs on one VM
([q5c tables](../../../benchmarks/qwen35/results/q5c-20261205-023322-colab/q5c_tables.md)):

| 1,024-token prompts | bf16 KV | int8 KV |
|---|---:|---:|
| c=16, 16 × 16,384 tokens: tok/s | 1,533 | 1,804 (+17.7%) |
| c=64, 64 × 8,192 tokens: tok/s | 2,939 | 3,491 (+18.8%) |
| c=64: ITL p99 (ms) | 27.3 | 21.3 (−22%) |

On the same VM, vLLM's only 8-bit KV cache on the A100 (`--kv-cache-dtype
int8_per_token_head`) ran c=64 at 2,200 tok/s, 0.80× its bf16 cache; nano's int8
cache is 1.59× that. Against nano's bf16 cache, wikitext-2 perplexity changes by
+0.00% and top-1 agreement is 98.69%
([q5b tables](../../../benchmarks/qwen35/results/q5b-20261205-000409-colab/q5b_tables.md)).
On all 1,319 GSM8K test problems (greedy, thinking off), nano int8 scores
94.77%, nano bf16 94.69% and vLLM bf16 95.22%; neither gap to vLLM is
significant (McNemar p = 0.31 and 0.19;
[q5d tables](../../../benchmarks/qwen35/results/q5d-20261205-050518-colab/q5d_tables.md)).

## What's inside

Engine:

- Continuous batching, with chunked prefill mixed into decode steps; each
  step's prefill chunks fill its token budget, cutting the last prompt
  (`scheduler.py`, `fill_prefill_budget`)
- Paged KV cache sized from free GPU memory, plus a radix-tree prefix cache
  written in C++ with nanobind (`block_manager.py`, `csrc/radix_tree.cpp`)
- The engine core runs in its own process with async scheduling: step N+1
  launches before step N's tokens reach the host (`core.py`, `engine.py`)
- CUDA graphs: full graphs for decode, and piecewise graphs for prefill and
  mixed steps, with attention run eagerly between the pieces (`model_runner.py`)
- Lossless speculative decoding with a DFlash drafter: the drafter and its
  own KV pool (`dflash.py`), cycle graphs chained behind the cycle in flight
  (`model_runner.py`), and the policy that picks each step's verify length
  (`spec.py`)
- An OpenAI-compatible server (`server.py`)

Kernels (`kernels/`):

- `csrc/w4a16.cu`: a Marlin-style W4A16 GEMM.
  - Weights are stored pre-laid-out as `mma.sync` fragments, AWQ's zero points
    as one byte per column and group.
  - A 4-stage `cp.async` pipeline feeds a persistent striped grid.
  - Results are reduced deterministically, with no spin locks.
  - One launch handles up to 512 rows: the rows are split into chunks that
    share weight tiles through L2. Larger batches dequantize and call cuBLAS.
- `w8a16.py`: the int8 lm_head (Triton).
- `csrc/sampler.cu`: sort-free sampling. Top-k / top-p cutoffs come from
  radix histograms over 16-bit logit keys, and tokens are drawn with an
  exponential race keyed by (seed, sequence, position).
- `paged_attention.py`: paged decode attention (split-KV) and prefill attention, in Triton
- `block_attention.py`: attention for a block of rows per sequence, causal for
  the target's verify rows and bidirectional for the drafter, in Triton
- `fp8.py`: the FP8 (e4m3) KV cache codec for A100
- `rope_cache.py`, `rmsnorm.py`, `silu_mul.py`: fused RoPE + KV write, fused
  residual add + RMSNorm, and SiLU-and-mul
- `linear.py`, `csrc/gemv_bf16.cu`: the BF16 decode GEMV, in Triton and in CUDA

Qwen3.5-9B (`qwen35.py`):

- Recurrent-state slots, and checkpoints of those states kept in KV blocks,
  which give the hybrid model a prefix cache (`state_pool.py`)
- Gated DeltaNet kernels: a layer's decode step in one launch
  (`kernels/gdn.py`); prefill with a CUDA delta rule, or FLA's chunked rule for
  long prompts (`gdn_prefill.py`, `gdn_rule.py`, `fla_gdn.py`); a speculative
  step's verify and commit, one launch each (`gdn_verify.py`)
- W4A16 for the checkpoint's group-32 scales (`w4a16_g32.py`,
  `csrc/w4a16_g32*.cu`), and the 248k-vocabulary `lm_head` in two stages: int8
  logits pick the candidate rows, bf16 computes only those (`two_stage_head.py`)
- Triton launches without Triton's per-launch host work (`fast_launch.py`), and
  the 8-bit KV cache in int8 or e4m3 codes (`kv_pairs.py`)

## Run it

```bash
python -m src.serving.nano_vllm.server --config config/nano_vllm_config.yaml
```

Point `model.name` at a Llama checkpoint. An AutoAWQ checkpoint (4 bits, groups
of 128, GEMM format) is detected and loaded as such; `engine.weight_quant: w4a16`
quantizes a BF16 checkpoint to 4 bits at load instead. `engine.kv_cache_dtype:
fp8` turns on the FP8 KV cache. `engine.speculative_model` (a DFlash drafter,
for example `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`) turns on speculative
decoding; `engine.speculative_weight_quant: w4a16` quantizes the drafter to 4
bits at load.

For Qwen3.5-9B, point `model.name` at the BF16 checkpoint or at a
compressed-tensors 4-bit one such as `cyankiwi/Qwen3.5-9B-AWQ-4bit` (quantizing
at load is Llama only). The settings behind its results are in
[benchmarks/qwen35/README.md](../../../benchmarks/qwen35/README.md#run-it).

The benchmarks run on Colab through a single driver script, which starts a VM,
runs the steps and downloads the results:

```bash
BENCH_PHASE=phase1 bash benchmarks/phase0/colab_phase0.sh   # kernels, offline decode
BENCH_PHASE=phase2 bash benchmarks/phase0/colab_phase0.sh   # online serving
BENCH_PHASE=phase3 bash benchmarks/phase0/colab_phase0.sh   # speculative decoding
```

Tests: `pytest tests/unit/test_nano_vllm_*.py` runs on CPU; `pytest tests/gpu`
needs a GPU.

## References

| result | data | write-up |
|---|---|---|
| Speculative decoding: nano with DFlash | [m7-fix summary](../../../benchmarks/phase3/results/m7-fix-20261113-120835-colab/summary.md) | [phase3 README](../../../benchmarks/phase3/README.md), M7 |
| Speculative decoding: vLLM and SGLang baselines | [m0 summary](../../../benchmarks/phase3/results/m0-20261111-074458-colab/summary.md) | [phase3 README](../../../benchmarks/phase3/README.md), M0 |
| AWQ decode and per-layer GEMMs | [awq-a3 summary](../../../benchmarks/phase1/results/awq-a3-20261030-054204-colab/summary.md) | [phase1 README](../../../benchmarks/phase1/README.md), round 6 |
| AWQ quality (nano, vLLM, RTN) | [awq-a1 quality](../../../benchmarks/phase1/results/awq-a1-20261030-034248-colab/quality/quality.md) | same |
| int8 lm_head quality | [awq-a2 quality](../../../benchmarks/phase1/results/awq-a2-20261030-045241-colab/quality/quality.md) | same |
| AWQ online vs vLLM AWQ | [awqserve summary](../../../benchmarks/phase2/results/awqserve-20261030-060945-colab/summary.md) | [phase2 README](../../../benchmarks/phase2/README.md), AWQ online |
| Sampling: kernel and offline decode | [sampler-s2 summary](../../../benchmarks/phase1/results/sampler-s2-20261028-120816-colab/summary.md) | [phase1 README](../../../benchmarks/phase1/README.md), round 5 |
| Sampling online (W1s) | [sampler-serve summary](../../../benchmarks/phase2/results/sampler-serve-20261028-124708-colab/summary.md) | same |
| BF16 / FP8 KV offline decode | [kernels-r4 summary](../../../benchmarks/phase1/results/kernels-r4-20261023-072114-colab/summary.md) | [phase1 README](../../../benchmarks/phase1/README.md), round 1 |
| FP8 KV quality | [kernels-r2 quality](../../../benchmarks/phase1/results/kernels-r2-20261023-065546-colab/quality/quality.md) | same |
| FP8 KV online (capacity, shared prefixes) | [kernels-serve summary](../../../benchmarks/phase2/results/kernels-serve-20261023-075342-colab/summary.md) | same |
| Online serving vs vLLM / SGLang | [final summary](../../../benchmarks/phase2/results/final-20261023-030032-colab/summary.md) | [phase2 README](../../../benchmarks/phase2/README.md) |
| TTFT with piecewise CUDA graphs | [ttft summary](../../../benchmarks/phase2/results/ttft-20261023-041614-colab/summary.md) | [phase2 README](../../../benchmarks/phase2/README.md) |
| Decode attention kernel | [run5 kbench](../../../benchmarks/phase1/results/20261022-p1-run5/kbench/kbench.md) | [phase1 README](../../../benchmarks/phase1/README.md) |
| Baseline and roofline | [phase0 summary](../../../benchmarks/phase0/results/20261022-colab-a100-40gb/summary.md) | [phase0 README](../../../benchmarks/phase0/README.md) |
| Qwen3.5-9B: speculative decoding and serving vs vLLM / SGLang | [q6 summary](../../../benchmarks/qwen35/results/q6-20261128-012931-colab/summary.md) | [qwen35 README](../../../benchmarks/qwen35/README.md) |
| Qwen3.5-9B: quality vs vLLM | [q6 quality](../../../benchmarks/qwen35/results/q6-20261128-012931-colab/quality/quality.md) | same |
| Qwen3.5-9B: offline decode | [q6d offline](../../../benchmarks/qwen35/results/q6d-20261128-171658-colab/offline), [q7a2 tables](../../../benchmarks/qwen35/results/q7a2-20261129-152311-colab/q7a2_tables.md) | same |
| Qwen3.5-9B: long outputs and long reasoning | [q7a](../../../benchmarks/qwen35/results/q7a-20261129-054740-colab/q7a_tables.md), [q7f](../../../benchmarks/qwen35/results/q7f-20261130-163026-colab/q7f_tables.md), [q7h](../../../benchmarks/qwen35/results/q7h-20261130-201409-colab/q7h_tables.md), [q7b](../../../benchmarks/qwen35/results/q7b-20261129-162119-colab/q7b_tables.md) tables | same |
| Qwen3.5-9B: int8 KV cache (speed, quality, GSM8K) | [q5c](../../../benchmarks/qwen35/results/q5c-20261205-023322-colab/q5c_tables.md), [q5b](../../../benchmarks/qwen35/results/q5b-20261205-000409-colab/q5b_tables.md), [q5d](../../../benchmarks/qwen35/results/q5d-20261205-050518-colab/q5d_tables.md) tables | same |

Every run, including failures and fixes, is logged in `LOG.md` in each
`benchmarks/phase*/` directory.

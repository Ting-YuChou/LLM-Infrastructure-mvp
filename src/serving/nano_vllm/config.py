"""Configuration for the nano-vLLM serving backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


def _env(name: str, default: Any = None) -> Any:
    return os.getenv(name, default)


def _optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"none", "null"}:
        return None
    return value


def _optional_int(value: Any) -> Optional[int]:
    text = _optional_str(value)
    return None if text is None else int(text)


def _optional_float(value: Any) -> Optional[float]:
    text = _optional_str(value)
    return None if text is None else float(text)


def _int_tuple(value: Any) -> tuple[int, ...]:
    """A YAML list, or "1,2,4" from the environment."""
    if isinstance(value, str):
        value = [part for part in value.replace(",", " ").split() if part]
    return tuple(int(item) for item in value)


def _bool_value(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _optional_bool(value: Any) -> Optional[bool]:
    """None (unset, empty, "none" or "null"): the model decides."""
    if isinstance(value, bool):
        return value
    text = _optional_str(value)
    return None if text is None else _bool_value(text)


@dataclass
class NanoVLLMConfig:
    """Runtime settings for the nano-vLLM backend."""

    model_name: str = "/workspace/models/nano/checkpoint-final"
    served_model_name: str = "nano-llm-local"
    tokenizer: Optional[str] = None
    trust_remote_code: bool = False
    # "auto" follows the checkpoint's torch_dtype (bfloat16 for Llama 3).
    dtype: str = "auto"
    device: str = "auto"
    max_model_len: int = 2048
    max_new_tokens: int = 256
    kvcache_block_size: int = 16
    # 0: as many blocks as fit in gpu_memory_utilization of the GPU after the
    # weights and a profiled forward pass (CPU: 1024).
    num_kvcache_blocks: int = 0
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 512
    # "mixed": each step decodes every running sequence and spends the rest
    # of max_num_batched_tokens on prefill chunks; "prefill_first": prefill
    # steps and decode steps alternate, and a prefill stalls the decodes.
    scheduling: str = "mixed"
    # A step's later prompts may be cut too, so its prefill chunks use up
    # max_num_batched_tokens (vLLM's chunked prefill); false: only the
    # step's first prompt is ever a partial chunk.
    fill_prefill_budget: bool = True
    # A step's first prompt, when it is longer than the step's budget, takes
    # at most half of it while other prompts wait behind it (what they leave
    # goes back to it).
    share_prefill_budget: bool = False
    # While the waiting prompts hold at least backlog_prefill_tokens tokens
    # still to compute, a step's budget is backlog_max_num_batched_tokens
    # instead (when larger): a burst of arrivals is prefilled in fewer, larger
    # steps, each paying the step's fixed costs (the weights' reads, the 4-bit
    # dequantize) once, at the price of longer gaps for the decodes running
    # meanwhile. 0: off. The KV sizing measures the larger step's activations.
    backlog_prefill_tokens: int = 0
    backlog_max_num_batched_tokens: int = 0
    # /v1/chat/completions prompts. "legacy": "role: content" lines;
    # "auto": the tokenizer's chat template (legacy when it has none), with
    # chat_enable_thinking passed to it as enable_thinking (Qwen).
    chat_template: str = "legacy"
    chat_enable_thinking: bool = False
    enable_prefix_cache: bool = True
    # "python": block_manager.BlockManager; "cpp": the same radix tree and
    # allocator in C++ (csrc/radix_tree.cpp, built with nanobind on first use).
    prefix_cache_backend: str = "python"
    # Hybrid models (qwen35.py) with the prefix cache on keep checkpoints of
    # their recurrent states to start a sequence from (state_pool.py).
    # num_state_checkpoints: how many; None sizes them with the KV cache
    # (state_checkpoint_fraction of the memory left for both; max_num_seqs
    # when num_kvcache_blocks is given), 0 leaves such a model without a
    # prefix cache. state_checkpoint_interval: tokens between the checkpoints
    # taken inside a long prompt (0: only near its end).
    # state_checkpoint_eviction: which checkpoint gives its slot to a new one:
    # "reuse" (state_pool.py: those sequences start from stay longer) or
    # "lru" (one queue by last use).
    # state_checkpoint_memory: where checkpoints live. "slots": state slots of
    # their own, a fixed share of the memory (the above). "kv": KV blocks,
    # given up for KV before a sequence is preempted (state_pool.py; the
    # Python block manager only); num_state_checkpoints is then the most at
    # a time (None: as many as the blocks hold) and
    # state_checkpoint_staging the state slots a copy partway through a
    # step stops in. None: the model's own (Qwen3.5 "kv" since Q7e, with the
    # Python block manager).
    num_state_checkpoints: Optional[int] = None
    state_checkpoint_fraction: float = 0.5
    state_checkpoint_interval: int = 1024
    state_checkpoint_eviction: str = "reuse"
    state_checkpoint_memory: Optional[str] = None
    state_checkpoint_staging: int = 16
    # "triton": the paged decode/prefill attention and fused RoPE + KV write
    # kernels (benchmarks/phase1); off CUDA they fall back to the PyTorch
    # references, so it is a safe default.
    attention_backend: str = "triton"
    # "triton" / "cuda": a GEMV kernel for linear layers when a batch has at
    # most 16 / 2 rows; "cuda" builds kernels/csrc/gemv_bf16.cu on first use.
    linear_backend: str = "triton"
    # "awq": the model path is an AWQ checkpoint (AutoAWQ GEMM format, 4-bit,
    # groups of 128, zero points), as vLLM serves with awq_marlin; such a
    # checkpoint loads as "awq" under "none" too. "w4a16": quantize a
    # full-precision checkpoint's decoder-layer projections to 4 bits at load
    # (RTN, symmetric, groups of 128). Both run the Marlin-style kernel of
    # kernels/w4a16.py.
    weight_quant: str = "none"
    # "int8": lm_head as int8 with a scale per vocab row (kernels/w8a16.py),
    # half the bytes of the largest bf16 read left under 4-bit weights;
    # "auto": model.AUTO_LM_HEAD_QUANT by weight_quant (Llama), "two_stage"
    # where it can run (Qwen3.5, qwen35.resolve_lm_head_quant). "two_stage"
    # (Qwen3.5 only): the bf16 head's greedy tokens from an int8 pass that
    # picks the candidates and the bf16 head on them (kernels/two_stage_head.py).
    lm_head_quant: str = "auto"
    # "fp8": the paged KV cache holds e4m3 codes plus an fp32 scale per
    # (token, kv head), about half the bytes of bf16 (kernels/fp8.py;
    # Qwen3.5's in code pairs, kernels/kv_pairs.py, int8 codes unless
    # NANO_KV_CODEC=fp8); "auto": the model dtype.
    kv_cache_dtype: str = "auto"
    use_triton: bool = True
    # Decode steps replay CUDA graphs (one per batch size up to
    # cuda_graph_max_bs) unless enforce_eager; CPU always runs eagerly.
    enforce_eager: bool = False
    cuda_graph_max_bs: int = 64
    # Other steps of up to this many tokens (prefill and mixed steps, decode
    # batches past cuda_graph_max_bs) replay piecewise graphs: everything but
    # the attention, which runs eagerly in between. 0 turns them off.
    cuda_graph_max_tokens: int = 512
    # Launch step N+1 before collecting step N, so scheduling and input
    # preparation overlap the GPU; finish checks then lag one step.
    async_scheduling: bool = True
    # Seeds the sampler's random draws (each comes from this seed, the
    # sequence id and the token's position), like vLLM's --seed.
    seed: int = 0
    # Speculative decoding (spec.py): the path of a drafter checkpoint; None
    # is off. The output is the target's own, whatever the drafter proposes.
    speculative_model: Optional[str] = None
    # "dflash": a DFlash block-diffusion drafter (dflash.py).
    speculative_method: str = "dflash"
    # Drafts per cycle; 0: the drafter's block size - 1.
    num_speculative_tokens: int = 0
    # "w4a16": quantize the drafter's projections to 4 bits at load.
    speculative_weight_quant: str = "none"
    # Above 0: the drafter keeps its dense projections next to the 4-bit
    # ones and reads the 4-bit copy only in calls of at most this many rows
    # (dflash.SizedWeight); also the most rows the quantized draft head
    # serves. 0: every call quantized, as before.
    speculative_quant_max_rows: int = 0
    # "w8a16" / "w4a16": draft with a quantized copy of the target's lm_head
    # in small steps (the target's own lm_head past them).
    speculative_head_quant: str = "none"
    # The drafter's layers attend as its checkpoint was trained: causal and
    # within the sliding window where its config says so (dflash.py,
    # DFlashDrafter's layer_attention); off, every layer sees the whole
    # context and block. The output is the same; only the drafts change.
    # None: the model's own (its speculative_layer_attention attribute: on for
    # Qwen3.5; off without one, and the Llama drafter has no causal or sliding
    # layers, so it is the same either way).
    speculative_layer_attention: Optional[bool] = None
    # A sampled request's drafts are drawn like the target's tokens, with the
    # noise of the position each one proposes (seed, sequence id, position),
    # at this fraction of the request's temperature. 1: the request's own
    # temperature (coupled sampling: a draft matches whenever the two models'
    # logits agree closely enough); 0: the drafter's argmax, whatever the
    # request samples with; in between, the noise decides only where the
    # drafter's leading tokens are close. The output is the same for any value.
    # Measured with the public Llama 3.1 8B DFlash drafter at temperature 0.7
    # (benchmarks/phase3, M5): 1 loses 2-7% of the tokens per cycle to the
    # argmax, 0.25 and 0.5 are level with it (-0.3% to +1.0%).
    speculative_draft_temperature: float = 0.25
    # "adaptive": every step picks the verify length Q (a decode row's anchor
    # and Q - 1 drafts) from speculative_verify_lens that yields the most
    # tokens per millisecond, from each CUDA graph's step time measured at
    # startup and the drafts' acceptance rates so far (spec.SpecPolicy);
    # "fixed": every cycle runs the whole block. The output is the same.
    speculative_policy: str = "adaptive"
    # The verify lengths "adaptive" chooses from; the whole block
    # (num_speculative_tokens + 1) always is one, longer ones are dropped.
    # 1 is a plain decode step: with many sequences a pass over the weights
    # is no longer shared by enough rows for drafts to pay.
    speculative_verify_lens: tuple[int, ...] = (1, 2, 3, 4, 6, 10)
    # In a step with prompt rows the adaptive policy charges the step's time
    # to its decode rows and to every waiting prompt counted as this many
    # decode rows (spec.SpecPolicy): a waiting prompt's first token comes no
    # sooner than the step ends, so a higher weight makes such steps shorter
    # (plain steps or short cycles) while prompts wait. 0: decode throughput
    # alone. None: the model's own (its speculative_prompt_weight; 4 for
    # Qwen3.5, 0 for the rest).
    speculative_prompt_weight: Optional[float] = None
    # The adaptive policy times each verify length's steps apart
    # (spec.SpecPolicy's cost_per_length). With many sequences and long
    # contexts a step's time over its graph's startup time grows with the
    # verify length; one time for all lengths makes long cycles look cheaper
    # than they are (Qwen3.5's long reasoning at c16). The output is the same.
    # None: the model's own (its speculative_cost_per_length attribute; no
    # model sets one yet, so off).
    speculative_cost_per_length: Optional[bool] = None
    # The model's own launch settings for a speculative step's block attention
    # (Qwen3.5): the target's verify rows with the row tiles first in the grid
    # and up to twice the splits, the DFlash drafter's block of rows in one
    # program. Only rounding can change (more splits regroup the softmax's
    # sums). None: the model's own (its speculative_block_launch attribute: on
    # for Qwen3.5 since Q7h; a model without one has none, Llama among them).
    speculative_block_launch: Optional[bool] = None
    # With async_scheduling: launch a cycle behind the one still running, so
    # the host's work between two cycles overlaps the GPU's (more tokens per
    # second; a new request waits for both cycles, so its first token comes
    # up to a cycle later). False: each cycle is collected before the next.
    speculative_chain: bool = True
    # List the sequences' first tokens first in a step's outputs. A step's
    # rows are its decode rows, then its prompt rows, and the frontend wakes
    # the requests in that order and streams a chunk per token: a prompt's
    # first token otherwise waits for every decode row's tokens (up to a
    # cycle's block each) to stream. The tokens are the same.
    # This and the next two: None is the model's own (on for Qwen3.5 since
    # Q4n; off for the rest).
    first_tokens_first: Optional[bool] = None
    # With multiprocess: when a speculative step first collects the step in
    # flight (it cannot follow it on the device), send those tokens to the
    # frontend at once, not when the step ends, after its launch and, for a
    # step with prompt rows, after it ran.
    send_collected_early: Optional[bool] = None
    # When a speculative step first collects the step in flight, take the
    # requests that came while it waited for that step, so they can join the
    # step it launches rather than the next one.
    drain_after_collect: Optional[bool] = None
    # Run the engine core (scheduler + model) in its own process; the server
    # process keeps tokenization, detokenization, stop strings and HTTP.
    multiprocess: bool = False
    # With multiprocess: a thread in the core process reads the pipe and
    # queues requests while a step runs. Otherwise the core reads it only
    # between steps, and once the OS pipe (64 KB on Linux, three 4k-token
    # prompts) is full the frontend's send waits on its event loop, which
    # then streams no token either.
    core_reader_thread: bool = False
    # Tokenize prompts on a thread of their own, one after another, instead
    # of on the server's event loop (a fast tokenizer's Rust encode lets go of
    # the GIL): a 4k-token prompt takes tens of milliseconds, during which no
    # other request moves.
    tokenize_in_thread: bool = False
    # With tokenize_in_thread: the tokenizer thread takes every prompt waiting
    # for it and encodes them in one call (a fast tokenizer spreads a batch
    # over its threads, RAYON_NUM_THREADS at most, unless the environment has
    # TOKENIZERS_PARALLELISM=false). The token ids are the same. Measured in
    # Q4o with TOKENIZERS_PARALLELISM=false: no faster, and the first prompts
    # wait for the whole batch, so off.
    tokenize_batch: bool = False
    # Stream tokens with less work a token on the server's event loop, where
    # a step's tokens are streamed one request after another: detokenize
    # through the tokenizers backend (when it decodes as the tokenizer does),
    # keep no text already sent, and build each SSE chunk from a template.
    # The streamed bytes are the same. None is the model's own: off for every
    # model (on for Qwen3.5 it cut the frontend's work but not TTFT).
    fast_stream_output: Optional[bool] = None
    eager_load: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    max_concurrent_requests: int = 16
    enable_metrics: bool = True

    @property
    def max_step_tokens(self) -> int:
        """The most tokens a step can have: max_num_batched_tokens, or the
        backlog budget when that is on and larger."""
        if self.backlog_prefill_tokens > 0:
            return max(self.max_num_batched_tokens, self.backlog_max_num_batched_tokens)
        return self.max_num_batched_tokens

    def __post_init__(self) -> None:
        if self.kvcache_block_size <= 0:
            raise ValueError("kvcache_block_size must be positive")
        if self.num_kvcache_blocks < 0:
            raise ValueError("num_kvcache_blocks must be positive, or 0 to size it from memory")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if self.chat_template not in {"legacy", "auto"}:
            raise ValueError("chat_template must be one of: legacy, auto")
        if self.prefix_cache_backend not in {"python", "cpp"}:
            raise ValueError("prefix_cache_backend must be one of: python, cpp")
        if self.num_state_checkpoints is not None and self.num_state_checkpoints < 0:
            raise ValueError("num_state_checkpoints must be 0 or more, or None to size it from memory")
        if not 0.0 <= self.state_checkpoint_fraction < 1.0:
            raise ValueError("state_checkpoint_fraction must be in [0, 1)")
        if self.state_checkpoint_interval < 0:
            raise ValueError("state_checkpoint_interval must be 0 (off) or positive")
        if self.state_checkpoint_eviction not in ("reuse", "lru"):
            raise ValueError("state_checkpoint_eviction must be 'reuse' or 'lru'")
        if self.state_checkpoint_memory not in (None, "slots", "kv"):
            raise ValueError("state_checkpoint_memory must be 'slots', 'kv' or None (the model's own)")
        if self.state_checkpoint_memory == "kv" and self.prefix_cache_backend != "python":
            raise ValueError("state_checkpoint_memory 'kv' needs prefix_cache_backend 'python'")
        if self.state_checkpoint_staging < 0:
            raise ValueError("state_checkpoint_staging must be 0 or more")
        if self.scheduling not in {"mixed", "prefill_first"}:
            raise ValueError("scheduling must be one of: mixed, prefill_first")
        if self.cuda_graph_max_bs <= 0:
            raise ValueError("cuda_graph_max_bs must be positive")
        if self.cuda_graph_max_tokens < 0:
            raise ValueError("cuda_graph_max_tokens must be 0 (off) or positive")
        if self.attention_backend not in {"torch", "triton", "flash_attn"}:
            raise ValueError("attention_backend must be one of: torch, triton, flash_attn")
        if self.linear_backend not in {"torch", "triton", "cuda"}:
            raise ValueError("linear_backend must be one of: torch, triton, cuda")
        if self.weight_quant not in {"none", "w4a16", "awq"}:
            raise ValueError("weight_quant must be one of: none, w4a16, awq")
        if self.lm_head_quant not in {"auto", "none", "int8", "int8_dense", "two_stage"}:
            raise ValueError("lm_head_quant must be one of: auto, none, int8, int8_dense, two_stage")
        if self.kv_cache_dtype not in {"auto", "fp8"}:
            raise ValueError("kv_cache_dtype must be one of: auto, fp8")
        if self.kv_cache_dtype == "fp8" and self.attention_backend == "flash_attn":
            raise ValueError("kv_cache_dtype fp8 needs the triton or torch attention backend")
        if self.speculative_method not in {"dflash"}:
            raise ValueError("speculative_method must be: dflash")
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens must be 0 (the drafter's block) or positive")
        if self.speculative_weight_quant not in {"none", "w4a16"}:
            raise ValueError("speculative_weight_quant must be one of: none, w4a16")
        if self.speculative_quant_max_rows < 0:
            raise ValueError("speculative_quant_max_rows must be 0 or positive")
        if self.speculative_head_quant not in {"none", "w8a16", "w4a16"}:
            raise ValueError("speculative_head_quant must be one of: none, w8a16, w4a16")
        if not 0.0 <= self.speculative_draft_temperature <= 1.0:
            raise ValueError("speculative_draft_temperature must be between 0 (argmax drafts) and 1")
        if self.speculative_policy not in {"adaptive", "fixed"}:
            raise ValueError("speculative_policy must be one of: adaptive, fixed")
        if self.speculative_prompt_weight is not None and self.speculative_prompt_weight < 0:
            raise ValueError("speculative_prompt_weight must be 0 or positive")
        self.speculative_verify_lens = tuple(int(length) for length in self.speculative_verify_lens)
        if any(length < 1 for length in self.speculative_verify_lens):
            raise ValueError("speculative_verify_lens must be positive")

    @classmethod
    def from_yaml(cls, config_path: str | None) -> "NanoVLLMConfig":
        data: dict[str, Any] = {}
        if config_path:
            path = Path(config_path)
            if path.is_file():
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        model = data.get("model", {})
        server = data.get("server", {})
        engine = data.get("engine", {})
        monitoring = data.get("monitoring", {})

        return cls(
            model_name=str(_env("MODEL_NAME", model.get("name", cls.model_name))),
            served_model_name=str(
                _env(
                    "SERVED_MODEL_NAME",
                    model.get("served_model_name", cls.served_model_name),
                )
            ),
            tokenizer=_optional_str(_env("TOKENIZER", model.get("tokenizer"))),
            trust_remote_code=_bool_value(
                _env("TRUST_REMOTE_CODE", model.get("trust_remote_code")),
                default=False,
            ),
            dtype=str(_env("DTYPE", model.get("dtype", cls.dtype))),
            device=str(_env("DEVICE", engine.get("device", cls.device))),
            max_model_len=int(
                _env("MAX_MODEL_LEN", model.get("max_model_len", cls.max_model_len))
            ),
            max_new_tokens=int(
                _env("MAX_NEW_TOKENS", engine.get("max_new_tokens", cls.max_new_tokens))
            ),
            kvcache_block_size=int(
                _env(
                    "KVCACHE_BLOCK_SIZE",
                    engine.get("kvcache_block_size", cls.kvcache_block_size),
                )
            ),
            num_kvcache_blocks=int(
                _env(
                    "NUM_KVCACHE_BLOCKS",
                    engine.get("num_kvcache_blocks", cls.num_kvcache_blocks),
                )
            ),
            gpu_memory_utilization=float(
                _env(
                    "GPU_MEMORY_UTILIZATION",
                    engine.get("gpu_memory_utilization", cls.gpu_memory_utilization),
                )
            ),
            max_num_seqs=int(
                _env("MAX_NUM_SEQS", engine.get("max_num_seqs", cls.max_num_seqs))
            ),
            max_num_batched_tokens=int(
                _env(
                    "MAX_NUM_BATCHED_TOKENS",
                    engine.get(
                        "max_num_batched_tokens",
                        cls.max_num_batched_tokens,
                    ),
                )
            ),
            scheduling=str(_env("SCHEDULING", engine.get("scheduling", cls.scheduling))),
            fill_prefill_budget=_bool_value(
                _env("FILL_PREFILL_BUDGET", engine.get("fill_prefill_budget")),
                default=cls.fill_prefill_budget,
            ),
            share_prefill_budget=_bool_value(
                _env("SHARE_PREFILL_BUDGET", engine.get("share_prefill_budget")),
                default=cls.share_prefill_budget,
            ),
            backlog_prefill_tokens=int(
                _env("BACKLOG_PREFILL_TOKENS", engine.get("backlog_prefill_tokens", cls.backlog_prefill_tokens))
            ),
            backlog_max_num_batched_tokens=int(
                _env(
                    "BACKLOG_MAX_NUM_BATCHED_TOKENS",
                    engine.get("backlog_max_num_batched_tokens", cls.backlog_max_num_batched_tokens),
                )
            ),
            chat_template=str(_env("CHAT_TEMPLATE", engine.get("chat_template", cls.chat_template))),
            chat_enable_thinking=_bool_value(
                _env("CHAT_ENABLE_THINKING", engine.get("chat_enable_thinking")),
                default=cls.chat_enable_thinking,
            ),
            enable_prefix_cache=_bool_value(
                _env("ENABLE_PREFIX_CACHE", engine.get("enable_prefix_cache")),
                default=cls.enable_prefix_cache,
            ),
            prefix_cache_backend=str(
                _env(
                    "PREFIX_CACHE_BACKEND",
                    engine.get("prefix_cache_backend", cls.prefix_cache_backend),
                )
            ),
            num_state_checkpoints=_optional_int(
                _env("NUM_STATE_CHECKPOINTS", engine.get("num_state_checkpoints"))
            ),
            state_checkpoint_fraction=float(
                _env(
                    "STATE_CHECKPOINT_FRACTION",
                    engine.get("state_checkpoint_fraction", cls.state_checkpoint_fraction),
                )
            ),
            state_checkpoint_interval=int(
                _env(
                    "STATE_CHECKPOINT_INTERVAL",
                    engine.get("state_checkpoint_interval", cls.state_checkpoint_interval),
                )
            ),
            state_checkpoint_eviction=str(
                _env(
                    "STATE_CHECKPOINT_EVICTION",
                    engine.get("state_checkpoint_eviction", cls.state_checkpoint_eviction),
                )
            ),
            state_checkpoint_memory=_optional_str(
                _env("STATE_CHECKPOINT_MEMORY", engine.get("state_checkpoint_memory"))
            ),
            state_checkpoint_staging=int(
                _env(
                    "STATE_CHECKPOINT_STAGING",
                    engine.get("state_checkpoint_staging", cls.state_checkpoint_staging),
                )
            ),
            attention_backend=str(
                _env(
                    "ATTENTION_BACKEND",
                    engine.get("attention_backend", cls.attention_backend),
                )
            ),
            linear_backend=str(
                _env("LINEAR_BACKEND", engine.get("linear_backend", cls.linear_backend))
            ),
            weight_quant=str(
                _env("WEIGHT_QUANT", engine.get("weight_quant", cls.weight_quant))
            ),
            lm_head_quant=str(
                _env("LM_HEAD_QUANT", engine.get("lm_head_quant", cls.lm_head_quant))
            ),
            kv_cache_dtype=str(
                _env("KV_CACHE_DTYPE", engine.get("kv_cache_dtype", cls.kv_cache_dtype))
            ),
            use_triton=_bool_value(
                _env("USE_TRITON", engine.get("use_triton")),
                default=cls.use_triton,
            ),
            enforce_eager=_bool_value(
                _env("ENFORCE_EAGER", engine.get("enforce_eager")),
                default=cls.enforce_eager,
            ),
            cuda_graph_max_bs=int(
                _env(
                    "CUDA_GRAPH_MAX_BS",
                    engine.get("cuda_graph_max_bs", cls.cuda_graph_max_bs),
                )
            ),
            cuda_graph_max_tokens=int(
                _env(
                    "CUDA_GRAPH_MAX_TOKENS",
                    engine.get("cuda_graph_max_tokens", cls.cuda_graph_max_tokens),
                )
            ),
            async_scheduling=_bool_value(
                _env("ASYNC_SCHEDULING", engine.get("async_scheduling")),
                default=cls.async_scheduling,
            ),
            seed=int(_env("SEED", engine.get("seed", cls.seed))),
            speculative_model=_optional_str(
                _env("SPECULATIVE_MODEL", engine.get("speculative_model"))
            ),
            speculative_method=str(
                _env(
                    "SPECULATIVE_METHOD",
                    engine.get("speculative_method", cls.speculative_method),
                )
            ),
            num_speculative_tokens=int(
                _env(
                    "NUM_SPECULATIVE_TOKENS",
                    engine.get("num_speculative_tokens", cls.num_speculative_tokens),
                )
            ),
            speculative_weight_quant=str(
                _env(
                    "SPECULATIVE_WEIGHT_QUANT",
                    engine.get("speculative_weight_quant", cls.speculative_weight_quant),
                )
            ),
            speculative_quant_max_rows=int(
                _env(
                    "SPECULATIVE_QUANT_MAX_ROWS",
                    engine.get("speculative_quant_max_rows", cls.speculative_quant_max_rows),
                )
            ),
            speculative_head_quant=str(
                _env(
                    "SPECULATIVE_HEAD_QUANT",
                    engine.get("speculative_head_quant", cls.speculative_head_quant),
                )
            ),
            speculative_layer_attention=_optional_bool(
                _env("SPECULATIVE_LAYER_ATTENTION", engine.get("speculative_layer_attention"))
            ),
            speculative_draft_temperature=float(
                _env(
                    "SPECULATIVE_DRAFT_TEMPERATURE",
                    engine.get("speculative_draft_temperature", cls.speculative_draft_temperature),
                )
            ),
            speculative_policy=str(
                _env(
                    "SPECULATIVE_POLICY",
                    engine.get("speculative_policy", cls.speculative_policy),
                )
            ),
            speculative_verify_lens=_int_tuple(
                _env(
                    "SPECULATIVE_VERIFY_LENS",
                    engine.get("speculative_verify_lens", cls.speculative_verify_lens),
                )
            ),
            speculative_prompt_weight=_optional_float(
                _env("SPECULATIVE_PROMPT_WEIGHT", engine.get("speculative_prompt_weight"))
            ),
            speculative_cost_per_length=_optional_bool(
                _env("SPECULATIVE_COST_PER_LENGTH", engine.get("speculative_cost_per_length"))
            ),
            speculative_block_launch=_optional_bool(
                _env("SPECULATIVE_BLOCK_LAUNCH", engine.get("speculative_block_launch"))
            ),
            speculative_chain=_bool_value(
                _env("SPECULATIVE_CHAIN", engine.get("speculative_chain")),
                default=cls.speculative_chain,
            ),
            first_tokens_first=_optional_bool(
                _env("FIRST_TOKENS_FIRST", engine.get("first_tokens_first"))
            ),
            send_collected_early=_optional_bool(
                _env("SEND_COLLECTED_EARLY", engine.get("send_collected_early"))
            ),
            drain_after_collect=_optional_bool(
                _env("DRAIN_AFTER_COLLECT", engine.get("drain_after_collect"))
            ),
            multiprocess=_bool_value(
                _env("ENGINE_MULTIPROCESS", engine.get("multiprocess")),
                default=cls.multiprocess,
            ),
            core_reader_thread=_bool_value(
                _env("ENGINE_CORE_READER_THREAD", engine.get("core_reader_thread")),
                default=cls.core_reader_thread,
            ),
            tokenize_in_thread=_bool_value(
                _env("TOKENIZE_IN_THREAD", engine.get("tokenize_in_thread")),
                default=cls.tokenize_in_thread,
            ),
            tokenize_batch=_bool_value(
                _env("TOKENIZE_BATCH", engine.get("tokenize_batch")),
                default=cls.tokenize_batch,
            ),
            fast_stream_output=_optional_bool(
                _env("FAST_STREAM_OUTPUT", engine.get("fast_stream_output"))
            ),
            eager_load=_bool_value(
                _env("EAGER_LOAD", engine.get("eager_load")),
                default=cls.eager_load,
            ),
            host=str(_env("HOST", server.get("host", cls.host))),
            port=int(_env("PORT", server.get("port", cls.port))),
            max_concurrent_requests=int(
                _env(
                    "MAX_CONCURRENT_REQUESTS",
                    server.get("max_concurrent_requests", cls.max_concurrent_requests),
                )
            ),
            enable_metrics=_bool_value(
                _env("ENABLE_METRICS", monitoring.get("enable_metrics")),
                default=cls.enable_metrics,
            ),
        )

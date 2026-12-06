"""Tiny Qwen3.5 checkpoints for tests.

Two sources: :func:`write_toy_checkpoint` needs only torch and safetensors
(random weights under the multimodal checkpoint's names, with a few vision and
MTP tensors the loader has to skip; ``packed`` stores the linears a W4A16
checkpoint quantizes the way compressed-tensors does); :func:`build_tiny_qwen35`
builds the transformers model, for the parity tests, and needs a transformers
that ships Qwen3.5 (5.x).
"""

import importlib.util
import json
import sys

TINY = dict(
    vocab_size=40,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_conv_kernel_dim=4,
    max_position_embeddings=512,
)


# The smallest sizes whose quantized projections fit kernels/w4a16_g32.py's
# layout (rows and inputs in multiples of 128, in_proj_b and in_proj_a 8 rows).
PACKED_SIZES = dict(
    hidden_size=128,
    intermediate_size=256,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
)
# The linears cyankiwi/Qwen3.5-9B-AWQ-4bit quantizes, and its quantization_config without the ignore list.
PACKED_LINEARS = (
    "in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
PACKED_CONFIG = {
    "config_groups": {
        "group_0": {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None, "block_structure": None, "dynamic": False, "group_size": 32, "num_bits": 4,
                "observer": "mse", "observer_kwargs": {}, "scale_dtype": None, "strategy": "group",
                "symmetric": True, "type": "int", "zp_dtype": None,
            },
        }
    },
    "format": "pack-quantized",
    "global_compression_ratio": None,
    "ignore": ["lm_head"],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
    "sparsity_config": {},
    "transform_config": {},
    "version": "0.14.1",
}


def qwen35_transformers_available() -> bool:
    """True when the real transformers has the Qwen3.5 text model."""
    module = sys.modules.get("transformers")
    if module is not None and getattr(module, "__spec__", None) is None:
        return False
    if module is None and importlib.util.find_spec("transformers") is None:
        return False
    try:
        import transformers

        return hasattr(transformers, "Qwen3_5ForCausalLM")
    except Exception:
        return False


def layer_types(num_layers, interval=4):
    return ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers)]


def toy_weights(seed=0, **overrides):
    """(text config dict, weights by text-model name) with random values in
    every tensor, the norms' included."""
    import torch

    cfg = {**TINY, **overrides}
    cfg.setdefault("layer_types", layer_types(cfg["num_hidden_layers"]))
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.2):
        return torch.randn(*shape, generator=generator) * scale

    hidden, inter = cfg["hidden_size"], cfg["intermediate_size"]
    key_dim = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    value_dim = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    conv_dim = 2 * key_dim + value_dim
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
    weights = {
        "model.embed_tokens.weight": rand(cfg["vocab_size"], hidden, scale=1.0),
        "model.norm.weight": rand(hidden),
        "lm_head.weight": rand(cfg["vocab_size"], hidden),
    }
    for index, kind in enumerate(cfg["layer_types"]):
        prefix = f"model.layers.{index}."
        weights.update({
            prefix + "input_layernorm.weight": rand(hidden),
            prefix + "post_attention_layernorm.weight": rand(hidden),
            prefix + "mlp.gate_proj.weight": rand(inter, hidden),
            prefix + "mlp.up_proj.weight": rand(inter, hidden),
            prefix + "mlp.down_proj.weight": rand(hidden, inter),
        })
        if kind == "linear_attention":
            attn = prefix + "linear_attn."
            weights.update({
                attn + "in_proj_qkv.weight": rand(conv_dim, hidden),
                attn + "in_proj_z.weight": rand(value_dim, hidden),
                attn + "in_proj_b.weight": rand(cfg["linear_num_value_heads"], hidden),
                attn + "in_proj_a.weight": rand(cfg["linear_num_value_heads"], hidden),
                attn + "out_proj.weight": rand(hidden, value_dim),
                attn + "conv1d.weight": rand(conv_dim, 1, cfg["linear_conv_kernel_dim"], scale=0.5),
                attn + "norm.weight": 1.0 + rand(cfg["linear_value_head_dim"]),
                attn + "A_log": rand(cfg["linear_num_value_heads"], scale=1.0),
                attn + "dt_bias": rand(cfg["linear_num_value_heads"], scale=1.0),
            })
        else:
            attn = prefix + "self_attn."
            weights.update({
                attn + "q_proj.weight": rand(2 * q_dim, hidden),
                attn + "k_proj.weight": rand(kv_dim, hidden),
                attn + "v_proj.weight": rand(kv_dim, hidden),
                attn + "o_proj.weight": rand(hidden, q_dim),
                attn + "q_norm.weight": rand(cfg["head_dim"]),
                attn + "k_norm.weight": rand(cfg["head_dim"]),
            })
    return cfg, weights


def pack_quantized(weights):
    """toy_weights' tensors as a pack-quantized checkpoint stores them (4 bits,
    symmetric, a scale per 32 inputs, round to nearest), and the weights those
    stand for: (stored tensors, weights). A linear becomes weight_packed
    (int32 [N, K / 8], nibble p of word j holding input 8j + p as q + 8),
    weight_scale [N, K / 32] and weight_shape; w = q * scale."""
    import torch

    stored, dense = {}, {}
    for name, tensor in weights.items():
        base = name[: -len(".weight")]
        if not name.endswith(".weight") or base.rsplit(".", 1)[-1] not in PACKED_LINEARS:
            stored[name] = dense[name] = tensor
            continue
        n, k = tensor.shape
        groups = tensor.reshape(n, k // 32, 32)
        scale = (groups.abs().amax(dim=-1) / 8).to(torch.bfloat16).float()  # stored in bf16, as released
        q = torch.round(groups / scale.unsqueeze(-1)).clamp_(-8, 7)
        dense[name] = (q * scale.unsqueeze(-1)).reshape(n, k)
        codes = (q + 8).to(torch.int64).reshape(n, k // 8, 8)
        words = (codes << (4 * torch.arange(8))).sum(dim=-1)
        stored[base + ".weight_packed"] = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
        stored[base + ".weight_scale"] = scale
        stored[base + ".weight_shape"] = torch.tensor([n, k])
    return stored, dense


def write_toy_checkpoint(path, seed=0, multimodal=True, packed=False, **overrides):
    """A checkpoint directory from :func:`toy_weights`; returns (text config,
    weights). ``multimodal`` uses the released checkpoint's layout: the decoder
    under model.language_model., text_config nested, vision and MTP tensors
    alongside. ``packed``: at PACKED_SIZES, the linears stored as
    :func:`pack_quantized` does; the weights returned are the ones the stored
    tensors stand for."""
    import torch
    from safetensors.torch import save_file

    cfg, weights = toy_weights(seed, **({**PACKED_SIZES, **overrides} if packed else overrides))
    stored = weights
    if packed:
        stored, weights = pack_quantized(weights)
    text_config = {
        **cfg,
        "model_type": "qwen3_5_text",
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "dtype": "float32",
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
        },
    }
    if multimodal:
        config = {"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": text_config,
                  "vision_config": {"model_type": "qwen3_5_vision"}}
        tensors = {
            (name if name == "lm_head.weight" else "model.language_model." + name[len("model."):]): tensor
            for name, tensor in stored.items()
        }
        tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4)
        tensors["mtp.fc.weight"] = torch.zeros(4, 8)
        tensors["mtp.layers.0.self_attn.q_proj.weight"] = torch.zeros(4, 4)
    else:
        config = {**text_config, "tie_word_embeddings": False}
        tensors = dict(stored)
    if packed:
        config["quantization_config"] = PACKED_CONFIG
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(path / "model.safetensors"))
    return cfg, weights


def build_tiny_qwen35(seed=0, **overrides):
    """transformers' Qwen3_5ForCausalLM at the tiny size, fp32, eval mode, with
    every one-dimensional parameter (norm weights, A_log, dt_bias) moved off
    its initial value so a wrong norm or gate formula shows."""
    import torch
    import transformers

    torch.manual_seed(seed)
    cfg = {**TINY, **overrides}
    config = transformers.Qwen3_5TextConfig(
        **cfg,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [1, 1, 0]},
    )
    model = transformers.Qwen3_5ForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim == 1:
                parameter.add_(torch.randn_like(parameter) * 0.3)
            elif "embed_tokens" in name:
                parameter.normal_(0.0, 1.0)
            else:
                parameter.normal_(0.0, 0.2)
    return model.eval()


class PagedDriver:
    """Sequences on a paged cache, driven the way the engine drives it: each
    call to :meth:`step` is one scheduler batch."""

    def __init__(self, model, num_blocks=128, num_state_slots=4, block_size=4):
        self.model = model
        self.block_size = block_size
        self.cache = model.new_paged_cache(num_blocks, block_size, num_state_slots)
        self.free = list(range(num_blocks))
        self.tables = {}
        self.lengths = {}

    def step(self, rows, all_logits=True, snapshots=None):
        """``rows``: (state slot, new tokens) per sequence; decode rows first.
        ``snapshots``: (row, its tokens before the copy, slot the states go to)."""
        input_ids, positions, slots, tables, contexts, queries = [], [], [], [], [], []
        for slot, tokens in rows:
            table = self.tables.setdefault(slot, [])
            start = self.lengths.get(slot, 0)
            end = start + len(tokens)
            while len(table) * self.block_size < end:
                table.append(self.free.pop())
            input_ids += tokens
            positions += range(start, end)
            slots += [table[p // self.block_size] * self.block_size + p % self.block_size for p in range(start, end)]
            tables.append(list(table))
            contexts.append(end)
            queries.append(len(tokens))
            self.lengths[slot] = end
        from serving.nano_vllm.metadata import build_batch

        ids_t, positions_t, metadata = build_batch(
            input_ids=input_ids, positions=positions, slots=slots, block_tables=tables,
            context_lens=contexts, query_lens=queries, is_prefill=any(q > 1 for q in queries),
            null_block=self.cache.null_block, num_slots=self.cache.total_slots,
            device=self.model.device, all_logits=all_logits, state_slots=[slot for slot, _ in rows],
        )
        metadata.state_snapshots = snapshots
        return self.model.forward_batch(ids_t, positions_t, self.cache, metadata)

    def release(self, slot):
        self.free += self.tables.pop(slot)
        del self.lengths[slot]


# Two scheduler batches whose prefill sequences differ in length, as
# (state slot, tokens taken) per row. The second starts with a decode row and
# has sequences that continue the first's (their states are read) beside new
# ones; by qwen35.prefill_groups it holds a padded group of sequences that are
# not adjacent (60, 66 and 64 tokens), a padded group shorter than the
# convolution's state (3, 3 and 2), and two sequences alone (5 and 1).
GROUPED_PREFILL = (
    ((0, 30), (1, 20), (5, 10), (6, 10), (7, 10)),
    ((1, 1), (0, 60), (2, 66), (3, 5), (4, 64), (5, 3), (6, 3), (7, 2), (8, 1)),
)
# Sequences that go through the chunked rule together, per group and batch.
GROUPED_PREFILL_SIZES = ([1, 1, 3], [3, 1, 3, 1])


def grouped_prefill(model, vocab, block_size=4):
    """GROUPED_PREFILL through ``model``'s paged path: the cache, every
    sequence's tokens and the logits of each of them, by state slot."""
    import torch

    totals = {}
    for batch in GROUPED_PREFILL:
        for slot, count in batch:
            totals[slot] = totals.get(slot, 0) + count
    prompts = {
        slot: torch.randint(0, vocab, (count,), generator=torch.Generator().manual_seed(slot + 20)).tolist()
        for slot, count in totals.items()
    }
    paged = PagedDriver(model, num_blocks=128, num_state_slots=len(totals), block_size=block_size)
    done = dict.fromkeys(totals, 0)
    logits = {slot: [] for slot in totals}
    for batch in GROUPED_PREFILL:
        out = paged.step([(slot, prompts[slot][done[slot] : done[slot] + count]) for slot, count in batch])
        offset = 0
        for slot, count in batch:
            logits[slot].append(out[offset : offset + count])
            offset += count
            done[slot] += count
    return paged.cache, prompts, {slot: torch.cat(parts) for slot, parts in logits.items()}


def gdn_decode_reference(config, *args):
    """qwen35.py's reference for kernels/gdn.py's gdn_decode."""
    from serving.nano_vllm.qwen35 import gdn_decode_reference as reference

    return reference(config, *args)


def gdn_config(key_heads, repeat, key_head_dim, value_head_dim, kernel=4):
    """A Qwen35Config with these Gated DeltaNet sizes (the rest is TINY's)."""
    from serving.nano_vllm.qwen35 import Qwen35Config

    return Qwen35Config(**{
        **TINY,
        "layer_types": tuple(layer_types(TINY["num_hidden_layers"])),
        "linear_num_key_heads": key_heads,
        "linear_num_value_heads": key_heads * repeat,
        "linear_key_head_dim": key_head_dim,
        "linear_value_head_dim": value_head_dim,
        "linear_conv_kernel_dim": kernel,
    })


def gdn_decode_inputs(config, num_slots, dtype, device="cpu", seed=0):
    """Random weights and state pools (``num_slots`` and a null slot) for one
    Gated DeltaNet layer of ``config``'s sizes: (conv weight, A_log, dt_bias,
    norm weight, conv states, recurrent states)."""
    import torch

    generator = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator) * scale

    heads, taps = config.linear_num_value_heads, config.linear_conv_kernel_dim
    tensors = (
        rand(config.conv_dim, taps, scale=0.5).to(dtype),
        rand(heads, scale=0.5),
        rand(heads),
        (1 + rand(config.linear_value_head_dim, scale=0.2)).to(dtype),
        rand(num_slots + 1, config.conv_dim, taps - 1, scale=0.5).to(dtype),
        rand(num_slots + 1, heads, config.linear_key_head_dim, config.linear_value_head_dim, scale=0.3),
    )
    return tuple(t.to(device) for t in tensors)


def gdn_decode_proj(config, rows, dtype, device="cpu", seed=0):
    """A random in_proj output for ``rows`` decode rows, with decay logits on
    both sides of the softplus."""
    import torch

    heads = config.linear_num_value_heads
    proj = torch.randn(
        rows, config.conv_dim + config.value_dim + 2 * heads, generator=torch.Generator().manual_seed(seed)
    )
    proj[:, -heads:] *= 3
    return proj.to(dtype).to(device)

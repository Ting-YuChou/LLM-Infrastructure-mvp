"""Device-side description of one scheduler batch for the paged forward pass."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class BatchMetadata:
    """Everything a paged forward pass needs besides input_ids and positions.

    Tokens of all sequences are packed back to back (varlen, no padding). The
    tensors live on the model's device, so kernels read lengths and block ids
    from there instead of from Python scalars; that keeps the decode step free
    of host syncs and capturable in a CUDA graph. The host lists are kept for
    the PyTorch prefill path, which loops over sequences.
    """

    slot_mapping: torch.Tensor  # [num_tokens] int64, physical KV slot per token
    block_tables: torch.Tensor  # [num_seqs, width] int32, padded with the null block
    context_lens: torch.Tensor  # [num_seqs] int32, KV length including this step
    cu_seqlens_q: torch.Tensor  # [num_seqs + 1] int32, query offsets in the batch
    query_lens: list[int]
    context_lens_host: list[int]
    is_prefill: bool
    # Rows that get logits, normally the last token of each sequence. None
    # means every row (the per-position checks against transformers use it).
    logits_indices: Optional[torch.Tensor] = None
    # A mixed batch puts its decode rows (one query token each) first; the
    # prefill rows after them get query offsets of their own, starting at 0,
    # and their own copies of the context lengths and block tables.
    prefill_cu_seqlens_q: Optional[torch.Tensor] = None
    prefill_context_lens: Optional[torch.Tensor] = None
    prefill_block_tables: Optional[torch.Tensor] = None
    # A speculative step puts its verify rows first instead: ``num_block_rows``
    # sequences of ``block_len`` query tokens each, for the block kernel. The
    # prefill rows after them get the same fields of their own.
    num_block_rows: int = 0
    block_len: int = 0
    # Hybrid models only (qwen35.py): [num_seqs] int64, the state slot of each
    # sequence's Gated DeltaNet states. None for attention-only models.
    state_slots: Optional[torch.Tensor] = None
    # Hybrid models only, set by the model runner on a step that takes state
    # checkpoints partway through a prompt (state_pool.py): (sequence of the
    # batch, its tokens in this step before the copy, the state slot its
    # states are copied to).
    state_snapshots: Optional[list[tuple[int, int, int]]] = None
    # Every sequence has exactly one query token, so the batched decode
    # attention applies (also true for a prefill chunk of one token).
    decode_only: bool = field(init=False)
    # Leading rows with one query token: the decode kernel takes them.
    num_decode_rows: int = field(init=False)

    def __post_init__(self) -> None:
        self.decode_only = all(query_len == 1 for query_len in self.query_lens)
        self.num_decode_rows = next(
            (i for i, query_len in enumerate(self.query_lens) if query_len != 1),
            len(self.query_lens),
        )

    @property
    def num_seqs(self) -> int:
        return len(self.query_lens)


def build_batch(
    input_ids: list[int],
    positions: list[int],
    slots: list[int],
    block_tables: list[list[int]],
    context_lens: list[int],
    query_lens: list[int],
    is_prefill: bool,
    null_block: int,
    num_slots: int,
    device: torch.device,
    all_logits: bool = False,
    block_rows: int = 0,
    state_slots: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor, BatchMetadata]:
    """Pack host-side batch lists into device tensors.

    Logits come out for the last token of each sequence, except that the
    first ``block_rows`` sequences (a speculative step's verify rows, all of
    one query length) get them for every token; ``all_logits`` asks for
    every token of every sequence. ``state_slots`` (one per sequence) is
    passed for hybrid models only and travels with the int64 fields.

    All int64 fields go in one buffer and all int32 fields in another, staged
    in pinned memory on CUDA, so a batch costs two asynchronous H2D copies.

    Every field starts on a 16-byte boundary. Triton specializes a kernel on
    whether each pointer argument is 16-byte aligned (and each integer one
    divisible by 16), so a field at an offset that depends on the batch shape
    compiles a new kernel variant (seconds, mid-serving) the first time its
    alignment changes. For the same reason the prefill rows after a mixed
    batch's decode rows (or a speculative step's verify rows) get fields of
    their own instead of slices starting at their first row.
    """
    num_tokens = len(input_ids)
    num_seqs = len(query_lens)
    if not (len(positions) == len(slots) == num_tokens):
        raise ValueError("input_ids, positions and slots must have the same length")
    if not (len(block_tables) == len(context_lens) == num_seqs):
        raise ValueError("block_tables, context_lens and query_lens must match")
    if sum(query_lens) != num_tokens:
        raise ValueError("query_lens must sum to the flat token count")
    if slots and (min(slots) < 0 or max(slots) >= num_slots):
        raise ValueError("slot_mapping references a slot outside the KV cache")
    if block_rows and len(set(query_lens[:block_rows])) != 1:
        raise ValueError("a step's verify rows must come first and have one query length")
    if state_slots is not None and len(state_slots) != num_seqs:
        raise ValueError("state_slots must name one slot per sequence")

    cu_seqlens = [0]
    for query_len in query_lens:
        cu_seqlens.append(cu_seqlens[-1] + query_len)
    logits_indices = [] if all_logits else [
        *range(cu_seqlens[block_rows]),
        *(end - 1 for end in cu_seqlens[block_rows + 1 :]),
    ]
    num_decode_rows = next((i for i, n in enumerate(query_lens) if n != 1), num_seqs)
    # Rounded up to a multiple of 16: the width is the kernels' block-table
    # stride, and Triton specializes integer arguments on divisibility by 16.
    width = -(-max([len(table) for table in block_tables] + [1]) // 16) * 16
    flat_tables: list[int] = []
    for table in block_tables:
        flat_tables.extend(table)
        flat_tables.extend([null_block] * (width - len(table)))
    # The prefill rows' own fields when decode or verify rows come first.
    lead = block_rows or num_decode_rows
    mixed = 0 < lead < num_seqs
    num_prefill_rows = num_seqs - lead if mixed else 0
    prefill_cu = [c - cu_seqlens[lead] for c in cu_seqlens[lead:]] if mixed else []
    prefill_ctx = context_lens[lead:] if mixed else []
    prefill_tables = flat_tables[lead * width :] if mixed else []

    pin = device.type == "cuda"
    long_parts = [input_ids, positions, slots, logits_indices]
    if state_slots is not None:
        long_parts.append(list(state_slots))
    input_ids_t, positions_t, slots_t, logits_t, *state_slots_t = _pack(long_parts, torch.long, pin, device)
    cu_seqlens_t, context_lens_t, tables_t, prefill_cu_t, prefill_ctx_t, prefill_tables_t = _pack(
        [cu_seqlens, context_lens, flat_tables, prefill_cu, prefill_ctx, prefill_tables],
        torch.int32,
        pin,
        device,
    )
    metadata = BatchMetadata(
        slot_mapping=slots_t,
        block_tables=tables_t.view(num_seqs, width),
        context_lens=context_lens_t,
        cu_seqlens_q=cu_seqlens_t,
        query_lens=list(query_lens),
        context_lens_host=list(context_lens),
        is_prefill=is_prefill,
        logits_indices=None if all_logits else logits_t,
        prefill_cu_seqlens_q=prefill_cu_t if mixed else None,
        prefill_context_lens=prefill_ctx_t if mixed else None,
        prefill_block_tables=prefill_tables_t.view(num_prefill_rows, width) if mixed else None,
        num_block_rows=block_rows,
        block_len=query_lens[0] if block_rows else 0,
        state_slots=state_slots_t[0] if state_slots_t else None,
    )
    return input_ids_t, positions_t, metadata


def _pack(parts: list[list[int]], dtype: torch.dtype, pin: bool, device: torch.device) -> list[torch.Tensor]:
    """One H2D copy for all parts; each part starts 16 bytes after the last."""
    per_16_bytes = 16 // torch.empty((), dtype=dtype).element_size()
    flat: list[int] = []
    sizes: list[int] = []
    for part in parts:
        pad = -len(part) % per_16_bytes
        flat.extend(part)
        flat.extend([0] * pad)
        sizes += [len(part), pad]
    buffer = torch.tensor(flat, dtype=dtype, pin_memory=pin).to(device, non_blocking=True)
    return list(buffer.split(sizes)[::2])

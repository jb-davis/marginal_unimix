"""Batched left-padded 3-stream Hugging Face decoding with KV-cache compaction."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from marginal_unmix.config import BISECTION_ITERS, HANDOFF_W, LOG_ODDS_CLAMP
from marginal_unmix.unmix import unmix_sample_step_with_stats


@dataclass
class ThreeStreamResult:
    """Per-trajectory outputs from batched 3-stream guided decoding."""

    guided_token_ids: list[list[int]]
    valid_lens: list[int]
    finished: list[bool]
    handed_off: list[bool]
    handoff_steps: list[int | None]
    initial_w0: list[float]
    final_w: list[float]
    active_steps: list[int] | None = None
    closed_think_in_engine: list[bool] | None = None


def supports_logits_to_keep(model: Any) -> bool:
    """Return True if `model.forward` explicitly accepts `logits_to_keep`."""
    try:
        sig = inspect.signature(model.forward)
        return "logits_to_keep" in sig.parameters
    except (TypeError, ValueError):
        return False


def build_left_padded_inputs(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad token sequences and construct exact `attention_mask` and `position_ids`."""
    batch_size = len(sequences)
    lengths = [len(seq) for seq in sequences]
    max_len = max(lengths)

    input_ids = torch.full(
        (batch_size, max_len),
        fill_value=int(pad_token_id),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (batch_size, max_len),
        dtype=torch.long,
        device=device,
    )

    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len == 0:
            continue
        start = max_len - seq_len
        input_ids[i, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[i, start:] = 1

    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    next_pos = attention_mask.sum(dim=-1, keepdim=True)
    return input_ids, attention_mask, position_ids, next_pos


def extract_last_logits(logits: torch.Tensor) -> torch.Tensor:
    """Extract `[N, V]` last-token logits from `[N, T, V]` or `[N, 1, V]`."""
    if logits.ndim == 3:
        return logits[:, -1, :]
    return logits


def _resolve_eos_ids(eos_token_ids: int | Sequence[int] | None) -> list[int]:
    if eos_token_ids is None:
        return []
    if isinstance(eos_token_ids, int):
        return [int(eos_token_ids)]
    return [int(x) for x in eos_token_ids if x is not None]


def _compact_kv_cache(past_key_values: Any, keep_indices: torch.Tensor) -> Any:
    """Shrink `past_key_values` along batch dim to only surviving active streams."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "batch_select_indices"):
        past_key_values.batch_select_indices(keep_indices)
        return past_key_values
    # Legacy tuple-of-tuples fallback
    if isinstance(past_key_values, (tuple, list)):
        return tuple(
            tuple(t.index_select(0, keep_indices) for t in layer)
            for layer in past_key_values
        )
    return past_key_values


@torch.inference_mode()
def decode_three_stream_batch(
    model: Any,
    blind_prompt_ids: Sequence[Sequence[int]],
    true_prompt_ids: Sequence[Sequence[int]],
    wrong_prompt_ids: Sequence[Sequence[int]],
    w0_values: Sequence[float],
    pad_token_id: int,
    eos_token_ids: int | Sequence[int],
    calibrate_marginal: bool = True,
    handoff_w: float = HANDOFF_W,
    max_guided_tokens: int = 16384,
    max_total_tokens: int | None = None,
    clamp_val: float = LOG_ODDS_CLAMP,
    num_bisection_iters: int = BISECTION_ITERS,
    d_p_min: float = 0.0,
    d_tau: float = 0.0,
    w_update_gamma: float = 1.0,
    w_max_in_think: float | None = None,
    handoff_after_think: bool = False,
    min_handoff_remaining: int = 256,
    think_end_token_ids: Sequence[int] | None = None,
    sync_check_interval: int = 8,
    seed: int | None = None,
) -> ThreeStreamResult:
    """Run batched 3-stream (`blind`, `true`, `wrong`) decoding with KV-cache compaction.

    Key invariants & optimizations:
    - Left-padded `3 * A` streams in one forward pass with explicit `attention_mask`
      and `position_ids` (bit-for-bit equivalent to unpadded single-sequence passes).
    - Pre-allocated `[3 * A, max_prompt_len + max_guided_tokens]` `attention_mask`
      sliced via zero-copy views (`O(T)` memory instead of `O(T^2)` `torch.cat`).
    - Pre-allocated `[B, max_guided_tokens]` token output buffer.
    - Amortized host sync every `sync_check_interval` steps (default 8) that both
      early-exits when all trajectories finish/hand off AND compacts `past_key_values`
      to drop frozen trajectories, preventing KV-cache OOM at 16k context.
    """
    batch_size = len(blind_prompt_ids)
    if not (len(true_prompt_ids) == batch_size == len(wrong_prompt_ids) == len(w0_values)):
        raise ValueError(
            "blind_prompt_ids, true_prompt_ids, wrong_prompt_ids, and w0_values "
            "must all have identical length B."
        )

    init_w0 = [float(x) for x in w0_values]
    init_handed = [(not handoff_after_think) and (w_val >= handoff_w) for w_val in init_w0]
    init_hstep: list[int | None] = [0 if h else None for h in init_handed]

    if batch_size == 0 or max_guided_tokens <= 0:
        return ThreeStreamResult(
            guided_token_ids=[[] for _ in range(batch_size)],
            valid_lens=[0] * batch_size,
            finished=[False] * batch_size,
            handed_off=init_handed,
            handoff_steps=init_hstep,
            initial_w0=init_w0,
            final_w=list(init_w0),
            active_steps=[0] * batch_size,
            closed_think_in_engine=[False] * batch_size,
        )

    # Filter out trajectories already above handoff_w BEFORE prefill so they consume 0 KV cache
    active_orig_list = [i for i, h in enumerate(init_handed) if not h]
    if not active_orig_list:
        return ThreeStreamResult(
            guided_token_ids=[[] for _ in range(batch_size)],
            valid_lens=[0] * batch_size,
            finished=[False] * batch_size,
            handed_off=init_handed,
            handoff_steps=init_hstep,
            initial_w0=init_w0,
            final_w=list(init_w0),
            active_steps=[0] * batch_size,
            closed_think_in_engine=[False] * batch_size,
        )

    device = next(model.parameters()).device
    eos_list = _resolve_eos_ids(eos_token_ids)
    eos_tensor = (
        torch.tensor(eos_list, dtype=torch.long, device=device)
        if eos_list
        else None
    )
    think_end_list = [int(x) for x in (think_end_token_ids or [])]
    think_end_len = len(think_end_list)
    think_end_tensor = (
        torch.tensor(think_end_list, dtype=torch.long, device=device)
        if think_end_len > 0
        else None
    )
    total_budget = int(max_guided_tokens if max_total_tokens is None else max_total_tokens)
    check_every = max(1, int(sync_check_interval))

    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    # Full-batch [B] result buffers on device
    tokens_buf = torch.full(
        (batch_size, max_guided_tokens),
        fill_value=int(pad_token_id),
        dtype=torch.long,
        device=device,
    )
    valid_len_full = torch.zeros(batch_size, dtype=torch.long, device=device)
    active_steps_full = torch.zeros(batch_size, dtype=torch.long, device=device)
    closed_think_full = torch.zeros(batch_size, dtype=torch.bool, device=device)
    finished_full = torch.zeros(batch_size, dtype=torch.bool, device=device)
    handed_off_full = torch.tensor(init_handed, dtype=torch.bool, device=device)
    handoff_step_full = torch.tensor(
        [0 if h else -1 for h in init_handed], dtype=torch.long, device=device
    )
    final_w_full = torch.tensor(init_w0, dtype=torch.float32, device=device)

    # Active-subset [A] state
    cur_a = len(active_orig_list)
    orig_idx = torch.tensor(active_orig_list, dtype=torch.long, device=device)
    w_cur = final_w_full.index_select(0, orig_idx)
    finished_cur = torch.zeros(cur_a, dtype=torch.bool, device=device)
    handed_off_cur = torch.zeros(cur_a, dtype=torch.bool, device=device)
    closed_think_cur = torch.zeros(cur_a, dtype=torch.bool, device=device)

    # Stack [blind (0..A-1), true (A..2A-1), wrong (2A..3A-1)]
    all_prompts = (
        [blind_prompt_ids[i] for i in active_orig_list]
        + [true_prompt_ids[i] for i in active_orig_list]
        + [wrong_prompt_ids[i] for i in active_orig_list]
    )
    input_ids, init_attn_mask, position_ids, next_pos = build_left_padded_inputs(
        all_prompts, pad_token_id=pad_token_id, device=device
    )
    max_prompt_len = int(input_ids.shape[1])

    # Pre-allocate full attention_mask buffer once (zero torch.cat in decode loop)
    attn_mask_buf = torch.ones(
        (3 * cur_a, max_prompt_len + max_guided_tokens),
        dtype=init_attn_mask.dtype,
        device=device,
    )
    attn_mask_buf[:, :max_prompt_len] = init_attn_mask

    logits_keep_kw: dict[str, Any] = {}
    if supports_logits_to_keep(model):
        logits_keep_kw["logits_to_keep"] = 1

    # Prefill forward pass
    out = model(
        input_ids=input_ids,
        attention_mask=attn_mask_buf[:, :max_prompt_len],
        position_ids=position_ids,
        use_cache=True,
        **logits_keep_kw,
    )
    past_key_values = out.past_key_values
    last_logits = extract_last_logits(out.logits)
    cur_mask_len = max_prompt_len

    for step in range(max_guided_tokens):
        active = ~(finished_cur | handed_off_cur)
        in_think_cur = ~closed_think_cur

        z_blind, z_true, z_wrong = last_logits.chunk(3, dim=0)
        v_sampled, w_next, _, step_is_active = unmix_sample_step_with_stats(
            z_blind=z_blind,
            z_true=z_true,
            z_wrong=z_wrong,
            w=w_cur,
            calibrate_marginal=calibrate_marginal,
            clamp_val=clamp_val,
            num_iters=num_bisection_iters,
            generator=generator,
            d_p_min=d_p_min,
            d_tau=d_tau,
            w_update_gamma=w_update_gamma,
            w_max_in_think=w_max_in_think,
            in_think_mask=in_think_cur,
        )

        # Freeze posterior state & token append for inactive trajectories (pure device ops)
        w_cur = torch.where(active, w_next, w_cur)
        step_tok = torch.where(active, v_sampled, int(pad_token_id))

        tokens_buf[orig_idx, step] = step_tok
        valid_len_full[orig_idx] = valid_len_full[orig_idx] + active.long()
        active_steps_full[orig_idx] = active_steps_full[orig_idx] + (active & step_is_active).long()
        final_w_full[orig_idx] = w_cur

        if think_end_tensor is not None:
            if think_end_len == 1:
                just_closed = active & (v_sampled == think_end_list[0])
            elif step + 1 >= think_end_len:
                window = tokens_buf[orig_idx, step + 1 - think_end_len : step + 1]
                just_closed = active & (window == think_end_tensor.unsqueeze(0)).all(dim=-1)
            else:
                just_closed = torch.zeros(cur_a, dtype=torch.bool, device=device)
            closed_think_cur = closed_think_cur | just_closed
            closed_think_full[orig_idx] = closed_think_cur

        if eos_tensor is not None:
            is_eos = (v_sampled.unsqueeze(-1) == eos_tensor.unsqueeze(0)).any(dim=-1)
        else:
            is_eos = torch.zeros(cur_a, dtype=torch.bool, device=device)

        newly_finished = active & is_eos
        finished_cur = finished_cur | newly_finished
        finished_full[orig_idx] = finished_cur

        remaining_tokens = total_budget - (step + 1)
        if handoff_after_think:
            if (step + 1 < max_guided_tokens) and (remaining_tokens >= min_handoff_remaining):
                newly_handed = active & (~is_eos) & closed_think_cur
            else:
                newly_handed = torch.zeros(cur_a, dtype=torch.bool, device=device)
        else:
            newly_handed = active & (~is_eos) & (w_cur >= handoff_w)
        handed_off_cur = handed_off_cur | newly_handed
        handed_off_full[orig_idx] = handed_off_cur
        handoff_step_full[orig_idx] = torch.where(
            newly_handed,
            torch.full_like(orig_idx, step + 1),
            handoff_step_full[orig_idx],
        )

        if step + 1 >= max_guided_tokens:
            break

        # Amortized host sync: early-exit or compact KV cache every `check_every` steps
        if (step + 1) % check_every == 0:
            keep_mask = ~(finished_cur | handed_off_cur)
            keep_mask_cpu = keep_mask.cpu()
            n_keep = int(keep_mask_cpu.sum().item())
            if n_keep == 0:
                break
            if n_keep < cur_a:
                keep_a = keep_mask.nonzero(as_tuple=False).squeeze(-1)
                keep_3a = torch.cat([keep_a, keep_a + cur_a, keep_a + 2 * cur_a], dim=0)
                past_key_values = _compact_kv_cache(past_key_values, keep_3a)
                attn_mask_buf = attn_mask_buf.index_select(0, keep_3a)
                next_pos = next_pos.index_select(0, keep_3a)
                step_tok = step_tok.index_select(0, keep_a)
                w_cur = w_cur.index_select(0, keep_a)
                finished_cur = finished_cur.index_select(0, keep_a)
                handed_off_cur = handed_off_cur.index_select(0, keep_a)
                closed_think_cur = closed_think_cur.index_select(0, keep_a)
                orig_idx = orig_idx.index_select(0, keep_a)
                cur_a = n_keep

        # Advance KV cache by 1 token across all 3 surviving streams
        cur_mask_len += 1
        step_input_ids = step_tok.repeat(3).unsqueeze(1)
        out = model(
            input_ids=step_input_ids,
            attention_mask=attn_mask_buf[:, :cur_mask_len],
            position_ids=next_pos,
            past_key_values=past_key_values,
            use_cache=True,
            **logits_keep_kw,
        )
        past_key_values = out.past_key_values
        last_logits = extract_last_logits(out.logits)
        next_pos = next_pos + 1

    # Single D2H transfer at end of batch
    valid_lens_list = valid_len_full.cpu().tolist()
    active_steps_list = active_steps_full.cpu().tolist()
    closed_think_list = closed_think_full.cpu().tolist()
    max_valid = max(valid_lens_list) if valid_lens_list else 0
    tok_matrix = (
        tokens_buf[:, :max_valid].cpu().tolist()
        if max_valid > 0
        else [[] for _ in range(batch_size)]
    )
    finished_list = finished_full.cpu().tolist()
    handed_off_list = handed_off_full.cpu().tolist()
    handoff_steps_raw = handoff_step_full.cpu().tolist()
    final_w_list = final_w_full.cpu().tolist()

    guided_token_ids = [
        tok_matrix[i][: valid_lens_list[i]] for i in range(batch_size)
    ]
    handoff_steps = [(int(s) if s >= 0 else None) for s in handoff_steps_raw]

    return ThreeStreamResult(
        guided_token_ids=guided_token_ids,
        valid_lens=[int(x) for x in valid_lens_list],
        finished=[bool(x) for x in finished_list],
        handed_off=[bool(x) for x in handed_off_list],
        handoff_steps=handoff_steps,
        initial_w0=init_w0,
        final_w=[float(x) for x in final_w_list],
        active_steps=[int(x) for x in active_steps_list],
        closed_think_in_engine=[bool(x) for x in closed_think_list],
    )

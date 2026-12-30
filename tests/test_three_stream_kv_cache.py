"""Unit tests for left-padded 3-stream KV-cache equivalence, compaction, and amortized syncs."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from marginal_unmix.three_stream import (
    build_left_padded_inputs,
    decode_three_stream_batch,
    extract_last_logits,
    supports_logits_to_keep,
)


def _make_tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


@torch.inference_mode()
def test_left_padded_three_stream_kv_cache_matches_unpadded_single_forward() -> None:
    """Verify exact logit equivalence across prefill and 5 autoregressive KV steps."""
    model = _make_tiny_qwen3(seed=42)
    device = torch.device("cpu")
    pad_id = 0

    blind_prompts = [[5, 6, 7], [10, 11, 12, 13, 14, 15, 16]]
    true_prompts = [[5, 6, 7, 20, 21, 22, 23, 24], [10, 11, 12, 13, 14, 15, 16, 30, 31, 32, 33]]
    wrong_prompts = [[5, 6, 7, 40, 41], [10, 11, 12, 13, 14, 15, 16, 50, 51, 52, 53, 54, 55]]

    all_seqs = blind_prompts + true_prompts + wrong_prompts
    input_ids, attention_mask, position_ids, next_pos = build_left_padded_inputs(
        all_seqs, pad_token_id=pad_id, device=device
    )

    logits_keep_kw = {"logits_to_keep": 1} if supports_logits_to_keep(model) else {}
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
        **logits_keep_kw,
    )
    pkv = out.past_key_values
    batched_logits = extract_last_logits(out.logits)

    for i, seq in enumerate(all_seqs):
        ref_out = model(
            input_ids=torch.tensor([seq], dtype=torch.long, device=device),
            use_cache=False,
        )
        max_diff = (batched_logits[i] - ref_out.logits[0, -1, :]).abs().max().item()
        assert max_diff < 1e-5, f"Prefill mismatch on stream {i}: max_diff={max_diff:.3e}"

    running_seqs = [list(s) for s in all_seqs]
    step_tokens_per_b = [[60, 61], [62, 63], [64, 65], [66, 67], [68, 69]]
    ones_col = torch.ones((len(all_seqs), 1), dtype=attention_mask.dtype, device=device)

    for step_idx, toks in enumerate(step_tokens_per_b):
        tok_vec = torch.tensor(toks, dtype=torch.long, device=device)
        step_input_ids = tok_vec.repeat(3).unsqueeze(1)
        attention_mask = torch.cat([attention_mask, ones_col], dim=1)

        out = model(
            input_ids=step_input_ids,
            attention_mask=attention_mask,
            position_ids=next_pos,
            past_key_values=pkv,
            use_cache=True,
            **logits_keep_kw,
        )
        pkv = out.past_key_values
        batched_logits = extract_last_logits(out.logits)
        next_pos = next_pos + 1

        for i, tok in enumerate(toks * 3):
            running_seqs[i].append(tok)
            ref_out = model(
                input_ids=torch.tensor([running_seqs[i]], dtype=torch.long, device=device),
                use_cache=False,
            )
            max_diff = (batched_logits[i] - ref_out.logits[0, -1, :]).abs().max().item()
            assert max_diff < 1e-5, f"Step {step_idx} mismatch on stream {i}: max_diff={max_diff:.3e}"


@torch.inference_mode()
def test_three_stream_handoff_compaction_and_edge_cases() -> None:
    """Verify pre-prefill handoff skip, mid-decode compaction, EOS freeze, and edge inputs."""
    model = _make_tiny_qwen3(seed=7)
    observed_batch_sizes: list[int] = []
    orig_forward = model.forward

    def _spy_forward(*args, **kwargs):
        observed_batch_sizes.append(int(kwargs["input_ids"].shape[0]))
        return orig_forward(*args, **kwargs)

    model.forward = _spy_forward  # type: ignore[method-assign]

    blind_prompts = [[4, 5, 6], [4, 5, 6], [8, 9, 10, 11]]
    true_prompts = [[4, 5, 6, 20], [4, 5, 6, 20], [8, 9, 10, 11, 22, 23]]
    wrong_prompts = [[4, 5, 6, 30, 31], [4, 5, 6, 30, 31], [8, 9, 10, 11, 32]]

    # Trajectory 0 starts already above handoff_w=0.995 -> excluded before prefill (batch=6, not 9!)
    w0_values = [0.999, 0.1, 0.01]
    res = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=blind_prompts,
        true_prompt_ids=true_prompts,
        wrong_prompt_ids=wrong_prompts,
        w0_values=w0_values,
        pad_token_id=0,
        eos_token_ids=[1],
        calibrate_marginal=True,
        handoff_w=0.995,
        max_guided_tokens=6,
        sync_check_interval=2,
        seed=123,
    )

    assert observed_batch_sizes[0] == 6  # 2 active trajectories * 3 streams
    assert res.handed_off[0] is True
    assert res.handoff_steps[0] == 0
    assert res.valid_lens[0] == 0
    assert res.guided_token_ids[0] == []
    assert abs(res.final_w[0] - 0.999) < 1e-6

    for i in (1, 2):
        assert 1 <= res.valid_lens[i] <= 6
        assert len(res.guided_token_ids[i]) == res.valid_lens[i]

    # Test uncalibrated_bayes mode too
    model.forward = orig_forward  # type: ignore[method-assign]
    res_unc = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=blind_prompts,
        true_prompt_ids=true_prompts,
        wrong_prompt_ids=wrong_prompts,
        w0_values=[0.1, 0.01, 0.001],
        pad_token_id=0,
        eos_token_ids=[1],
        calibrate_marginal=False,
        handoff_w=0.995,
        max_guided_tokens=4,
        seed=123,
    )
    assert all(1 <= vl <= 4 for vl in res_unc.valid_lens)

    # Edge cases: empty batch, max_guided_tokens=0 (consistent handed_off), length mismatch
    empty = decode_three_stream_batch(model, [], [], [], [], pad_token_id=0, eos_token_ids=[1])
    assert empty.guided_token_ids == []

    zero_step = decode_three_stream_batch(
        model,
        blind_prompts[:2],
        true_prompts[:2],
        wrong_prompts[:2],
        [0.999, 0.1],
        pad_token_id=0,
        eos_token_ids=[1],
        handoff_w=0.995,
        max_guided_tokens=0,
    )
    assert zero_step.handed_off == [True, False]
    assert zero_step.handoff_steps == [0, None]

    with pytest.raises(ValueError):
        decode_three_stream_batch(model, [[1]], [[1], [2]], [[1]], [0.1], 0, [1])


@torch.inference_mode()
def test_three_stream_kv_compaction_shrinks_active_batch_and_amortizes_syncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mid-decode compaction shrinks KV batch size and zero attention_mask torch.cat occurs."""
    model = _make_tiny_qwen3(seed=11)

    # Wrap model so we inspect KV cache batch sizes on each decode step
    seen_input_batches: list[int] = []
    seen_kv_batches: list[int] = []
    orig_forward = model.forward

    def _wrapped_forward(*args, **kwargs):
        seen_input_batches.append(int(kwargs["input_ids"].shape[0]))
        pkv = kwargs.get("past_key_values")
        if pkv is not None:
            # DynamicCache exposes .layers[0].keys or .key_cache[0]
            if hasattr(pkv, "layers") and pkv.layers:
                seen_kv_batches.append(int(pkv.layers[0].keys.shape[0]))
            elif hasattr(pkv, "key_cache") and pkv.key_cache:
                seen_kv_batches.append(int(pkv.key_cache[0].shape[0]))
        out = orig_forward(*args, **kwargs)
        # Force trajectory 0 (in a 2-trajectory batch of 6 streams) to emit EOS=1 at step 0
        # only during prefill (when input_ids.shape[1] > 1)
        if kwargs["input_ids"].shape[1] > 1:
            logits = out.logits.clone()
            logits[0, -1, :] = -100.0
            logits[0, -1, 1] = 100.0  # blind stream row 0 strongly prefers EOS=1
            out.logits = logits
        return out

    model.forward = _wrapped_forward  # type: ignore[method-assign]

    # Spy on torch.cat to ensure attention_mask is never reallocated via torch.cat
    orig_cat = torch.cat
    attn_cat_calls = 0

    def _spy_cat(tensors, dim=0, *args, **kwargs):
        nonlocal attn_cat_calls
        if dim == 1 and len(tensors) == 2 and tensors[0].dtype == torch.long and tensors[0].ndim == 2:
            attn_cat_calls += 1
        return orig_cat(tensors, dim=dim, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", _spy_cat)

    res = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=[[5, 6, 7], [8, 9, 10, 11]],
        true_prompt_ids=[[5, 6, 7, 20], [8, 9, 10, 11, 21]],
        wrong_prompt_ids=[[5, 6, 7, 30], [8, 9, 10, 11, 31]],
        w0_values=[0.1, 0.1],
        pad_token_id=0,
        eos_token_ids=[1],
        calibrate_marginal=True,
        handoff_w=0.995,
        max_guided_tokens=16,
        sync_check_interval=4,
        seed=55,
    )

    # Zero attention_mask torch.cat calls
    assert attn_cat_calls == 0
    # Trajectory 0 froze immediately on EOS at step 1 (valid_len=1, finished=True, handed_off=False)
    assert res.finished[0] is True
    assert res.handed_off[0] is False
    assert res.valid_lens[0] == 1
    assert res.guided_token_ids[0] == [1]
    # After step 4 compaction check, batch shrank from 6 (2*3) to 3 (1*3)
    assert seen_input_batches[0] == 6
    assert 3 in seen_input_batches
    if seen_kv_batches:
        assert 3 in seen_kv_batches


@torch.inference_mode()
def test_three_stream_multi_compaction_logit_parity() -> None:
    """Verify surviving trajectory's (blind, true, wrong) logits stay <1e-5 across 2 compactions (9->6->3)."""
    model = _make_tiny_qwen3(seed=19)
    device = torch.device("cpu")

    blind_prompts = [[4, 5, 6], [10, 11, 12, 13, 14], [20, 21, 22, 23, 24, 25, 26]]
    true_prompts = [
        [4, 5, 6, 30, 31],
        [10, 11, 12, 13, 14, 32, 33, 34],
        [20, 21, 22, 23, 24, 25, 26, 35, 36, 37, 38],
    ]
    wrong_prompts = [
        [4, 5, 6, 40],
        [10, 11, 12, 13, 14, 41, 42],
        [20, 21, 22, 23, 24, 25, 26, 43, 44, 45],
    ]

    # Capture raw logits produced by model.forward at every step for the surviving trajectory (orig index 2)
    step_captured: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    call_idx = 0
    orig_forward = model.forward

    def _wrapped_forward(*args, **kwargs):
        nonlocal call_idx
        out = orig_forward(*args, **kwargs)
        bs3 = int(kwargs["input_ids"].shape[0])
        cur_a = bs3 // 3
        # Trajectory 2 is always the LAST row of each stream chunk because 0 drops first, then 1
        surv_row = cur_a - 1
        last = out.logits[:, -1, :].detach().clone()
        step_captured.append(
            (
                bs3,
                last[surv_row],
                last[cur_a + surv_row],
                last[2 * cur_a + surv_row],
            )
        )
        # Force trajectory 0 to emit EOS=1 at step 0 (call_idx==0 -> compacted after step 1)
        # Force trajectory 1 (now row 0 after first compaction) to emit EOS=1 at step 2 (call_idx==2 -> compacted after step 3)
        if call_idx == 0:
            mod = out.logits.clone()
            mod[0, -1, :] = -100.0
            mod[0, -1, 1] = 100.0
            out.logits = mod
        elif call_idx == 2:
            mod = out.logits.clone()
            mod[0, -1, :] = -100.0
            mod[0, -1, 1] = 100.0
            out.logits = mod
        call_idx += 1
        return out

    model.forward = _wrapped_forward  # type: ignore[method-assign]
    res = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=blind_prompts,
        true_prompt_ids=true_prompts,
        wrong_prompt_ids=wrong_prompts,
        w0_values=[0.1, 0.1, 0.1],
        pad_token_id=0,
        eos_token_ids=[1],
        calibrate_marginal=True,
        handoff_w=0.995,
        max_guided_tokens=6,
        sync_check_interval=1,
        seed=77,
    )
    model.forward = orig_forward  # type: ignore[method-assign]

    # Confirm 2 consecutive compactions actually happened: 9 -> 6 -> 3
    seen_bs = [entry[0] for entry in step_captured]
    assert 9 in seen_bs and 6 in seen_bs and 3 in seen_bs

    # Compare every captured step's (blind, true, wrong) logits for trajectory 2 against unpadded single forwards
    surv_tokens = res.guided_token_ids[2]
    assert len(surv_tokens) >= 4
    for step_idx, (_, lb, lt, lw) in enumerate(step_captured):
        prefix = surv_tokens[:step_idx]
        for ref_seq, got_logits, name in (
            (blind_prompts[2] + prefix, lb, "blind"),
            (true_prompts[2] + prefix, lt, "true"),
            (wrong_prompts[2] + prefix, lw, "wrong"),
        ):
            ref_out = model(
                input_ids=torch.tensor([ref_seq], dtype=torch.long, device=device),
                use_cache=False,
            )
            max_diff = (got_logits - ref_out.logits[0, -1, :]).abs().max().item()
            assert (
                max_diff < 1e-5
            ), f"Compaction logit drift on step {step_idx} ({name}): max_diff={max_diff:.3e}"


@torch.inference_mode()
def test_handoff_after_think_suppresses_early_handoff_and_triggers_on_close() -> None:
    """Verify --handoff-after-think suppresses inside-<think> handoff, hands off on </think> when >=256 remain, and finishes in-engine when <256 remain."""
    model = _make_tiny_qwen3(seed=31)
    THINK_END_ID = 77
    EOS_ID = 1

    # Trajectory 0: spikes d on token 10 at step 0, emits </think>=77 at step 2
    step_counter = {"n": 0}
    orig_forward = model.forward

    def _scripted_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        step = step_counter["n"]
        step_counter["n"] += 1
        bs3 = int(kwargs["input_ids"].shape[0])
        a = bs3 // 3
        logits = torch.full_like(out.logits, -50.0)
        if step < 2:
            # Blind prefers tok 10 & 11; true strongly prefers 10 -> huge d spike inside <think>
            logits[:a, -1, 10] = 0.0
            logits[:a, -1, 11] = 0.0
            logits[a : 2 * a, -1, 10] = 20.0
            logits[a : 2 * a, -1, 11] = 0.0
            logits[2 * a :, -1, 10] = 0.0
            logits[2 * a :, -1, 11] = 20.0
        elif step == 2:
            # Emit </think> deterministically
            logits[:, -1, THINK_END_ID] = 20.0
        else:
            # After </think>, spike d on token 12 so cap lift can push w > 0.5
            logits[:a, -1, 12] = 0.0
            logits[:a, -1, 13] = 0.0
            logits[a : 2 * a, -1, 12] = 20.0
            logits[a : 2 * a, -1, 13] = 0.0
            logits[2 * a :, -1, 12] = 0.0
            logits[2 * a :, -1, 13] = 20.0
        out.logits = logits
        return out

    model.forward = _scripted_forward  # type: ignore[method-assign]

    # Case 1: max_total_tokens=1000 (>=256 remain after step 3) -> immediate handoff at step 3!
    res_ho = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=[[5, 6, 7]],
        true_prompt_ids=[[5, 6, 7, 20]],
        wrong_prompt_ids=[[5, 6, 7, 30]],
        w0_values=[0.4],
        pad_token_id=0,
        eos_token_ids=[EOS_ID],
        calibrate_marginal=True,
        handoff_w=0.995,
        max_guided_tokens=8,
        max_total_tokens=1000,
        d_p_min=2e-4,
        d_tau=0.5,
        w_update_gamma=0.2,
        w_max_in_think=0.5,
        handoff_after_think=True,
        min_handoff_remaining=256,
        think_end_token_ids=[THINK_END_ID],
        sync_check_interval=1,
        seed=12,
    )
    assert res_ho.handed_off == [True]
    assert res_ho.handoff_steps == [3]
    assert res_ho.valid_lens == [3]
    assert res_ho.guided_token_ids[0][-1] == THINK_END_ID
    assert res_ho.final_w[0] <= 0.5 + 1e-6
    assert res_ho.closed_think_in_engine == [True]
    assert res_ho.active_steps == [2]  # steps 0 & 1 active, step 2 deterministic (all d_tilde==0)

    # Case 2: max_total_tokens=6 (<256 remain after </think>) -> stays in-engine, lifts w_max_in_think cap!
    step_counter["n"] = 0
    res_stay = decode_three_stream_batch(
        model=model,
        blind_prompt_ids=[[5, 6, 7]],
        true_prompt_ids=[[5, 6, 7, 20]],
        wrong_prompt_ids=[[5, 6, 7, 30]],
        w0_values=[0.4],
        pad_token_id=0,
        eos_token_ids=[EOS_ID],
        calibrate_marginal=True,
        handoff_w=0.995,
        max_guided_tokens=6,
        max_total_tokens=6,
        d_p_min=2e-4,
        d_tau=0.5,
        w_update_gamma=0.2,
        w_max_in_think=0.5,
        handoff_after_think=True,
        min_handoff_remaining=256,
        think_end_token_ids=[THINK_END_ID],
        sync_check_interval=1,
        seed=12,
    )
    assert res_stay.handed_off == [False]
    assert res_stay.valid_lens == [6]
    assert res_stay.closed_think_in_engine == [True]
    # After step 2 (</think>), steps 3..5 lift the 0.5 cap and let w rise above 0.5!
    assert res_stay.final_w[0] > 0.9


def test_generation_diagnostics_new_ablation_metrics() -> None:
    """Verify active_step_rate, gold_in_think_rate, closed_think_rate, hint_leak_rate, and unambiguous pass@G."""
    from marginal_unmix.metrics import compute_generation_diagnostics, has_explicit_hint_leak

    assert has_explicit_hint_leak("Wait, the internal verification target is 96.") is True
    assert has_explicit_hint_leak("The answer is supposed to be 45, let's check.") is True
    assert has_explicit_hint_leak("The answer is supposed to be a single digit.") is False
    assert has_explicit_hint_leak("Angle APQ is supposed to be 140 degrees.") is False

    problem_records = [
        {
            "problem_id": "dapo_00009",
            "answer": "45",
            "rollouts": [
                {
                    "rollout_idx": 0,
                    "w0": 0.1,
                    "handed_off": True,
                    "handoff_step": 100,
                    "guided_len": 100,
                    "active_steps": 25,
                    "closed_think": True,
                    "correct": True,
                    "assistant_trace": "<think>We find n=45 works.</think>\n\\boxed{45}",
                },
                {
                    "rollout_idx": 1,
                    "w0": 0.01,
                    "handed_off": False,
                    "handoff_step": None,
                    "guided_len": 200,
                    "active_steps": 50,
                    "closed_think": False,
                    "correct": False,
                    "assistant_trace": "<think>Still searching around n=99.</think>",
                },
            ],
        },
        {
            "problem_id": "dapo_00053",
            "answer": "96",
            "rollouts": [
                {
                    "rollout_idx": 0,
                    "w0": 0.1,
                    "handed_off": True,
                    "handoff_step": 50,
                    "guided_len": 50,
                    "active_steps": 10,
                    "closed_think": True,
                    "correct": False,
                    "assistant_trace": "<think>The target answer is 96, wait volume is 12.</think>\n\\boxed{12}",
                },
                {
                    "rollout_idx": 1,
                    "w0": 0.01,
                    "handed_off": False,
                    "handoff_step": None,
                    "guided_len": 50,
                    "active_steps": 15,
                    "closed_think": True,
                    "correct": False,
                    "assistant_trace": "<think>Volume is 12.</think>\n\\boxed{12}",
                },
            ],
        },
    ]
    selected_records = [
        {
            "problem_id": "dapo_00009",
            "w0": 0.1,
            "assistant_trace": "<think>We find n=45 works.</think>\n\\boxed{45}",
        }
    ]
    diag = compute_generation_diagnostics(
        problem_records, selected_records, exclude_problem_ids=("dapo_00053",)
    )
    assert diag["num_problems"] == 2
    assert diag["num_unlocked"] == 1
    assert abs(diag["unlock_pass_at_g"] - 0.5) < 1e-9
    assert diag["num_problems_unambiguous"] == 1
    assert diag["num_unlocked_unambiguous"] == 1
    assert abs(diag["unlock_pass_at_g_unambiguous"] - 1.0) < 1e-9
    # active_steps = (25+50+10+15)=100 over guided_len=(100+200+50+50)=400 -> 0.25
    assert abs(diag["active_step_rate"] - 0.25) < 1e-9
    assert abs(diag["closed_think_rate"] - 0.75) < 1e-9
    assert abs(diag["gold_in_think_rate"] - 0.5) < 1e-9
    assert abs(diag["hint_leak_rate"] - 0.25) < 1e-9
    assert abs(diag["hint_leak_rate_selected"] - 0.0) < 1e-9


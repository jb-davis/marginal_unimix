"""Evaluation metrics, generation diagnostics, and low-RAM fp32->bf16 checkpoint merging."""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_PIVOT_RE = re.compile(r"\b(wait|alternatively)\b", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: `1 - C(n - c, k) / C(n, k)`."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def count_reasoning_pivots(text: str) -> dict[str, int]:
    """Count `"wait"` and `"alternatively"` self-correction pivots."""
    matches = _PIVOT_RE.findall(text or "")
    waits = sum(1 for m in matches if m.lower() == "wait")
    alts = sum(1 for m in matches if m.lower() == "alternatively")
    return {
        "wait": waits,
        "alternatively": alts,
        "total": waits + alts,
    }


def extract_think_inner(trace: str) -> str:
    m = _THINK_BLOCK_RE.search(trace or "")
    if m:
        return m.group(1)
    if "<think>" in (trace or ""):
        return trace.split("<think>", 1)[1]
    return ""


def compute_generation_diagnostics(
    problem_records: Sequence[dict[str, Any]],
    selected_records: Sequence[dict[str, Any]],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Compute rich Stage 02 diagnostics per experimental arm."""
    n_problems = len(problem_records)
    n_unlocked = len(selected_records)
    unlock_rate = (n_unlocked / n_problems) if n_problems > 0 else 0.0

    think_token_lens: list[int] = []
    pivot_wait: list[int] = []
    pivot_alt: list[int] = []
    pivot_total: list[int] = []
    handoff_steps: list[int] = []
    w0_hist: Counter[str] = Counter()

    for rec in problem_records:
        for r in rec.get("rollouts", []):
            hs = r.get("handoff_step")
            if hs is not None:
                handoff_steps.append(int(hs))

    for sel in selected_records:
        trace = sel.get("assistant_trace", "")
        think_text = extract_think_inner(trace)
        if tokenizer is not None:
            t_len = len(tokenizer.encode(think_text, add_special_tokens=False))
        else:
            t_len = len(think_text.split())
        think_token_lens.append(t_len)

        piv = count_reasoning_pivots(trace)
        pivot_wait.append(piv["wait"])
        pivot_alt.append(piv["alternatively"])
        pivot_total.append(piv["total"])

        w0 = sel.get("w0")
        if w0 is not None:
            w0_hist[f"{float(w0):.0e}"] += 1

    handoff_quantiles: dict[str, float] = {}
    if handoff_steps:
        arr = np.asarray(handoff_steps, dtype=np.float64)
        for q in (10, 25, 50, 75, 90):
            handoff_quantiles[f"p{q}"] = float(np.percentile(arr, q))
        handoff_quantiles["mean"] = float(arr.mean())
        handoff_quantiles["count"] = int(len(handoff_steps))

    return {
        "num_problems": n_problems,
        "num_unlocked": n_unlocked,
        "unlock_pass_at_g": unlock_rate,
        "mean_think_tokens": float(np.mean(think_token_lens)) if think_token_lens else 0.0,
        "mean_pivot_wait": float(np.mean(pivot_wait)) if pivot_wait else 0.0,
        "mean_pivot_alternatively": float(np.mean(pivot_alt)) if pivot_alt else 0.0,
        "mean_pivot_total": float(np.mean(pivot_total)) if pivot_total else 0.0,
        "handoff_step_quantiles": handoff_quantiles,
        "winning_w0_histogram": dict(sorted(w0_hist.items())),
    }


def compute_eval_metrics(
    eval_records: Sequence[dict[str, Any]],
    k: int = 8,
) -> dict[str, float]:
    """Aggregate `avg@k`, unbiased `pass@k`, mean response length, and `<think>` truncation rate."""
    if not eval_records:
        return {
            "num_problems": 0,
            f"avg@{k}": 0.0,
            f"pass@{k}": 0.0,
            "mean_response_len": 0.0,
            "think_truncation_rate": 0.0,
        }

    avg_scores: list[float] = []
    pass_scores: list[float] = []
    resp_lens: list[int] = []
    truncated = 0
    total_rollouts = 0

    for rec in eval_records:
        rollouts = rec.get("rollouts", [])
        n = len(rollouts)
        c = sum(1 for r in rollouts if r.get("correct"))
        avg_scores.append(c / n if n > 0 else 0.0)
        pass_scores.append(pass_at_k(n, c, k))
        for r in rollouts:
            total_rollouts += 1
            resp_lens.append(int(r.get("num_tokens", 0)))
            if not r.get("closed_think", False):
                truncated += 1

    return {
        "num_problems": len(eval_records),
        f"avg@{k}": float(np.mean(avg_scores)),
        f"pass@{k}": float(np.mean(pass_scores)),
        "mean_response_len": float(np.mean(resp_lens)) if resp_lens else 0.0,
        "think_truncation_rate": (
            truncated / total_rollouts if total_rollouts > 0 else 0.0
        ),
    }


def _atomic_save_model_dir(model: Any, tokenizer: Any, output_path: Path) -> Path:
    """Save model + tokenizer into a staging dir and atomically swap into `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.parent / f".{output_path.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        model.config.torch_dtype = torch.bfloat16
        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        (staging / ".merge_complete").write_text("ok\n", encoding="utf-8")
        if output_path.exists():
            shutil.rmtree(output_path)
        staging.rename(output_path)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return output_path


@torch.inference_mode()
def merge_checkpoints_linear(
    base_model_path: str | Path,
    sft_model_path: str | Path,
    output_path: str | Path,
    lam: float,
) -> Path:
    """Materialize `theta(lambda) = (1 - lambda) * theta_0 + lambda * theta_sft`.

    Computes each tensor strictly in `fp32` in-place (preserving on-disk precision
    without holding two full fp32 models + a third state_dict in RAM) and saves
    atomically in `bfloat16` safetensors with `config.torch_dtype = bfloat16`.
    """
    out = Path(output_path)
    lam_f = float(lam)

    if abs(lam_f - 1.0) < 1e-9:
        model_sft = AutoModelForCausalLM.from_pretrained(
            sft_model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
        try:
            return _atomic_save_model_dir(model_sft, tokenizer, out)
        finally:
            del model_sft

    if abs(lam_f) < 1e-9:
        model_base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
        try:
            return _atomic_save_model_dir(model_base, tokenizer, out)
        finally:
            del model_base

    # Load native on-disk dtype ("auto") so bf16 weights stay bf16 in RAM while
    # fp32 checkpoints retain full fp32 precision during per-tensor fp32 arithmetic.
    model_base = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype="auto",
        device_map="cpu",
        trust_remote_code=True,
    )
    model_sft = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        torch_dtype="auto",
        device_map="cpu",
        trust_remote_code=True,
    )

    alpha = 1.0 - lam_f
    beta = lam_f

    sft_params = dict(model_sft.named_parameters())
    for name, p_base in model_base.named_parameters():
        if name not in sft_params:
            raise KeyError(f"Parameter {name} missing from SFT checkpoint {sft_model_path}")
        p_sft = sft_params[name]
        if p_base.is_floating_point():
            merged = (alpha * p_base.detach().float() + beta * p_sft.detach().float()).to(
                torch.bfloat16
            )
            p_base.data = merged

    sft_buffers = dict(model_sft.named_buffers())
    for name, b_base in model_base.named_buffers():
        if name not in sft_buffers:
            continue
        b_sft = sft_buffers[name]
        if b_base.is_floating_point():
            b_base.data = (
                alpha * b_base.detach().float() + beta * b_sft.detach().float()
            ).to(torch.bfloat16)
        else:
            b_base.data = b_sft.detach().clone()

    del sft_params, sft_buffers, model_sft
    if hasattr(model_base, "tie_weights"):
        model_base.tie_weights()

    tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
    try:
        return _atomic_save_model_dir(model_base, tokenizer, out)
    finally:
        del model_base

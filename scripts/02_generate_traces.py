#!/usr/bin/env python3
"""Stage 02: Generate synthetic traces for all 3 arms with fast vLLM suffix handoff."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import marginal_unmix  # noqa: F401,E402

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from marginal_unmix.config import (
    ARMS,
    DEFAULT_MODEL_ID,
    HANDOFF_W,
    SMOKE,
    W0_GRID,
    set_seed,
)
from marginal_unmix.grading import grade_response
from marginal_unmix.io_utils import (
    append_jsonl,
    cleanup_gpu_memory,
    load_existing_keys,
    read_jsonl,
    write_json,
    write_jsonl,
)
from marginal_unmix.metrics import compute_generation_diagnostics
from marginal_unmix.prompts import (
    canonicalize_assistant_trace,
    decode_completion_preserving_think,
    format_chat_prompt,
    has_valid_single_think_block,
    prompt_ends_with_think,
)
from marginal_unmix.fast_qwen3 import (
    FastQwen3ThreeStreamEngine,
    ThreeStreamJob,
    ThreeStreamJobResult,
    is_fast_qwen3_available,
)
from marginal_unmix.three_stream import decode_three_stream_batch
from marginal_unmix.vllm_utils import GenerationEngine, collect_eos_token_ids

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("02_generate_traces")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate traces for naive_priv, uncalibrated_bayes, and marginal_unmix."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--arm",
        type=str,
        choices=[*ARMS, "all"],
        default="all",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-k0-path", type=Path, default=None)
    parser.add_argument("--num-rollouts", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-guided-tokens", type=int, default=None)
    parser.add_argument("--handoff-w", type=float, default=HANDOFF_W)
    parser.add_argument(
        "--d-p-min",
        type=float,
        default=0.0,
        help="Minimum blind probability p(v) for log-odds support mask (e.g. 2e-4). 0 disables.",
    )
    parser.add_argument(
        "--d-tau",
        type=float,
        default=0.0,
        help="Softshrink threshold lambda applied to masked centered log-odds d (e.g. 0.5). 0 disables.",
    )
    parser.add_argument(
        "--w-update-gamma",
        type=float,
        default=1.0,
        help="Logit-space damping factor for posterior update inside <think> (1.0=exact, 0.2=damped, 0.0=constant w).",
    )
    parser.add_argument(
        "--w-max-in-think",
        type=float,
        default=None,
        help="Maximum posterior cap w_max while inside <think> (e.g. 0.5). Lifted once </think> is emitted.",
    )
    parser.add_argument(
        "--handoff-after-think",
        action="store_true",
        help="Suppress handoff inside <think>; hand off immediately to vLLM once </think> is emitted (unless <min-handoff-remaining tokens remain).",
    )
    parser.add_argument(
        "--min-handoff-remaining",
        type=int,
        default=256,
        help="Minimum remaining tokens after </think> required to hand off to vLLM (otherwise finish in-engine).",
    )
    parser.add_argument(
        "--exclude-problem-ids",
        type=str,
        default="dapo_00053",
        help="Comma-separated problem IDs excluded for unambiguous unlock_pass@G reporting.",
    )
    parser.add_argument("--hf-prompt-batch-size", type=int, default=1)
    parser.add_argument(
        "--three-stream-engine",
        type=str,
        choices=["auto", "fast", "hf"],
        default="auto",
        help="Phase A 3-stream decoder: 'fast' (CUDA-graphed FlashInfer PagedAttention), "
        "'hf' (standard Hugging Face DynamicCache), or 'auto' (fast on CUDA+FlashInfer for Qwen3).",
    )
    parser.add_argument(
        "--fast-slots",
        type=int,
        default=24,
        help="Concurrent trajectory slots (3*K streams) for continuous-batching fast engine.",
    )
    parser.add_argument("--handoff-chunk-size", type=int, default=64)
    parser.add_argument("--sync-check-interval", type=int, default=8)
    parser.add_argument("--backend", type=str, choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--hf-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def _select_w0_grid(num_rollouts: int) -> list[float]:
    if num_rollouts <= len(W0_GRID):
        return [float(x) for x in W0_GRID[:num_rollouts]]
    extra = [float(W0_GRID[-1])] * (num_rollouts - len(W0_GRID))
    return [float(x) for x in W0_GRID] + extra


def load_valid_prefix_rows(
    prefix_path: Path,
    train_by_id: dict[str, dict[str, Any]],
    num_rollouts: int,
) -> dict[str, dict[str, Any]]:
    """Load deduplicated Phase A prefix rows matching current train_k0 & rollout count."""
    valid: dict[str, dict[str, Any]] = {}
    for rec in read_jsonl(prefix_path):
        pid = str(rec.get("problem_id", ""))
        if pid not in train_by_id:
            continue
        if rec.get("problem") != train_by_id[pid].get("problem"):
            continue
        if len(rec.get("trajectories", [])) != num_rollouts:
            continue
        valid[pid] = rec
    return valid


def load_valid_arm_rows(
    all_path: Path,
    train_by_id: dict[str, dict[str, Any]],
    num_rollouts: int,
) -> dict[str, dict[str, Any]]:
    """Load deduplicated Stage 02 rollout rows matching current train_k0 & rollout count."""
    valid: dict[str, dict[str, Any]] = {}
    for rec in read_jsonl(all_path):
        pid = str(rec.get("problem_id", ""))
        if pid not in train_by_id:
            continue
        if rec.get("problem") != train_by_id[pid].get("problem"):
            continue
        if len(rec.get("rollouts", [])) != num_rollouts:
            continue
        valid[pid] = rec
    return valid


def build_phase_b_handoff_jobs(
    chunk_records: list[dict[str, Any]],
    max_tokens: int,
    max_model_len: int | None = None,
) -> list[tuple[int, int, list[int], int]]:
    """Collect exact token-ID continuation jobs for all unfinished trajectories.

    Includes trajectories that crossed `handoff_w` as well as trajectories that
    exhausted `max_guided_tokens < max_tokens` without emitting EOS, clamping
    `remaining` to `max_model_len` when configured.
    """
    jobs: list[tuple[int, int, list[int], int]] = []
    for p_idx, rec in enumerate(chunk_records):
        b_ids = rec["blind_prompt_ids"]
        for t_idx, tr in enumerate(rec["trajectories"]):
            remaining = max_tokens - int(tr["valid_len"])
            if (not tr["finished"]) and remaining > 0:
                exact_ids = list(b_ids) + list(tr["guided_token_ids"])
                if max_model_len is not None:
                    remaining = min(remaining, max_model_len - len(exact_ids))
                if remaining > 0:
                    jobs.append((p_idx, t_idx, exact_ids, remaining))
    return jobs


def _run_naive_priv(
    train_k0: list[dict[str, Any]],
    traces_dir: Path,
    args: argparse.Namespace,
) -> None:
    all_path = traces_dir / "naive_priv_all.jsonl"
    if args.overwrite and all_path.exists():
        all_path.unlink()
    train_index = {r["problem_id"]: idx for idx, r in enumerate(train_k0)}
    train_by_id = {r["problem_id"]: r for r in train_k0}
    done_valid = load_valid_arm_rows(all_path, train_by_id, args.num_rollouts)
    pending = [r for r in train_k0 if r["problem_id"] not in done_valid]

    if pending:
        engine = GenerationEngine(
            model_id=args.model,
            backend=args.backend,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            seed=args.seed,
            hf_batch_size=args.hf_batch_size,
        )
        try:
            sample_prompt = format_chat_prompt(
                engine.tokenizer,
                pending[0]["problem"],
                hint_answer=pending[0]["answer"],
                enable_thinking=True,
            )
            opens_think = prompt_ends_with_think(sample_prompt)

            for start in range(0, len(pending), args.handoff_chunk_size):
                chunk = pending[start : start + args.handoff_chunk_size]
                chunk_seed = args.seed + train_index[chunk[0]["problem_id"]]
                true_prompts = [
                    format_chat_prompt(
                        engine.tokenizer,
                        rec["problem"],
                        hint_answer=rec["answer"],
                        enable_thinking=True,
                    )
                    for rec in chunk
                ]
                generations = engine.generate_text(
                    prompts=true_prompts,
                    n=args.num_rollouts,
                    temperature=1.0,
                    top_p=1.0,
                    max_tokens=args.max_tokens,
                    seed=chunk_seed,
                )

                records_out: list[dict[str, Any]] = []
                for rec, samples in zip(chunk, generations):
                    rollouts: list[dict[str, Any]] = []
                    for idx, s in enumerate(samples):
                        canon = canonicalize_assistant_trace(
                            s.text, prompt_opens_think=opens_think
                        )
                        g = grade_response(canon, rec["answer"])
                        valid_think = has_valid_single_think_block(canon)
                        rollouts.append(
                            {
                                "rollout_idx": idx,
                                "w0": None,
                                "final_w": None,
                                "handed_off": False,
                                "handoff_step": None,
                                "guided_len": 0,
                                "total_tokens": len(s.token_ids),
                                "closed_think": g["closed_think"],
                                "valid_single_think": valid_think,
                                "correct": g["correct"],
                                "boxed_raw": g["boxed_raw"],
                                "normalized_answer": g["normalized_answer"],
                                "assistant_trace": canon,
                            }
                        )
                    records_out.append(
                        {
                            "arm": "naive_priv",
                            "problem_id": rec["problem_id"],
                            "problem": rec["problem"],
                            "answer": rec["answer"],
                            "modal_wrong_answer": rec["modal_wrong_answer"],
                            "rollouts": rollouts,
                        }
                    )
                append_jsonl(all_path, records_out)
        finally:
            engine.close()

    _select_and_save_arm(
        arm="naive_priv",
        all_path=all_path,
        traces_dir=traces_dir,
        model_id=args.model,
        seed=args.seed,
        train_by_id=train_by_id,
        num_rollouts=args.num_rollouts,
        args=args,
    )


def _run_three_stream_arm(
    arm: str,
    calibrate_marginal: bool,
    train_k0: list[dict[str, Any]],
    traces_dir: Path,
    args: argparse.Namespace,
) -> None:
    prefix_path = traces_dir / f"{arm}_prefixes.jsonl"
    all_path = traces_dir / f"{arm}_all.jsonl"

    if args.overwrite:
        if prefix_path.exists():
            prefix_path.unlink()
        if all_path.exists():
            all_path.unlink()

    train_index = {r["problem_id"]: idx for idx, r in enumerate(train_k0)}
    train_by_id = {r["problem_id"]: r for r in train_k0}
    w0_list = _select_w0_grid(args.num_rollouts)
    done_prefixes = load_valid_prefix_rows(prefix_path, train_by_id, args.num_rollouts)
    pending_prefix = [r for r in train_k0 if r["problem_id"] not in done_prefixes]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_ids = collect_eos_token_ids(tokenizer)

    # Phase A: 3-stream guided prefix decoding (CUDA-graphed FlashInfer fast engine or HF fallback)
    if pending_prefix:
        think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        use_fast = False
        if args.three_stream_engine in ("auto", "fast") and is_fast_qwen3_available():
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
            if getattr(cfg, "model_type", None) == "qwen3":
                use_fast = True
            elif args.three_stream_engine == "fast":
                raise RuntimeError(
                    f"--three-stream-engine fast requires Qwen3, got model_type={getattr(cfg, 'model_type', None)!r}"
                )
        elif args.three_stream_engine == "fast":
            raise RuntimeError(
                "--three-stream-engine fast requested, but CUDA + flashinfer are unavailable."
            )

        if use_fast:
            total_jobs = len(pending_prefix) * len(w0_list)
            eff_slots = min(args.fast_slots, max(1, total_jobs))
            max_guided = min(args.max_guided_tokens, args.max_tokens)
            max_prompt_est = 2048
            logger.info(
                "[%s] Phase A (FAST): FlashInfer CUDA-graphed 3-stream decode on %d prompts (%d jobs, slots=%d)",
                arm,
                len(pending_prefix),
                total_jobs,
                eff_slots,
            )

            jobs: list[ThreeStreamJob] = []
            prob_meta: dict[int, dict[str, Any]] = {}
            job_to_prob: dict[int, tuple[int, int]] = {}
            next_job_id = 0
            max_seen_prompt = 0
            for p_i, rec in enumerate(pending_prefix):
                blind_str = format_chat_prompt(
                    tokenizer, rec["problem"], hint_answer=None, enable_thinking=True
                )
                true_str = format_chat_prompt(
                    tokenizer,
                    rec["problem"],
                    hint_answer=rec["answer"],
                    enable_thinking=True,
                )
                wrong_str = format_chat_prompt(
                    tokenizer,
                    rec["problem"],
                    hint_answer=rec["modal_wrong_answer"],
                    enable_thinking=True,
                )
                b_ids = tokenizer.encode(blind_str, add_special_tokens=False)
                t_ids = tokenizer.encode(true_str, add_special_tokens=False)
                w_ids = tokenizer.encode(wrong_str, add_special_tokens=False)
                max_seen_prompt = max(max_seen_prompt, len(b_ids), len(t_ids), len(w_ids))
                prob_meta[p_i] = {
                    "rec": rec,
                    "blind_prompt_ids": b_ids,
                    "prompt_opens_think": prompt_ends_with_think(blind_str),
                    "completed": {},
                }
                for r_idx, w0_val in enumerate(w0_list):
                    jobs.append(
                        ThreeStreamJob(
                            job_id=next_job_id,
                            blind_prompt_ids=b_ids,
                            true_prompt_ids=t_ids,
                            wrong_prompt_ids=w_ids,
                            w0=w0_val,
                        )
                    )
                    job_to_prob[next_job_id] = (p_i, r_idx)
                    next_job_id += 1

            max_seq_needed = max_seen_prompt + max_guided + 32
            if args.max_model_len is not None:
                max_seq_needed = min(max_seq_needed, args.max_model_len)
            else:
                max_seq_needed = max(max_seq_needed, max_prompt_est + max_guided)

            fast_engine = FastQwen3ThreeStreamEngine(
                model_id=args.model,
                max_slots=eff_slots,
                max_seq_len=max_seq_needed,
            )
            finished_problems = 0
            g_n = len(w0_list)

            def _on_job_done(res: ThreeStreamJobResult) -> None:
                nonlocal finished_problems
                p_i, r_idx = job_to_prob[res.job_id]
                meta = prob_meta[p_i]
                meta["completed"][r_idx] = res
                if len(meta["completed"]) == g_n:
                    rec = meta["rec"]
                    trajs = []
                    for j in range(g_n):
                        rj: ThreeStreamJobResult = meta["completed"][j]
                        trajs.append(
                            {
                                "rollout_idx": j,
                                "w0": rj.initial_w0,
                                "final_w": rj.final_w,
                                "finished": rj.finished,
                                "handed_off": rj.handed_off,
                                "handoff_step": rj.handoff_step,
                                "valid_len": rj.valid_len,
                                "active_steps": rj.active_steps,
                                "closed_think_in_engine": rj.closed_think_in_engine,
                                "guided_token_ids": rj.guided_token_ids,
                            }
                        )
                    append_jsonl(
                        prefix_path,
                        [
                            {
                                "arm": arm,
                                "problem_id": rec["problem_id"],
                                "problem": rec["problem"],
                                "answer": rec["answer"],
                                "modal_wrong_answer": rec["modal_wrong_answer"],
                                "prompt_opens_think": meta["prompt_opens_think"],
                                "blind_prompt_ids": meta["blind_prompt_ids"],
                                "trajectories": trajs,
                            }
                        ],
                    )
                    finished_problems += 1
                    logger.info(
                        "[%s] Fast 3-stream prefixes completed %d / %d (%s)",
                        arm,
                        finished_problems,
                        len(pending_prefix),
                        rec["problem_id"],
                    )

            try:
                fast_engine.run_jobs(
                    jobs=jobs,
                    eos_token_ids=eos_ids,
                    calibrate_marginal=calibrate_marginal,
                    handoff_w=args.handoff_w,
                    max_guided_tokens=max_guided,
                    max_total_tokens=args.max_tokens,
                    d_p_min=args.d_p_min,
                    d_tau=args.d_tau,
                    w_update_gamma=args.w_update_gamma,
                    w_max_in_think=args.w_max_in_think,
                    handoff_after_think=args.handoff_after_think,
                    min_handoff_remaining=args.min_handoff_remaining,
                    think_end_token_ids=think_end_ids,
                    seed=args.seed,
                    on_job_complete=_on_job_done,
                )
            finally:
                fast_engine.close()
                cleanup_gpu_memory()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            logger.info(
                "[%s] Phase A (HF): 3-stream prefix decode on %d prompts (device=%s, dtype=%s, prompt_bs=%d)",
                arm,
                len(pending_prefix),
                device,
                torch_dtype,
                args.hf_prompt_batch_size,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
            ).to(device)
            model.eval()
            eos_ids = collect_eos_token_ids(tokenizer, model)

            try:
                for start in range(0, len(pending_prefix), args.hf_prompt_batch_size):
                    batch_probs = pending_prefix[start : start + args.hf_prompt_batch_size]
                    batch_seed = args.seed + train_index[batch_probs[0]["problem_id"]]
                    blind_ids_batch: list[list[int]] = []
                    true_ids_batch: list[list[int]] = []
                    wrong_ids_batch: list[list[int]] = []
                    w0_batch: list[float] = []
                    per_prob_blind_ids: list[list[int]] = []
                    per_prob_opens_think: list[bool] = []

                    for rec in batch_probs:
                        blind_str = format_chat_prompt(
                            tokenizer, rec["problem"], hint_answer=None, enable_thinking=True
                        )
                        true_str = format_chat_prompt(
                            tokenizer,
                            rec["problem"],
                            hint_answer=rec["answer"],
                            enable_thinking=True,
                        )
                        wrong_str = format_chat_prompt(
                            tokenizer,
                            rec["problem"],
                            hint_answer=rec["modal_wrong_answer"],
                            enable_thinking=True,
                        )
                        b_ids = tokenizer.encode(blind_str, add_special_tokens=False)
                        t_ids = tokenizer.encode(true_str, add_special_tokens=False)
                        w_ids = tokenizer.encode(wrong_str, add_special_tokens=False)
                        per_prob_blind_ids.append(b_ids)
                        per_prob_opens_think.append(prompt_ends_with_think(blind_str))

                        for w0_val in w0_list:
                            blind_ids_batch.append(b_ids)
                            true_ids_batch.append(t_ids)
                            wrong_ids_batch.append(w_ids)
                            w0_batch.append(w0_val)

                    res = decode_three_stream_batch(
                        model=model,
                        blind_prompt_ids=blind_ids_batch,
                        true_prompt_ids=true_ids_batch,
                        wrong_prompt_ids=wrong_ids_batch,
                        w0_values=w0_batch,
                        pad_token_id=int(tokenizer.pad_token_id),
                        eos_token_ids=eos_ids,
                        calibrate_marginal=calibrate_marginal,
                        handoff_w=args.handoff_w,
                        max_guided_tokens=min(args.max_guided_tokens, args.max_tokens),
                        max_total_tokens=args.max_tokens,
                        d_p_min=args.d_p_min,
                        d_tau=args.d_tau,
                        w_update_gamma=args.w_update_gamma,
                        w_max_in_think=args.w_max_in_think,
                        handoff_after_think=args.handoff_after_think,
                        min_handoff_remaining=args.min_handoff_remaining,
                        think_end_token_ids=think_end_ids,
                        sync_check_interval=args.sync_check_interval,
                        seed=batch_seed,
                    )

                    out_rows: list[dict[str, Any]] = []
                    g_n = len(w0_list)
                    for p_i, rec in enumerate(batch_probs):
                        trajs: list[dict[str, Any]] = []
                        for j in range(g_n):
                            flat = p_i * g_n + j
                            trajs.append(
                                {
                                    "rollout_idx": j,
                                    "w0": res.initial_w0[flat],
                                    "final_w": res.final_w[flat],
                                    "finished": res.finished[flat],
                                    "handed_off": res.handed_off[flat],
                                    "handoff_step": res.handoff_steps[flat],
                                    "valid_len": res.valid_lens[flat],
                                    "active_steps": (
                                        res.active_steps[flat]
                                        if res.active_steps is not None
                                        else None
                                    ),
                                    "closed_think_in_engine": (
                                        res.closed_think_in_engine[flat]
                                        if res.closed_think_in_engine is not None
                                        else None
                                    ),
                                    "guided_token_ids": res.guided_token_ids[flat],
                                }
                            )
                        out_rows.append(
                            {
                                "arm": arm,
                                "problem_id": rec["problem_id"],
                                "problem": rec["problem"],
                                "answer": rec["answer"],
                                "modal_wrong_answer": rec["modal_wrong_answer"],
                                "prompt_opens_think": per_prob_opens_think[p_i],
                                "blind_prompt_ids": per_prob_blind_ids[p_i],
                                "trajectories": trajs,
                            }
                        )
                    append_jsonl(prefix_path, out_rows)
                    logger.info(
                        "[%s] HF guided prefixes %d..%d / %d",
                        arm,
                        start + 1,
                        start + len(batch_probs),
                        len(pending_prefix),
                    )
            finally:
                del model
                cleanup_gpu_memory()

    # Phase B: Fast vLLM exact-token-ID suffix handoff (deduplicated & chunk-resumable)
    done_all = load_valid_arm_rows(all_path, train_by_id, args.num_rollouts)
    prefix_by_id = load_valid_prefix_rows(prefix_path, train_by_id, args.num_rollouts)
    pending_handoff = [
        prefix_by_id[pid]
        for pid in sorted(prefix_by_id.keys())
        if pid not in done_all
    ]

    if pending_handoff:
        any_jobs = any(
            build_phase_b_handoff_jobs([r], args.max_tokens, args.max_model_len)
            for r in pending_handoff
        )
        engine: GenerationEngine | None = None
        try:
            if any_jobs:
                engine = GenerationEngine(
                    model_id=args.model,
                    backend=args.backend,
                    tensor_parallel_size=args.tensor_parallel_size,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    max_model_len=args.max_model_len,
                    max_num_seqs=args.max_num_seqs,
                    seed=args.seed,
                    hf_batch_size=args.hf_batch_size,
                )
                eos_ids = engine.eos_token_ids or eos_ids

            for start in range(0, len(pending_handoff), args.handoff_chunk_size):
                chunk = pending_handoff[start : start + args.handoff_chunk_size]
                chunk_seed = args.seed + train_index[chunk[0]["problem_id"]]
                handoff_jobs = build_phase_b_handoff_jobs(
                    chunk,
                    max_tokens=args.max_tokens,
                    max_model_len=args.max_model_len,
                )

                suffix_map: dict[tuple[int, int], list[int]] = {}
                if handoff_jobs and engine is not None:
                    logger.info(
                        "[%s] Phase B chunk %d..%d / %d: vLLM suffix handoff for %d trajectories",
                        arm,
                        start + 1,
                        start + len(chunk),
                        len(pending_handoff),
                        len(handoff_jobs),
                    )
                    suffix_samples = engine.generate_from_token_ids(
                        prompt_token_ids_list=[job[2] for job in handoff_jobs],
                        max_tokens_list=[job[3] for job in handoff_jobs],
                        temperature=1.0,
                        top_p=1.0,
                        seed=chunk_seed,
                    )
                    for (p_idx, t_idx, _, _), sample in zip(handoff_jobs, suffix_samples):
                        suffix_map[(p_idx, t_idx)] = list(sample.token_ids)

                completed_rows: list[dict[str, Any]] = []
                for p_idx, rec in enumerate(chunk):
                    opens_think = bool(rec["prompt_opens_think"])
                    rollouts: list[dict[str, Any]] = []
                    for t_idx, tr in enumerate(rec["trajectories"]):
                        guided_ids = list(tr["guided_token_ids"])
                        suffix_ids = suffix_map.get((p_idx, t_idx), [])
                        full_ids = guided_ids + suffix_ids
                        raw_text = decode_completion_preserving_think(
                            tokenizer, full_ids, eos_token_ids=eos_ids
                        )
                        canon = canonicalize_assistant_trace(
                            raw_text, prompt_opens_think=opens_think
                        )
                        g = grade_response(canon, rec["answer"])
                        valid_think = has_valid_single_think_block(canon)
                        rollouts.append(
                            {
                                "rollout_idx": tr["rollout_idx"],
                                "w0": tr["w0"],
                                "final_w": tr["final_w"],
                                "finished_in_hf": tr["finished"],
                                "handed_off": tr["handed_off"],
                                "handoff_step": tr["handoff_step"],
                                "guided_len": len(guided_ids),
                                "active_steps": tr.get("active_steps"),
                                "closed_think_in_engine": tr.get("closed_think_in_engine"),
                                "suffix_len": len(suffix_ids),
                                "total_tokens": len(full_ids),
                                "closed_think": g["closed_think"],
                                "valid_single_think": valid_think,
                                "correct": g["correct"],
                                "boxed_raw": g["boxed_raw"],
                                "normalized_answer": g["normalized_answer"],
                                "assistant_trace": canon,
                            }
                        )
                    completed_rows.append(
                        {
                            "arm": arm,
                            "problem_id": rec["problem_id"],
                            "problem": rec["problem"],
                            "answer": rec["answer"],
                            "modal_wrong_answer": rec["modal_wrong_answer"],
                            "rollouts": rollouts,
                        }
                    )
                append_jsonl(all_path, completed_rows)
        finally:
            if engine is not None:
                engine.close()

    _select_and_save_arm(
        arm=arm,
        all_path=all_path,
        traces_dir=traces_dir,
        model_id=args.model,
        seed=args.seed,
        train_by_id=train_by_id,
        num_rollouts=args.num_rollouts,
        args=args,
    )


def _select_and_save_arm(
    arm: str,
    all_path: Path,
    traces_dir: Path,
    model_id: str,
    seed: int,
    train_by_id: dict[str, dict[str, Any]] | None = None,
    num_rollouts: int | None = None,
    args: argparse.Namespace | None = None,
) -> None:
    """Filter verified closed-think traces and select at most 1 per unlocked problem."""
    if train_by_id is not None and num_rollouts is not None:
        by_id = load_valid_arm_rows(all_path, train_by_id, num_rollouts)
    else:
        all_records = read_jsonl(all_path)
        by_id = {r["problem_id"]: r for r in all_records}
    ordered = [by_id[k] for k in sorted(by_id.keys())]

    selected: list[dict[str, Any]] = []
    for p_idx, rec in enumerate(ordered):
        verified = [
            r
            for r in rec["rollouts"]
            if r.get("closed_think")
            and r.get("valid_single_think", True)
            and r.get("correct")
        ]
        if not verified:
            continue

        if arm in ("uncalibrated_bayes", "marginal_unmix"):
            winner = max(
                verified,
                key=lambda r: (float(r["w0"]), -int(r["rollout_idx"])),
            )
        else:
            rng = random.Random(seed + p_idx)
            winner = rng.choice(verified)

        selected.append(
            {
                "arm": arm,
                "problem_id": rec["problem_id"],
                "problem": rec["problem"],
                "answer": rec["answer"],
                "rollout_idx": winner["rollout_idx"],
                "w0": winner.get("w0"),
                "final_w": winner.get("final_w"),
                "handoff_step": winner.get("handoff_step"),
                "total_tokens": winner.get("total_tokens"),
                "assistant_trace": winner["assistant_trace"],
            }
        )

    selected_path = traces_dir / f"{arm}_selected.jsonl"
    diag_path = traces_dir / f"{arm}_diagnostics.json"
    write_jsonl(selected_path, selected)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    exclude_ids = (
        [x.strip() for x in args.exclude_problem_ids.split(",") if x.strip()]
        if args is not None and getattr(args, "exclude_problem_ids", None)
        else ["dapo_00053"]
    )
    diag = compute_generation_diagnostics(
        ordered,
        selected,
        tokenizer=tokenizer,
        exclude_problem_ids=exclude_ids,
    )
    diag["arm"] = arm
    diag["model"] = model_id
    if args is not None and arm in ("uncalibrated_bayes", "marginal_unmix"):
        diag["decoding_config"] = {
            "d_p_min": args.d_p_min,
            "d_tau": args.d_tau,
            "w_update_gamma": args.w_update_gamma,
            "w_max_in_think": args.w_max_in_think,
            "handoff_after_think": args.handoff_after_think,
            "min_handoff_remaining": args.min_handoff_remaining,
            "handoff_w": args.handoff_w,
        }
    write_json(diag_path, diag)
    act_str = (
        f"{100.0 * diag['active_step_rate']:.1f}%"
        if diag.get("active_step_rate") is not None
        else "n/a"
    )
    logger.info(
        "[%s] Unlocked %d / %d (pass@G=%.3f | unambig=%d/%d=%.3f) | "
        "active=%s | closed_think=%.1f%% | gold_in_think=%.1f%% | hint_leak=%.1f%% | "
        "mean_think_tokens=%.1f | pivots=%.2f",
        arm,
        diag["num_unlocked"],
        diag["num_problems"],
        diag["unlock_pass_at_g"],
        diag["num_unlocked_unambiguous"],
        diag["num_problems_unambiguous"],
        diag["unlock_pass_at_g_unambiguous"],
        act_str,
        100.0 * diag["closed_think_rate"],
        100.0 * diag["gold_in_think_rate"],
        100.0 * diag["hint_leak_rate"],
        diag["mean_think_tokens"],
        diag["mean_pivot_total"],
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        if args.num_rollouts is None:
            args.num_rollouts = SMOKE.gen_g
        if args.max_tokens is None:
            args.max_tokens = SMOKE.gen_max_tokens
        if args.max_guided_tokens is None:
            args.max_guided_tokens = SMOKE.gen_max_tokens
        args.hf_prompt_batch_size = min(args.hf_prompt_batch_size, 2)
    else:
        if args.num_rollouts is None:
            args.num_rollouts = 8
        if args.max_tokens is None:
            args.max_tokens = 16384
        if args.max_guided_tokens is None:
            args.max_guided_tokens = 16384

    train_k0_path = args.train_k0_path or (args.artifacts_dir / "train_k0.jsonl")
    train_k0 = read_jsonl(train_k0_path)
    if not train_k0:
        raise FileNotFoundError(f"Empty or missing train_k0 file: {train_k0_path}")

    traces_dir = args.artifacts_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    arms_to_run = list(ARMS) if args.arm == "all" else [args.arm]
    for arm in arms_to_run:
        logger.info("=== Running Stage 02 arm: %s ===", arm)
        if arm == "naive_priv":
            _run_naive_priv(train_k0, traces_dir, args)
        elif arm == "uncalibrated_bayes":
            _run_three_stream_arm(
                arm=arm,
                calibrate_marginal=False,
                train_k0=train_k0,
                traces_dir=traces_dir,
                args=args,
            )
        elif arm == "marginal_unmix":
            _run_three_stream_arm(
                arm=arm,
                calibrate_marginal=True,
                train_k0=train_k0,
                traces_dir=traces_dir,
                args=args,
            )
        cleanup_gpu_memory()


if __name__ == "__main__":
    main()

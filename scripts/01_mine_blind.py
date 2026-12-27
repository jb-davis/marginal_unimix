#!/usr/bin/env python3
"""Stage 01: Blind N=16 rollout mining to identify 0/16 (K=0) prompts and modal a_hat."""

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

from marginal_unmix.config import DEFAULT_MODEL_ID, SMOKE, set_seed
from marginal_unmix.grading import (
    extract_forced_boxed_answer,
    extract_modal_wrong_answer,
    grade_response,
    parse_clean_integer,
    verify_answer,
)
from marginal_unmix.io_utils import (
    append_jsonl,
    load_existing_keys,
    read_jsonl,
    write_json,
    write_jsonl,
)
from marginal_unmix.prompts import (
    build_forced_boxed_continuation_prompt,
    format_chat_prompt,
    prompt_ends_with_think,
)
from marginal_unmix.vllm_utils import GenerationEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("01_mine_blind")


def load_valid_mining_rows(
    raw_mine_path: Path,
    pool_by_id: dict[str, dict[str, Any]],
    num_rollouts: int,
) -> dict[str, dict[str, Any]]:
    """Load deduplicated blind-mining rows matching current pool problems & rollout count."""
    valid: dict[str, dict[str, Any]] = {}
    for rec in read_jsonl(raw_mine_path):
        pid = str(rec.get("problem_id", ""))
        if pid not in pool_by_id:
            continue
        if rec.get("problem") != pool_by_id[pid].get("problem"):
            continue
        if int(rec.get("num_rollouts", -1)) != num_rollouts:
            continue
        summary = rec.get("rollout_summary")
        if isinstance(summary, list) and len(summary) != num_rollouts:
            continue
        valid[pid] = rec
    return valid


def split_k0_records(
    k0_records: list[dict[str, Any]],
    holdout_size: int,
    train_cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split K=0 records into disjoint `(holdout, train)` lists.

    Guarantees `train` is non-empty whenever `len(k0_records) >= 1` and `train_cap >= 1`.
    """
    if not k0_records:
        return [], []
    rng = random.Random(seed)
    shuffled = list(k0_records)
    rng.shuffle(shuffled)

    if len(shuffled) <= holdout_size:
        holdout_n = min(max(0, len(shuffled) - 1), max(1, len(shuffled) // 3))
    else:
        holdout_n = holdout_size

    holdout = sorted(shuffled[:holdout_n], key=lambda r: r["problem_id"])
    remaining = shuffled[holdout_n:]
    train = sorted(remaining[:train_cap], key=lambda r: r["problem_id"])
    return holdout, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine K=0 (0/16) prompts with blind rollouts and extract modal wrong answer a_hat."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--pool-path", type=Path, default=None)
    parser.add_argument("--num-rollouts", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--holdout-size", type=int, default=None)
    parser.add_argument("--train-cap", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=64)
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


def _fallback_wrong_answer(gold_answer: str) -> str:
    g = parse_clean_integer(gold_answer)
    if g is not None:
        return str(int(g) + 1)
    return "0"


def _clamp_continuation_token_ids(
    tokenizer: Any,
    blind_prompt: str,
    truncated_completion: str,
    max_model_len: int | None,
    gen_tokens: int = 16,
) -> list[int]:
    """Build forced-continuation token IDs safely clamped within `max_model_len`."""
    cont_prompt = build_forced_boxed_continuation_prompt(blind_prompt, truncated_completion)
    ids = tokenizer.encode(cont_prompt, add_special_tokens=False)
    if max_model_len is not None and len(ids) + gen_tokens > max_model_len:
        # Preserve the blind prompt + tail suffix, trimming the middle of the truncated rollout
        budget = max(32, max_model_len - gen_tokens)
        suffix_text = (
            "\nTherefore, the final answer is \\boxed{"
            if "</think>" in truncated_completion
            else "\n</think>\nTherefore, the final answer is \\boxed{"
        )
        prompt_ids = tokenizer.encode(blind_prompt, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
        comp_ids = tokenizer.encode(truncated_completion, add_special_tokens=False)
        keep_comp = max(0, budget - len(prompt_ids) - len(suffix_ids))
        ids = (prompt_ids + comp_ids[:keep_comp] + suffix_ids)[-budget:]
    return ids


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        if args.num_rollouts is None:
            args.num_rollouts = SMOKE.mine_n
        if args.max_tokens is None:
            args.max_tokens = SMOKE.mine_max_tokens
        if args.holdout_size is None:
            args.holdout_size = SMOKE.holdout_size
        if args.train_cap is None:
            args.train_cap = SMOKE.train_cap
        args.chunk_size = min(args.chunk_size, 8)
    else:
        if args.num_rollouts is None:
            args.num_rollouts = 16
        if args.max_tokens is None:
            args.max_tokens = 16384
        if args.holdout_size is None:
            args.holdout_size = 150
        if args.train_cap is None:
            args.train_cap = 800

    pool_path = args.pool_path or (args.artifacts_dir / "pool_3k.jsonl")
    raw_mine_path = args.artifacts_dir / "blind_mining_raw.jsonl"
    holdout_path = args.artifacts_dir / "eval_holdout_k0.jsonl"
    train_path = args.artifacts_dir / "train_k0.jsonl"
    stats_path = args.artifacts_dir / "mine_blind_stats.json"

    pool = read_jsonl(pool_path)
    if not pool:
        raise FileNotFoundError(f"Empty or missing prompt pool: {pool_path}")

    pool_index = {rec["problem_id"]: idx for idx, rec in enumerate(pool)}
    pool_by_id = {rec["problem_id"]: rec for rec in pool}

    if args.overwrite and raw_mine_path.exists():
        raw_mine_path.unlink()

    done_valid = load_valid_mining_rows(raw_mine_path, pool_by_id, args.num_rollouts)
    pending = [rec for rec in pool if rec["problem_id"] not in done_valid]
    logger.info(
        "Pool=%d | already_mined=%d | pending=%d | N=%d | max_tokens=%d",
        len(pool),
        len(done_valid),
        len(pending),
        args.num_rollouts,
        args.max_tokens,
    )

    engine: GenerationEngine | None = None
    try:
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
            sample_prompt = format_chat_prompt(
                engine.tokenizer, pending[0]["problem"], enable_thinking=True
            )
            opens_think = prompt_ends_with_think(sample_prompt)
            logger.info("Detected prompt_ends_with_think=%s for %s", opens_think, args.model)

            for start in range(0, len(pending), args.chunk_size):
                chunk = pending[start : start + args.chunk_size]
                chunk_seed = args.seed + pool_index[chunk[0]["problem_id"]]
                prompts = [
                    format_chat_prompt(
                        engine.tokenizer, rec["problem"], enable_thinking=True
                    )
                    for rec in chunk
                ]
                generations = engine.generate_text(
                    prompts=prompts,
                    n=args.num_rollouts,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=chunk_seed,
                )

                chunk_records: list[dict[str, Any]] = []
                needs_continuation_indices: list[int] = []
                continuation_token_ids: list[list[int]] = []

                for local_i, (rec, prompt_str, samples) in enumerate(
                    zip(chunk, prompts, generations)
                ):
                    graded_list = []
                    for s in samples:
                        g = grade_response(s.text, rec["answer"])
                        g["num_tokens"] = len(s.token_ids)
                        g["finish_reason"] = s.finish_reason
                        g["text"] = s.text
                        graded_list.append(g)

                    num_correct = sum(1 for g in graded_list if g["correct"])
                    modal_wrong, wrong_hist = extract_modal_wrong_answer(
                        graded_list, rec["answer"]
                    )

                    a_hat_source = "modal" if modal_wrong is not None else None
                    if num_correct == 0 and modal_wrong is None:
                        longest = max(graded_list, key=lambda g: g["num_tokens"])
                        cont_ids = _clamp_continuation_token_ids(
                            engine.tokenizer,
                            prompt_str,
                            longest["text"],
                            max_model_len=args.max_model_len,
                            gen_tokens=16,
                        )
                        needs_continuation_indices.append(local_i)
                        continuation_token_ids.append(cont_ids)

                    chunk_records.append(
                        {
                            "problem_id": rec["problem_id"],
                            "source": rec.get("source", "dapo_math_17k"),
                            "problem": rec["problem"],
                            "answer": str(rec["answer"]),
                            "num_rollouts": args.num_rollouts,
                            "num_correct": num_correct,
                            "modal_wrong_answer": modal_wrong,
                            "a_hat_source": a_hat_source,
                            "wrong_answer_counts": wrong_hist,
                            "rollout_summary": [
                                {
                                    "correct": g["correct"],
                                    "closed_think": g["closed_think"],
                                    "boxed_raw": g["boxed_raw"],
                                    "normalized_answer": g["normalized_answer"],
                                    "num_tokens": g["num_tokens"],
                                    "finish_reason": g["finish_reason"],
                                }
                                for g in graded_list
                            ],
                        }
                    )

                if continuation_token_ids:
                    logger.info(
                        "Running forced boxed continuation for %d truncated K=0 prompts",
                        len(continuation_token_ids),
                    )
                    cont_outputs = engine.generate_from_token_ids(
                        prompt_token_ids_list=continuation_token_ids,
                        max_tokens_list=[16] * len(continuation_token_ids),
                        temperature=0.0,
                        top_p=1.0,
                        seed=chunk_seed + 99991,
                    )
                    for idx_in_chunk, cont_sample in zip(
                        needs_continuation_indices, cont_outputs
                    ):
                        rec_out = chunk_records[idx_in_chunk]
                        cand = extract_forced_boxed_answer(cont_sample.text)
                        gold_norm = parse_clean_integer(rec_out["answer"]) or rec_out["answer"]
                        if cand is not None and not verify_answer(cand, gold_norm):
                            rec_out["modal_wrong_answer"] = cand
                            rec_out["a_hat_source"] = "forced_continuation"
                        else:
                            rec_out["modal_wrong_answer"] = _fallback_wrong_answer(gold_norm)
                            rec_out["a_hat_source"] = "fallback_offset"

                append_jsonl(raw_mine_path, chunk_records)
                logger.info(
                    "Mined chunk %d..%d / %d",
                    start + 1,
                    start + len(chunk),
                    len(pending),
                )
    finally:
        if engine is not None:
            engine.close()

    # Deterministic K=0 filtering and disjoint train/holdout split (matching current pool & N)
    by_id = load_valid_mining_rows(raw_mine_path, pool_by_id, args.num_rollouts)
    ordered = [by_id[pid] for pid in sorted(by_id.keys())]

    k0_records = [rec for rec in ordered if int(rec["num_correct"]) == 0]
    for rec in k0_records:
        if not rec.get("modal_wrong_answer"):
            rec["modal_wrong_answer"] = _fallback_wrong_answer(rec["answer"])
            rec["a_hat_source"] = "fallback_offset"

    holdout_records, train_records = split_k0_records(
        k0_records=k0_records,
        holdout_size=args.holdout_size,
        train_cap=args.train_cap,
        seed=args.seed,
    )

    write_jsonl(holdout_path, holdout_records)
    write_jsonl(train_path, train_records)

    source_counts: dict[str, int] = {}
    for rec in k0_records:
        src = str(rec.get("a_hat_source", "unknown"))
        source_counts[src] = source_counts.get(src, 0) + 1

    stats = {
        "model": args.model,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "num_rollouts": args.num_rollouts,
        "max_tokens": args.max_tokens,
        "total_mined": len(ordered),
        "total_k0": len(k0_records),
        "k0_fraction": len(k0_records) / len(ordered) if ordered else 0.0,
        "eval_holdout_k0_count": len(holdout_records),
        "train_k0_count": len(train_records),
        "a_hat_source_counts": source_counts,
    }
    write_json(stats_path, stats)
    logger.info(
        "Stage 01 complete: total=%d | K=0=%d | holdout=%d | train=%d",
        len(ordered),
        len(k0_records),
        len(holdout_records),
        len(train_records),
    )


if __name__ == "__main__":
    main()

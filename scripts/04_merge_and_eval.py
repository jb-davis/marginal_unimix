#!/usr/bin/env python3
"""Stage 04: Linear fp32->bf16 checkpoint merging and vLLM benchmark evaluation."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import marginal_unmix  # noqa: F401,E402

from datasets import load_dataset

from marginal_unmix.config import (
    DATASET_AIME25,
    DATASET_BEYOND_AIME,
    DEFAULT_MODEL_ID,
    SMOKE,
    set_seed,
)
from marginal_unmix.decontam import filter_clean_integer_records
from marginal_unmix.grading import grade_response
from marginal_unmix.io_utils import (
    append_jsonl,
    cleanup_gpu_memory,
    ensure_parent,
    read_jsonl,
)
from marginal_unmix.metrics import compute_eval_metrics, merge_checkpoints_linear
from marginal_unmix.prompts import format_chat_prompt
from marginal_unmix.vllm_utils import GenerationEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("04_merge_and_eval")


def load_valid_eval_rows(
    out_path: Path,
    target_ids: set[str],
    num_attempts: int,
    max_tokens: int,
) -> dict[str, dict[str, Any]]:
    """Load deduplicated eval rows matching the target IDs, attempt count, and token budget."""
    valid: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(out_path):
        pid = str(row.get("problem_id", ""))
        if pid not in target_ids:
            continue
        rollouts = row.get("rollouts", [])
        if len(rollouts) != num_attempts:
            continue
        if row.get("max_tokens") is not None and int(row["max_tokens"]) != max_tokens:
            continue
        valid[pid] = row
    return valid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize merged checkpoints theta(lambda) and evaluate in vLLM."
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--sft-checkpoints",
        type=str,
        nargs="*",
        default=[],
        help="List of `label=path` pairs (e.g. marginal_unmix_lr1e-5=artifacts/checkpoints/marginal_unmix_lr1e-5). "
        "If omitted, auto-discovers subdirectories under artifacts/checkpoints/.",
    )
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.5, 1.0])
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-attempts", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=None)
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


def _load_or_fetch_benchmark(
    jsonl_path: Path,
    hf_name: str,
    source_name: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    records = read_jsonl(jsonl_path)
    if not records:
        logger.info("Fetching benchmark %s from Hugging Face...", hf_name)
        ds_dict = load_dataset(hf_name)
        raw: list[dict[str, Any]] = []
        if hasattr(ds_dict, "keys"):
            for sp in sorted(ds_dict.keys()):
                raw.extend(dict(r) for r in ds_dict[sp])
        else:
            raw = [dict(r) for r in ds_dict]
        records = filter_clean_integer_records(raw, source_name=source_name)
        for i, rec in enumerate(records):
            rec["problem_id"] = f"{source_name}_{i:04d}"
    if limit is not None:
        records = records[:limit]
    return records


def _discover_sft_checkpoints(
    explicit: list[str],
    checkpoints_root: Path,
) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    if explicit:
        for spec in explicit:
            if "=" in spec:
                label, path_str = spec.split("=", 1)
                items.append((label.strip(), Path(path_str.strip())))
            else:
                p = Path(spec.strip())
                items.append((p.name, p))
        return items

    if checkpoints_root.exists():
        for child in sorted(checkpoints_root.iterdir()):
            if child.is_dir() and (child / "config.json").exists():
                items.append((child.name, child))
    return items


def _evaluate_model_on_benchmarks(
    model_path: str,
    run_name: str,
    benchmarks: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> dict[str, dict[str, float]]:
    eval_dir = args.artifacts_dir / "eval" / run_name
    eval_dir.mkdir(parents=True, exist_ok=True)

    needs_engine = False
    valid_by_bench: dict[str, dict[str, dict[str, Any]]] = {}
    for b_name, b_records in benchmarks.items():
        out_path = eval_dir / f"{b_name}.jsonl"
        if args.overwrite and out_path.exists():
            out_path.unlink()
        target_ids = {r["problem_id"] for r in b_records}
        valid_rows = load_valid_eval_rows(
            out_path,
            target_ids=target_ids,
            num_attempts=args.num_attempts,
            max_tokens=args.max_tokens,
        )
        valid_by_bench[b_name] = valid_rows
        if any(r["problem_id"] not in valid_rows for r in b_records):
            needs_engine = True

    engine: GenerationEngine | None = None
    try:
        if needs_engine:
            engine = GenerationEngine(
                model_id=model_path,
                backend=args.backend,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                seed=args.seed,
                hf_batch_size=args.hf_batch_size,
            )

        metrics_by_bench: dict[str, dict[str, float]] = {}
        for b_name, b_records in benchmarks.items():
            out_path = eval_dir / f"{b_name}.jsonl"
            target_ids = {r["problem_id"] for r in b_records}
            valid_rows = valid_by_bench[b_name]
            pending = [r for r in b_records if r["problem_id"] not in valid_rows]

            if pending and engine is not None:
                prompts = [
                    format_chat_prompt(
                        engine.tokenizer, rec["problem"], enable_thinking=True
                    )
                    for rec in pending
                ]
                logger.info(
                    "[%s | %s] Generating %d x %d attempts (max_tokens=%d)",
                    run_name,
                    b_name,
                    len(pending),
                    args.num_attempts,
                    args.max_tokens,
                )
                gens = engine.generate_text(
                    prompts=prompts,
                    n=args.num_attempts,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                )
                rows_out: list[dict[str, Any]] = []
                for rec, samples in zip(pending, gens):
                    rollouts = []
                    for s in samples:
                        g = grade_response(s.text, rec["answer"])
                        rollouts.append(
                            {
                                "correct": g["correct"],
                                "closed_think": g["closed_think"],
                                "boxed_raw": g["boxed_raw"],
                                "normalized_answer": g["normalized_answer"],
                                "num_tokens": len(s.token_ids),
                                "finish_reason": s.finish_reason,
                            }
                        )
                    rows_out.append(
                        {
                            "run_name": run_name,
                            "benchmark": b_name,
                            "problem_id": rec["problem_id"],
                            "answer": rec["answer"],
                            "num_attempts": args.num_attempts,
                            "max_tokens": args.max_tokens,
                            "rollouts": rollouts,
                        }
                    )
                append_jsonl(out_path, rows_out)

            # Strictly compute metrics over deduplicated rows matching current benchmark target set
            final_valid = load_valid_eval_rows(
                out_path,
                target_ids=target_ids,
                num_attempts=args.num_attempts,
                max_tokens=args.max_tokens,
            )
            ordered_eval_rows = [
                final_valid[r["problem_id"]]
                for r in b_records
                if r["problem_id"] in final_valid
            ]
            metrics_by_bench[b_name] = compute_eval_metrics(
                ordered_eval_rows, k=args.num_attempts
            )
        return metrics_by_bench
    finally:
        if engine is not None:
            engine.close()


def _write_reports(
    rows: list[dict[str, Any]],
    results_dir: Path,
    k: int,
) -> None:
    csv_path = ensure_parent(results_dir / "metrics.csv")
    md_path = ensure_parent(results_dir / "summary.md")

    fieldnames = [
        "checkpoint",
        "lambda",
        "benchmark",
        "num_problems",
        f"avg@{k}",
        f"pass@{k}",
        "mean_response_len",
        "think_truncation_rate",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [
        "# Marginal Un-Mixing Evaluation Summary",
        "",
        f"| Checkpoint | Lambda | Benchmark | N | avg@{k} | pass@{k} | Mean Len (tok) | `<think>` Trunc Rate |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['checkpoint']}` | {r['lambda']:.2f} | `{r['benchmark']}` | "
            f"{r['num_problems']} | {r[f'avg@{k}']:.4f} | {r[f'pass@{k}']:.4f} | "
            f"{r['mean_response_len']:.1f} | {r['think_truncation_rate']:.4f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved evaluation reports to %s and %s", csv_path, md_path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    eval_limit: int | None = None
    if args.smoke_test:
        if args.num_attempts is None:
            args.num_attempts = SMOKE.eval_n
        if args.max_tokens is None:
            args.max_tokens = SMOKE.eval_max_tokens
        eval_limit = SMOKE.eval_limit
    else:
        if args.num_attempts is None:
            args.num_attempts = 8
        if args.max_tokens is None:
            args.max_tokens = 24576

    holdout_records = read_jsonl(args.artifacts_dir / "eval_holdout_k0.jsonl")
    if eval_limit is not None:
        holdout_records = holdout_records[:eval_limit]

    benchmarks: dict[str, list[dict[str, Any]]] = {
        "eval_holdout_k0": holdout_records,
        "beyond_aime": _load_or_fetch_benchmark(
            args.artifacts_dir / "eval_beyond_aime.jsonl",
            DATASET_BEYOND_AIME,
            "beyond_aime",
            limit=eval_limit,
        ),
        "aime25": _load_or_fetch_benchmark(
            args.artifacts_dir / "eval_aime25.jsonl",
            DATASET_AIME25,
            "aime25",
            limit=eval_limit,
        ),
    }

    eval_targets: list[tuple[str, float, str]] = []
    if not args.skip_base:
        eval_targets.append(("base", 0.0, args.base_model))

    sft_items = _discover_sft_checkpoints(
        args.sft_checkpoints, args.artifacts_dir / "checkpoints"
    )
    merged_root = args.artifacts_dir / "merged"

    for label, sft_path in sft_items:
        for lam in args.lambdas:
            lam_tag = f"{lam:.2f}".replace(".", "p")
            merged_dir = merged_root / f"{label}_lam{lam_tag}"
            is_complete = (merged_dir / ".merge_complete").exists() and (
                merged_dir / "config.json"
            ).exists()
            if not is_complete or args.overwrite:
                logger.info(
                    "Merging %s (lambda=%.2f) in fp32 -> bf16 at %s",
                    label,
                    lam,
                    merged_dir,
                )
                merge_checkpoints_linear(
                    base_model_path=args.base_model,
                    sft_model_path=sft_path,
                    output_path=merged_dir,
                    lam=lam,
                )
                cleanup_gpu_memory()
            eval_targets.append((f"{label}_lam{lam_tag}", float(lam), str(merged_dir)))

    all_rows: list[dict[str, Any]] = []
    k = args.num_attempts
    for run_name, lam, ckpt_path in eval_targets:
        metrics_by_bench = _evaluate_model_on_benchmarks(
            model_path=ckpt_path,
            run_name=run_name,
            benchmarks=benchmarks,
            args=args,
        )
        for b_name, m in metrics_by_bench.items():
            all_rows.append(
                {
                    "checkpoint": run_name,
                    "lambda": lam,
                    "benchmark": b_name,
                    "num_problems": int(m["num_problems"]),
                    f"avg@{k}": float(m[f"avg@{k}"]),
                    f"pass@{k}": float(m[f"pass@{k}"]),
                    "mean_response_len": float(m["mean_response_len"]),
                    "think_truncation_rate": float(m["think_truncation_rate"]),
                }
            )
        cleanup_gpu_memory()

    _write_reports(all_rows, args.results_dir, k=k)


if __name__ == "__main__":
    main()

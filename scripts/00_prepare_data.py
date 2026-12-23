#!/usr/bin/env python3
"""Stage 00: Load, filter to clean integer answers, decontaminate, and sample 3k pool."""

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

import marginal_unmix  # noqa: F401,E402  (sets pure-PyTorch env flags first)

from datasets import load_dataset

from marginal_unmix.config import (
    DATASET_AIME25,
    DATASET_BEYOND_AIME,
    DATASET_DAPO,
    SMOKE,
    set_seed,
)
from marginal_unmix.decontam import (
    decontaminate_candidates,
    filter_clean_integer_records,
)
from marginal_unmix.io_utils import read_jsonl, write_json, write_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("00_prepare_data")


def _load_all_rows(dataset_name: str, split: str | None = None) -> list[dict[str, Any]]:
    """Load rows from a Hugging Face dataset across available splits."""
    if split is not None:
        ds = load_dataset(dataset_name, split=split)
        return [dict(row) for row in ds]

    ds_dict = load_dataset(dataset_name)
    if hasattr(ds_dict, "keys"):
        rows: list[dict[str, Any]] = []
        for sp in sorted(ds_dict.keys()):
            rows.extend(dict(r) for r in ds_dict[sp])
        return rows
    return [dict(row) for row in ds_dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare decontaminated integer-answer math prompt pool."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--dapo-dataset", type=str, default=DATASET_DAPO)
    parser.add_argument("--aime25-dataset", type=str, default=DATASET_AIME25)
    parser.add_argument("--beyond-aime-dataset", type=str, default=DATASET_BEYOND_AIME)
    parser.add_argument("--pool-size", type=int, default=3000)
    parser.add_argument("--cosine-threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        args.pool_size = SMOKE.pool_size

    out_pool = args.artifacts_dir / "pool_3k.jsonl"
    out_aime25 = args.artifacts_dir / "eval_aime25.jsonl"
    out_beyond = args.artifacts_dir / "eval_beyond_aime.jsonl"
    out_stats = args.artifacts_dir / "prepare_data_stats.json"

    if out_pool.exists() and out_aime25.exists() and out_beyond.exists() and not args.overwrite:
        existing = read_jsonl(out_pool)
        logger.info(
            "Found existing %s (%d prompts); pass --overwrite to regenerate.",
            out_pool,
            len(existing),
        )
        return

    logger.info("Loading eval datasets: %s and %s", args.aime25_dataset, args.beyond_aime_dataset)
    aime25_raw = _load_all_rows(args.aime25_dataset)
    beyond_raw = _load_all_rows(args.beyond_aime_dataset)

    aime25_clean = filter_clean_integer_records(aime25_raw, source_name="aime25")
    beyond_clean = filter_clean_integer_records(beyond_raw, source_name="beyond_aime")

    for i, rec in enumerate(aime25_clean):
        rec["problem_id"] = f"aime25_{i:04d}"
    for i, rec in enumerate(beyond_clean):
        rec["problem_id"] = f"beyond_aime_{i:04d}"

    write_jsonl(out_aime25, aime25_clean)
    write_jsonl(out_beyond, beyond_clean)
    logger.info(
        "Saved eval benchmarks: aime25=%d, beyond_aime=%d",
        len(aime25_clean),
        len(beyond_clean),
    )

    logger.info("Loading training candidate dataset: %s", args.dapo_dataset)
    dapo_raw = _load_all_rows(args.dapo_dataset)
    dapo_clean = filter_clean_integer_records(
        dapo_raw, source_name="dapo_math_17k", strip_dapo_wrapper=True
    )
    logger.info(
        "Filtered DAPO rows: raw=%d -> clean_integer_unique=%d",
        len(dapo_raw),
        len(dapo_clean),
    )

    eval_problems = [r["problem"] for r in aime25_clean] + [r["problem"] for r in beyond_clean]
    decontam_candidates, decontam_stats = decontaminate_candidates(
        candidates=dapo_clean,
        eval_problems=eval_problems,
        cosine_threshold=args.cosine_threshold,
        ngram_range=(4, 4),
    )
    logger.info("Decontamination stats: %s", decontam_stats)

    # Deterministic sampling
    rng = random.Random(args.seed)
    indices = list(range(len(decontam_candidates)))
    rng.shuffle(indices)
    target_n = min(args.pool_size, len(indices))
    selected = [dict(decontam_candidates[i]) for i in sorted(indices[:target_n])]
    for i, rec in enumerate(selected):
        rec["problem_id"] = f"dapo_{i:05d}"

    write_jsonl(out_pool, selected)
    stats = {
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "cosine_threshold": args.cosine_threshold,
        "dapo_raw_count": len(dapo_raw),
        "dapo_clean_int_count": len(dapo_clean),
        "aime25_count": len(aime25_clean),
        "beyond_aime_count": len(beyond_clean),
        "decontamination": decontam_stats,
        "sampled_pool_count": len(selected),
    }
    write_json(out_stats, stats)
    logger.info("Wrote %d prompts to %s", len(selected), out_pool)


if __name__ == "__main__":
    main()

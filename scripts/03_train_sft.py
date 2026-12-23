#!/usr/bin/env python3
"""Stage 03: Blind full-parameter mixed-precision bf16 SFT with prompt masking."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import marginal_unmix  # noqa: F401,E402

from marginal_unmix.config import ARMS, DEFAULT_MODEL_ID, SMOKE, set_seed
from marginal_unmix.io_utils import cleanup_gpu_memory, read_jsonl, write_json
from marginal_unmix.sft import train_blind_sft

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("03_train_sft")


def format_lr_tag(lr: float) -> str:
    """Lossless, collision-free LR tag (e.g., 1e-5 -> '1e-5', 1.5e-5 -> '1.5e-5')."""
    return f"{lr:g}".replace("+", "").replace("e-0", "e-")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run blind SFT on selected verified traces (distributed-ready via accelerate/torchrun)."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--arm", type=str, choices=list(ARMS), required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--traces-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=18432)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager", "auto"],
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        if args.max_steps is None:
            args.max_steps = SMOKE.sft_max_steps
        args.max_length = min(args.max_length, SMOKE.sft_max_length)
        args.global_batch_size = min(args.global_batch_size, SMOKE.sft_global_batch_size)
        args.epochs = 1

    traces_path = args.traces_path or (
        args.artifacts_dir / "traces" / f"{args.arm}_selected.jsonl"
    )
    output_dir = args.output_dir or (
        args.artifacts_dir / "checkpoints" / f"{args.arm}_lr{format_lr_tag(args.lr)}"
    )

    if (
        (Path(output_dir) / "config.json").exists()
        and (Path(output_dir) / "train_metrics.json").exists()
        and not args.overwrite
    ):
        logger.info(
            "Found existing completed SFT checkpoint at %s; pass --overwrite to retrain.",
            output_dir,
        )
        return

    records = read_jsonl(traces_path)
    if not records and args.smoke_test:
        train_k0 = read_jsonl(args.artifacts_dir / "train_k0.jsonl")
        if train_k0:
            logger.warning(
                "[smoke-test] 0 unlocked traces in %s; creating %d fallback smoke traces "
                "strictly to verify SFT/merge/eval plumbing.",
                traces_path,
                min(4, len(train_k0)),
            )
            records = [
                {
                    "arm": args.arm,
                    "problem_id": r["problem_id"],
                    "problem": r["problem"],
                    "answer": r["answer"],
                    "assistant_trace": (
                        f"<think>\nLet us solve the problem carefully step by step.\n"
                        f"Wait, let us verify the calculation.\n</think>\n\n"
                        f"Therefore, the final answer is \\boxed{{{r['answer']}}}."
                    ),
                }
                for r in train_k0[:4]
            ]

    if not records:
        raise ValueError(
            f"No training traces found in {traces_path}. Run Stage 02 first."
        )

    logger.info(
        "Starting blind SFT | arm=%s | examples=%d | lr=%.2e | epochs=%d | gbs=%d | max_len=%d",
        args.arm,
        len(records),
        args.lr,
        args.epochs,
        args.global_batch_size,
        args.max_length,
    )

    metrics = train_blind_sft(
        model_id=args.model,
        train_records=records,
        output_dir=output_dir,
        lr=args.lr,
        epochs=args.epochs,
        global_batch_size=args.global_batch_size,
        per_device_batch_size=args.per_device_batch_size,
        max_length=args.max_length,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        attn_implementation=args.attn_implementation,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    if metrics.get("is_main_process", True):
        metrics_out = {k: v for k, v in metrics.items() if k != "is_main_process"}
        metrics_out["arm"] = args.arm
        metrics_out["model"] = args.model
        metrics_out["lr"] = args.lr
        metrics_out["smoke_test"] = args.smoke_test
        write_json(Path(output_dir) / "train_metrics.json", metrics_out)
    cleanup_gpu_memory()
    logger.info("Finished SFT for arm=%s -> %s", args.arm, output_dir)


if __name__ == "__main__":
    main()

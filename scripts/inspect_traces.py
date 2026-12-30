#!/usr/bin/env python3
"""Inspect Stage 01 mining and Stage 02 trace-generation artifacts side by side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from marginal_unmix.config import ARMS
from marginal_unmix.io_utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Stage 01 (K=0 mining) and Stage 02 (3-arm trace generation) artifacts."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--problem-id",
        type=str,
        default=None,
        help="Inspect a specific problem_id across all arms.",
    )
    parser.add_argument(
        "--show-full",
        action="store_true",
        help="When --problem-id is set, print full assistant traces instead of head/tail excerpts.",
    )
    parser.add_argument(
        "--list-unlocked",
        action="store_true",
        help="Print a per-problem unlock matrix across all arms.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _excerpt(text: str, head: int = 500, tail: int = 500) -> str:
    if len(text) <= head + tail + 40:
        return text
    return f"{text[:head]}\n\n... [{len(text) - head - tail} chars omitted] ...\n\n{text[-tail:]}"


def main() -> None:
    args = parse_args()
    art = args.artifacts_dir
    traces_dir = art / "traces"

    # 1. Stage 01 summary
    mine_stats = _load_json(art / "mine_blind_stats.json")
    if mine_stats:
        print("=== STAGE 01: Blind Mining ===")
        for k in [
            "model",
            "total_mined",
            "num_rollouts",
            "max_tokens",
            "total_k0",
            "k0_fraction",
            "eval_holdout_k0_count",
            "train_k0_count",
            "a_hat_source_counts",
        ]:
            if k in mine_stats:
                print(f"  {k}: {mine_stats[k]}")
        print()

    # 2. Stage 02 arm comparison table
    print("=== STAGE 02: 3-Arm Trace Generation Comparison ===")
    header = (
        f"{'Arm':<20} {'Unlocked':>9} {'Unambig':>9} {'Active%':>8} "
        f"{'Closed%':>8} {'GoldThk%':>9} {'Leak%':>7} {'HO p10/p50/p90':>18}"
    )
    print(header)
    print("-" * len(header))

    diags: dict[str, dict[str, Any]] = {}
    selected_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    all_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    for arm in ARMS:
        d = _load_json(traces_dir / f"{arm}_diagnostics.json")
        if d is not None:
            diags[arm] = d
            ho_q = d.get("handoff_step_quantiles") or {}
            ho_str = (
                f"{ho_q.get('p10', '-')}/{ho_q.get('p50', '-')}/{ho_q.get('p90', '-')}"
                if ho_q
                else "-"
            )
            act = d.get("active_step_rate")
            act_str = f"{100.0 * float(act):>7.1f}%" if act is not None else f"{'-':>8}"
            cl = d.get("closed_think_rate")
            cl_str = f"{100.0 * float(cl):>7.1f}%" if cl is not None else f"{'-':>8}"
            gt = d.get("gold_in_think_rate")
            gt_str = f"{100.0 * float(gt):>8.1f}%" if gt is not None else f"{'-':>9}"
            lk = d.get("hint_leak_rate")
            lk_str = f"{100.0 * float(lk):>6.1f}%" if lk is not None else f"{'-':>7}"
            unambig_str = (
                f"{d.get('num_unlocked_unambiguous')}/{d.get('num_problems_unambiguous')}"
                if d.get("num_problems_unambiguous") is not None
                else "-"
            )
            print(
                f"{arm:<20} "
                f"{str(d.get('num_unlocked', 0)) + '/' + str(d.get('num_problems', 0)):>9} "
                f"{unambig_str:>9} "
                f"{act_str} "
                f"{cl_str} "
                f"{gt_str} "
                f"{lk_str} "
                f"{ho_str:>18}"
            )
        sel_path = traces_dir / f"{arm}_selected.jsonl"
        if sel_path.exists():
            selected_by_arm[arm] = {r["problem_id"]: r for r in read_jsonl(sel_path)}
        all_path = traces_dir / f"{arm}_all.jsonl"
        if all_path.exists():
            all_by_arm[arm] = {r["problem_id"]: r for r in read_jsonl(all_path)}

    print()
    for arm in ARMS:
        d = diags.get(arm)
        if d and d.get("winning_w0_histogram"):
            print(f"  [{arm}] winning_w0_histogram: {d['winning_w0_histogram']}")

    # 3. Per-problem matrix
    train_k0_path = art / "train_k0.jsonl"
    train_k0 = {r["problem_id"]: r for r in read_jsonl(train_k0_path)} if train_k0_path.exists() else {}

    if args.list_unlocked and train_k0:
        print("\n=== Per-Problem Unlock Matrix ===")
        print(f"{'problem_id':<16} {'gold':>8} {'a_hat':>8}  {'naive_priv':<12} {'uncal_bayes':<12} {'marg_unmix':<12}")
        for pid in sorted(train_k0.keys()):
            rec = train_k0[pid]
            cells = []
            for arm in ARMS:
                sel = selected_by_arm.get(arm, {}).get(pid)
                if sel:
                    w0 = sel.get("w0")
                    cells.append(f"OK({w0:.0e})" if w0 is not None else "OK")
                else:
                    cells.append("-")
            print(
                f"{pid:<16} {str(rec.get('answer', ''))[:8]:>8} "
                f"{str(rec.get('modal_wrong_answer', ''))[:8]:>8}  "
                f"{cells[0]:<12} {cells[1]:<12} {cells[2]:<12}"
            )

    # 4. Detailed single-problem inspection
    if args.problem_id:
        pid = args.problem_id
        rec = train_k0.get(pid)
        print(f"\n=== Problem {pid} ===")
        if rec:
            print(f"Gold answer:        {rec.get('answer')}")
            print(f"Modal wrong a_hat:  {rec.get('modal_wrong_answer')} (source={rec.get('a_hat_source')})")
            print(f"Problem:\n{rec.get('problem')}\n")
        for arm in ARMS:
            sel = selected_by_arm.get(arm, {}).get(pid)
            all_row = all_by_arm.get(arm, {}).get(pid)
            print(f"--- Arm: {arm} ---")
            if sel:
                print(
                    f"SELECTED: rollout={sel.get('rollout_idx')} w0={sel.get('w0')} "
                    f"final_w={sel.get('final_w')} handoff_step={sel.get('handoff_step')} "
                    f"total_tokens={sel.get('total_tokens')}"
                )
                trace = sel.get("assistant_trace", "")
                print(trace if args.show_full else _excerpt(trace))
            elif all_row:
                rollouts = all_row.get("rollouts", [])
                summary = [
                    (
                        r.get("rollout_idx"),
                        r.get("w0"),
                        r.get("handoff_step"),
                        r.get("total_tokens"),
                        r.get("closed_think"),
                        r.get("normalized_answer"),
                    )
                    for r in rollouts
                ]
                print(f"NOT UNLOCKED. Rollouts (idx, w0, ho_step, toks, closed_think, ans): {summary}")
            else:
                print("No data found.")
            print()


if __name__ == "__main__":
    main()

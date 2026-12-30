#!/usr/bin/env bash
# Run the 3-way cached ablation (A, B, C) on artifacts_pilot64/train_k0.jsonl
# All 3 ablations share --d-p-min 2e-4 --d-tau 0.5 (masked + centered softshrink).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
TRAIN_K0="${TRAIN_K0:-artifacts_pilot64/train_k0.jsonl}"
FAST_SLOTS="${FAST_SLOTS:-24}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-48}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

echo "=== Ablation A: Fix #1 only (d_p_min=2e-4, d_tau=0.5, gamma=1.0, handoff_w=0.995) ==="
python3 scripts/02_generate_traces.py \
  --model "${MODEL}" \
  --train-k0-path "${TRAIN_K0}" \
  --artifacts-dir artifacts_pilot64_abl_a \
  --arm marginal_unmix \
  --num-rollouts 8 \
  --max-tokens 16384 \
  --max-guided-tokens 16384 \
  --max-model-len 20480 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --fast-slots "${FAST_SLOTS}" \
  --d-p-min 2e-4 \
  --d-tau 0.5 \
  --w-update-gamma 1.0 \
  --handoff-w 0.995 \
  --exclude-problem-ids dapo_00053

echo "=== Ablation B: Fix #1 + Fix #2 (d_p_min=2e-4, d_tau=0.5, gamma=0.2, w_max_in_think=0.5, handoff_after_think) ==="
python3 scripts/02_generate_traces.py \
  --model "${MODEL}" \
  --train-k0-path "${TRAIN_K0}" \
  --artifacts-dir artifacts_pilot64_abl_b \
  --arm marginal_unmix \
  --num-rollouts 8 \
  --max-tokens 16384 \
  --max-guided-tokens 16384 \
  --max-model-len 20480 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --fast-slots "${FAST_SLOTS}" \
  --d-p-min 2e-4 \
  --d-tau 0.5 \
  --w-update-gamma 0.2 \
  --w-max-in-think 0.5 \
  --handoff-after-think \
  --min-handoff-remaining 256 \
  --exclude-problem-ids dapo_00053

echo "=== Ablation C: Constant w_t=w0 (d_p_min=2e-4, d_tau=0.5, gamma=0.0, handoff_after_think) ==="
python3 scripts/02_generate_traces.py \
  --model "${MODEL}" \
  --train-k0-path "${TRAIN_K0}" \
  --artifacts-dir artifacts_pilot64_abl_c \
  --arm marginal_unmix \
  --num-rollouts 8 \
  --max-tokens 16384 \
  --max-guided-tokens 16384 \
  --max-model-len 20480 \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --fast-slots "${FAST_SLOTS}" \
  --d-p-min 2e-4 \
  --d-tau 0.5 \
  --w-update-gamma 0.0 \
  --handoff-after-think \
  --min-handoff-remaining 256 \
  --exclude-problem-ids dapo_00053

echo "=== 3-Way Ablation Summary ==="
python3 - <<'PY'
import json, pathlib

runs = [
    ("Ablation A (Fix #1 only)", pathlib.Path("artifacts_pilot64_abl_a/traces/marginal_unmix_diagnostics.json")),
    ("Ablation B (Fix #1+#2)",   pathlib.Path("artifacts_pilot64_abl_b/traces/marginal_unmix_diagnostics.json")),
    ("Ablation C (Const w0)",    pathlib.Path("artifacts_pilot64_abl_c/traces/marginal_unmix_diagnostics.json")),
]
header = f"{'Run':<26} {'All(11)':>8} {'Unamb(10)':>10} {'Active%':>8} {'Closed%':>8} {'GoldThk%':>9} {'Leak%':>7} {'HO p50':>8}"
print(header)
print("-" * len(header))
for label, p in runs:
    if not p.exists():
        print(f"{label:<26} MISSING")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    ho_p50 = (d.get("handoff_step_quantiles") or {}).get("p50", "-")
    ho_s = f"{ho_p50:.0f}" if isinstance(ho_p50, (int, float)) else str(ho_p50)
    act = d.get("active_step_rate")
    act_s = f"{100*act:7.1f}%" if act is not None else "     n/a"
    print(
        f"{label:<26} "
        f"{d['num_unlocked']:>2}/{d['num_problems']:<5} "
        f"{d['num_unlocked_unambiguous']:>3}/{d['num_problems_unambiguous']:<6} "
        f"{act_s} "
        f"{100*d['closed_think_rate']:>7.1f}% "
        f"{100*d['gold_in_think_rate']:>8.1f}% "
        f"{100*d['hint_leak_rate']:>6.1f}% "
        f"{ho_s:>8}"
    )
PY

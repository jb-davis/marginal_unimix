#!/usr/bin/env bash
# End-to-end resumable runner for smoke tests or full 0/16 experiments inside Docker / Vast.ai.
# Usage:
#   bash scripts/run_pipeline.sh --smoke-test
#   bash scripts/run_pipeline.sh --model Qwen/Qwen3-1.7B
#   bash scripts/run_pipeline.sh --model Qwen/Qwen3-4B-Thinking-2507 --lrs "1e-5 3e-5"
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

MODEL="Qwen/Qwen3-1.7B"
SMOKE_FLAG=""
LRS=""
ARMS="naive_priv uncalibrated_bayes marginal_unmix"
MAX_MODEL_LEN_ARGS=()

require_arg() {
  if [[ $# -lt 2 || -z "${2:-}" || "${2:-}" == -* ]]; then
    echo "Error: option $1 requires a non-flag value" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke-test)
      SMOKE_FLAG="--smoke-test"
      shift
      ;;
    --model)
      require_arg "$@"
      MODEL="$2"
      shift 2
      ;;
    --lrs)
      require_arg "$@"
      LRS="$2"
      shift 2
      ;;
    --arms)
      require_arg "$@"
      ARMS="$2"
      shift 2
      ;;
    --max-model-len)
      require_arg "$@"
      MAX_MODEL_LEN_ARGS=(--max-model-len "$2")
      shift 2
      ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

# Apply default LRs only if user did not pass --lrs (order-independent with --smoke-test)
if [[ -z "${LRS}" ]]; then
  if [[ -n "${SMOKE_FLAG}" ]]; then
    LRS="1e-5"
  else
    LRS="1e-5 3e-5"
  fi
fi

export USE_TF=0
export TRANSFORMERS_NO_TF=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_ASYNC_ERROR_HANDLING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "==> Model: ${MODEL} | GPUs: ${NUM_GPUS} | Mode: ${SMOKE_FLAG:-FULL} | LRs: ${LRS}"

echo "==> [Stage 00] Preparing and decontaminating dataset pool..."
python3 scripts/00_prepare_data.py ${SMOKE_FLAG}

echo "==> [Stage 01] Mining 0/16 (K=0) prompts and modal wrong answers..."
python3 scripts/01_mine_blind.py --model "${MODEL}" ${MAX_MODEL_LEN_ARGS[@]+"${MAX_MODEL_LEN_ARGS[@]}"} ${SMOKE_FLAG}

echo "==> [Stage 02] Generating traces for arms: ${ARMS}..."
for arm in ${ARMS}; do
  python3 scripts/02_generate_traces.py --model "${MODEL}" --arm "${arm}" ${MAX_MODEL_LEN_ARGS[@]+"${MAX_MODEL_LEN_ARGS[@]}"} ${SMOKE_FLAG}
done

echo "==> [Stage 03] Running blind SFT..."
CKPT_ARGS=()
for arm in ${ARMS}; do
  for lr in ${LRS}; do
    LR_TAG=$(python3 -c "print(f'{float(\"${lr}\"):g}'.replace('+', '').replace('e-0', 'e-'))")
    CKPT_DIR="artifacts/checkpoints/${arm}_lr${LR_TAG}"
    CKPT_ARGS+=("${arm}_lr${LR_TAG}=${CKPT_DIR}")
    if [[ "${NUM_GPUS}" -ge 2 ]]; then
      torchrun --nproc_per_node="${NUM_GPUS}" scripts/03_train_sft.py \
        --model "${MODEL}" --arm "${arm}" --lr "${lr}" --output-dir "${CKPT_DIR}" ${SMOKE_FLAG}
    else
      python3 scripts/03_train_sft.py \
        --model "${MODEL}" --arm "${arm}" --lr "${lr}" --output-dir "${CKPT_DIR}" ${SMOKE_FLAG}
    fi
  done
done

echo "==> [Stage 04] Merging checkpoints (fp32->bf16) and evaluating in vLLM..."
python3 scripts/04_merge_and_eval.py \
  --base-model "${MODEL}" \
  --sft-checkpoints "${CKPT_ARGS[@]}" \
  --lambdas 0.5 1.0 \
  ${MAX_MODEL_LEN_ARGS[@]+"${MAX_MODEL_LEN_ARGS[@]}"} \
  ${SMOKE_FLAG}

echo "==> Done! See results/summary.md and results/metrics.csv"

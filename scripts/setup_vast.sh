#!/usr/bin/env bash
# Bootstrap script for running directly inside a stock `vllm/vllm-openai` container on Vast.ai
# without building/pushing a custom Docker image first.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

export USE_TF=0
export USE_TORCH=1
export TRANSFORMERS_NO_TF=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Support both uv-based and pip-based vllm/vllm-openai images
if command -v uv >/dev/null 2>&1; then
  PIP_INSTALL=(uv pip install --system --no-cache)
else
  PIP_INSTALL=(python3 -m pip install --no-cache-dir)
fi

echo "==> Pinning pre-installed CUDA & core packages from base container..."
python3 - <<'PY' > /tmp/base-constraints.txt
import importlib.metadata as md
for pkg in (
    "torch",
    "vllm",
    "torchvision",
    "torchaudio",
    "xformers",
    "triton",
    "transformers",
    "tokenizers",
    "numpy",
):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
cat /tmp/base-constraints.txt

echo "==> Installing marginal-unmix dependencies (preserving base torch/vllm/transformers)..."
"${PIP_INSTALL[@]}" -c /tmp/base-constraints.txt \
    "accelerate>=1.0.0" \
    "datasets>=3.0.0" \
    "math-verify>=0.7.0" \
    "scikit-learn>=1.3.0" \
    "safetensors>=0.4.3" \
    "tqdm>=4.66.0" \
    "hf-transfer>=0.1.8" \
    "pytest>=8.0.0" \
    "setuptools>=68.0" \
    "wheel"

echo "==> Installing marginal-unmix package (--no-deps)..."
"${PIP_INSTALL[@]}" --no-deps --no-build-isolation -e .
rm -f /tmp/base-constraints.txt

echo "==> Verifying CUDA, vLLM, Qwen3 support, and core unit tests..."
python3 - <<'PY'
import torch, vllm, transformers
from transformers import Qwen3ForCausalLM
ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
assert ver >= (4, 51), f"Qwen3 requires transformers>=4.51.0, found {transformers.__version__}"
print(
    f"OK | torch={torch.__version__} cuda={torch.cuda.is_available()} "
    f"gpus={torch.cuda.device_count()} vllm={vllm.__version__} "
    f"transformers={transformers.__version__} Qwen3={Qwen3ForCausalLM.__name__}"
)
PY
pytest -v tests/test_bisection_unmix.py tests/test_three_stream_kv_cache.py tests/test_prompt_masking_and_grading.py
echo "==> Setup complete!"

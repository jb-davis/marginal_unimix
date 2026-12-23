# syntax=docker/dockerfile:1
# Built on the official vLLM OpenAI image (pre-baked CUDA, PyTorch, vLLM, FlashAttention).
# Pin a specific tag if desired, e.g.:
#   docker build --build-arg BASE_IMAGE=vllm/vllm-openai:v0.10.2 -t <user>/marginal-unmix:latest .
ARG BASE_IMAGE=vllm/vllm-openai:latest
FROM ${BASE_IMAGE}

# Optional: set --build-arg INSTALL_FLASH_ATTN=1 to also install standalone flash-attn
# for HF transformers `attn_implementation="flash_attention_2"` (otherwise SFT automatically
# uses PyTorch's built-in FlashAttention-2 SDPA kernel when flash_attn is absent).
ARG INSTALL_FLASH_ATTN=0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_TF=0 \
    USE_TORCH=1 \
    TRANSFORMERS_NO_TF=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    NCCL_ASYNC_ERROR_HANDLING=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

# Lightweight CLI utilities useful on Vast.ai / rented GPU pods
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        tmux \
        rsync \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/marginal_unmix

# Pin base image's ABI-matched CUDA/vLLM/transformers packages before installing extra deps
RUN python3 - <<'PY' > /tmp/base-constraints.txt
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

RUN set -eux; \
    if command -v uv >/dev/null 2>&1; then \
        PIP_CMD="uv pip install --system --no-cache"; \
    else \
        PIP_CMD="python3 -m pip install --no-cache-dir"; \
    fi; \
    ${PIP_CMD} -c /tmp/base-constraints.txt \
        "accelerate>=1.0.0" \
        "datasets>=3.0.0" \
        "math-verify>=0.7.0" \
        "scikit-learn>=1.3.0" \
        "safetensors>=0.4.3" \
        "tqdm>=4.66.0" \
        "hf-transfer>=0.1.8" \
        "pytest>=8.0.0" \
        "setuptools>=68.0" \
        "wheel"; \
    if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then \
        python3 -c "import flash_attn" 2>/dev/null || \
        MAX_JOBS=4 ${PIP_CMD} --no-build-isolation -c /tmp/base-constraints.txt "flash-attn>=2.7.0"; \
    fi; \
    rm -f /tmp/base-constraints.txt

# Copy repository and install package editable without modifying pinned base deps
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests

RUN set -eux; \
    if command -v uv >/dev/null 2>&1; then \
        uv pip install --system --no-cache --no-deps --no-build-isolation -e .; \
    else \
        python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e .; \
    fi; \
    chmod +x scripts/*.sh; \
    python3 -c "import transformers, vllm; from transformers import Qwen3ForCausalLM; ver = tuple(int(x) for x in transformers.__version__.split('.')[:2]); assert ver >= (4, 51), transformers.__version__"

# CRITICAL: Clear vllm/vllm-openai's default `vllm serve` ENTRYPOINT so Vast.ai / SSH /
# batch commands run normally instead of trying to launch an API server.
ENTRYPOINT []
CMD ["/bin/bash"]

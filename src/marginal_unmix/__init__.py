"""marginal-unmix: White-box marginal un-mixing for K=0 reasoning problems."""

import os

# Keep transformers strictly on PyTorch (avoids slow/unneeded TensorFlow imports)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
# Required on Linux when launching vLLM after HF CUDA inference in the same process (Stage 02)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

__version__ = "0.1.0"

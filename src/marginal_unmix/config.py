"""Central configuration constants and seed utilities for marginal-unmix."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch

DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
THINKING_4B_MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"

DATASET_DAPO = "open-r1/DAPO-Math-17k-Processed"
DATASET_AIME25 = "math-ai/aime25"
DATASET_BEYOND_AIME = "ByteDance-Seed/BeyondAIME"

STANDARD_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

HINT_SUFFIX_PREFIX = (
    "\n\n[Internal verification target — derive from scratch step by step "
    "without referencing this target: \\boxed{"
)
HINT_SUFFIX_POSTFIX = "}]"

W0_GRID: tuple[float, ...] = (
    1e-1,
    3e-2,
    1e-2,
    3e-3,
    1e-3,
    3e-4,
    1e-4,
    1e-5,
)

HANDOFF_W: float = 0.995
LOG_ODDS_CLAMP: float = 40.0
BISECTION_ITERS: int = 24
BISECTION_BRACKET: float = 40.0

ARMS: tuple[str, ...] = (
    "naive_priv",
    "uncalibrated_bayes",
    "marginal_unmix",
)


@dataclass(frozen=True)
class SmokeTestDefaults:
    pool_size: int = 16
    mine_n: int = 4
    mine_max_tokens: int = 1024
    holdout_size: int = 4
    train_cap: int = 12
    gen_g: int = 4
    gen_max_tokens: int = 1024
    sft_max_steps: int = 2
    sft_max_length: int = 2048
    sft_global_batch_size: int = 2
    eval_n: int = 2
    eval_max_tokens: int = 1024
    eval_limit: int = 4


SMOKE = SmokeTestDefaults()


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

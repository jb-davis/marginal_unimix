"""Prompt formatting, hint parity, special-token-safe decoding, and Qwen3 <think> alignment."""

from __future__ import annotations

import re
from typing import Any, Sequence

from marginal_unmix.config import (
    HINT_SUFFIX_POSTFIX,
    HINT_SUFFIX_PREFIX,
    STANDARD_INSTRUCTION,
)

_PROMPT_THINK_RE = re.compile(r"<think>\s*$")
_LEADING_THINK_RE = re.compile(r"^\s*<think>\n?")
_DUP_THINK_RE = re.compile(r"^\s*<think>\s*<think>\n?")
_THINK_TAGS = frozenset({"<think>", "</think>"})


def build_hint_suffix(answer: str) -> str:
    """Return the exact user-turn suffix shared by true_prompt and wrong_prompt."""
    return f"{HINT_SUFFIX_PREFIX}{answer}{HINT_SUFFIX_POSTFIX}"


def build_user_message(problem: str, hint_answer: str | None = None) -> str:
    """Construct the user turn with standard instruction and optional answer hint."""
    base = problem.strip()
    if STANDARD_INSTRUCTION not in base:
        base = f"{base}\n\n{STANDARD_INSTRUCTION}"
    if hint_answer is not None:
        base = f"{base}{build_hint_suffix(str(hint_answer))}"
    return base


def format_chat_prompt(
    tokenizer: Any,
    problem: str,
    hint_answer: str | None = None,
    enable_thinking: bool = True,
) -> str:
    """Apply tokenizer chat template with thinking enabled when supported."""
    messages = [{"role": "user", "content": build_user_message(problem, hint_answer)}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def prompt_ends_with_think(formatted_prompt: str) -> bool:
    """Detect whether apply_chat_template already opens `<think>` at prompt end."""
    return bool(_PROMPT_THINK_RE.search(formatted_prompt))


def collect_control_special_tokens(tokenizer: Any) -> list[str]:
    """Collect special control tokens (EOS/BOS/PAD/chat delimiters) excluding `<think>`/`</think>`."""
    tokens: set[str] = {"<|im_end|>", "<|endoftext|>", "<|im_start|>"}
    for attr in ("eos_token", "pad_token", "bos_token"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, str) and val and val not in _THINK_TAGS:
            tokens.add(val)
    for tok in getattr(tokenizer, "all_special_tokens", None) or []:
        if isinstance(tok, str) and tok and tok not in _THINK_TAGS:
            tokens.add(tok)
    # Sort longest-first so multi-char markers strip cleanly
    return sorted(tokens, key=len, reverse=True)


def strip_non_think_special_tokens(text: str, tokenizer: Any) -> str:
    """Strip control special tokens (e.g. `<|im_end|>`, `<|endoftext|>`) while keeping `<think>`/`</think>`."""
    out = text
    for tok in collect_control_special_tokens(tokenizer):
        if tok in out:
            out = out.replace(tok, "")
    return out


def decode_completion_preserving_think(
    tokenizer: Any,
    token_ids: Sequence[int],
    eos_token_ids: Sequence[int] | None = None,
) -> str:
    """Decode completion token IDs preserving `<think>`/`</think>` even if marked special.

    Trims at the first EOS token ID (if present) and removes non-think control
    special tokens so `<|im_end|>`/`<|endoftext|>` never leak into saved traces.
    """
    ids = [int(t) for t in token_ids]
    eos_set: set[int] = set()
    if eos_token_ids is not None:
        eos_set.update(int(x) for x in eos_token_ids if x is not None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos_set.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple)):
        eos_set.update(int(x) for x in tok_eos if x is not None)

    pad_id = getattr(tokenizer, "pad_token_id", None)
    # Cut at first EOS
    for idx, tid in enumerate(ids):
        if tid in eos_set:
            ids = ids[:idx]
            break
    # Trim trailing pad IDs
    if isinstance(pad_id, int):
        while ids and ids[-1] == pad_id:
            ids.pop()

    raw = tokenizer.decode(ids, skip_special_tokens=False)
    return strip_non_think_special_tokens(raw, tokenizer)


def canonicalize_assistant_trace(
    raw_completion: str,
    prompt_opens_think: bool,
) -> str:
    """Convert raw model completion into a canonical full assistant target.

    Guarantees that if the prompt already ended with `<think>\\n`, the saved
    full assistant target includes the opening `<think>\\n` exactly once with no
    leading whitespace drift before `<think>`.
    """
    text = raw_completion
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        text = stripped
    elif prompt_opens_think:
        text = "<think>\n" + text

    if _DUP_THINK_RE.match(text):
        text = _DUP_THINK_RE.sub("<think>\n", text, count=1)
    return text


def has_valid_single_think_block(trace: str) -> bool:
    """Return True iff trace contains exactly one properly ordered `<think>...</think>`."""
    if trace.count("<think>") != 1 or trace.count("</think>") != 1:
        return False
    return trace.index("<think>") < trace.index("</think>")


def align_trace_to_prompt(blind_prompt: str, canonical_trace: str) -> str:
    """Align a canonical full assistant trace to `blind_prompt` for SFT tokenization."""
    if prompt_ends_with_think(blind_prompt):
        if _LEADING_THINK_RE.match(canonical_trace):
            return _LEADING_THINK_RE.sub("", canonical_trace, count=1)
    return canonical_trace


def build_forced_boxed_continuation_prompt(
    blind_prompt: str,
    truncated_completion: str,
) -> str:
    """Build Stage 01 fallback prompt when all blind rollouts lack a boxed answer."""
    if "</think>" in truncated_completion:
        suffix = "\nTherefore, the final answer is \\boxed{"
    else:
        suffix = "\n</think>\nTherefore, the final answer is \\boxed{"
    return blind_prompt + truncated_completion + suffix

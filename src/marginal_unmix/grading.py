"""Answer extraction, integer normalization, math-verify grading, and mode finding."""

from __future__ import annotations

import re
import sys
from collections import Counter
from typing import Any, Sequence

_PLAIN_INT_RE = re.compile(r"^[+-]?\d+$")
_COMMA_INT_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+$")
_DECIMAL_ZERO_RE = re.compile(r"^([+-]?\d+)\.0+$")
_TEXT_WRAP_RE = re.compile(r"^\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{(.*)\}$", re.DOTALL)
_MAX_INT_DIGITS = 200  # Reject degenerate repetition strings safely below Python's 4300-digit limit


def _canonicalize_digit_string(digits_with_sign: str) -> str | None:
    """Normalize an optional-sign digit string without hitting Python's 4300-digit int() limit."""
    s = digits_with_sign.strip()
    sign = ""
    if s.startswith("+"):
        s = s[1:]
    elif s.startswith("-"):
        sign = "-"
        s = s[1:]
    if not s or not s.isdigit() or len(s) > _MAX_INT_DIGITS:
        return None
    s = s.lstrip("0") or "0"
    if s == "0":
        return "0"
    return f"{sign}{s}"


def _unwrap_single_boxed(s: str) -> str | None:
    """If `s` is strictly one single `\\boxed{...}` spanning the full string, return inner content."""
    if not (s.startswith("\\boxed{") and s.endswith("}")):
        return None
    depth = 0
    for i in range(len("\\boxed"), len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                # Must close at the very last character (reject `\boxed{1} + \boxed{2}`)
                if i == len(s) - 1:
                    return s[len("\\boxed{") : i].strip()
                return None
    return None


def parse_clean_integer(value: Any) -> str | None:
    """Strictly parse a ground-truth answer as a canonical integer string.

    Accepts exact integers, properly formatted thousands-separated integers
    (e.g. `"1,024"`), or exact `.0` decimals. Rejects comma/space-separated
    lists (`"1, 2"`, `"1 2"`), multi-boxed expressions, fractions, and >200-digit
    degenerate repetition strings.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        s_int = str(value)
        if len(s_int.lstrip("-")) > _MAX_INT_DIGITS:
            return None
        return s_int
    if isinstance(value, float):
        if value.is_integer():
            return _canonicalize_digit_string(str(int(value)))
        return None

    s = str(value).strip()
    if not s:
        return None
    if s.startswith("$") and s.endswith("$") and len(s) >= 2 and s.count("$") == 2:
        s = s[1:-1].strip()
    unwrapped = _unwrap_single_boxed(s)
    if unwrapped is not None:
        s = unwrapped
    m_txt = _TEXT_WRAP_RE.match(s)
    if m_txt:
        s = m_txt.group(1).strip()

    if _PLAIN_INT_RE.match(s):
        return _canonicalize_digit_string(s)
    if _COMMA_INT_RE.match(s):
        return _canonicalize_digit_string(s.replace(",", ""))

    m_dec = _DECIMAL_ZERO_RE.match(s)
    if m_dec:
        return _canonicalize_digit_string(m_dec.group(1))

    return None


def extract_post_think(response_text: str) -> tuple[str, bool]:
    """Return `(text_after_closing_think, closed_think)`.

    Strictly requires a closing `</think>` tag so truncated reasoning traces
    without a final post-think answer are marked `closed_think=False`.
    """
    marker = "</think>"
    idx = response_text.rfind(marker)
    if idx == -1:
        return "", False
    return response_text[idx + len(marker) :], True


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last brace-balanced `\\boxed{...}` in `text`.

    Resilient to earlier unclosed `\\boxed{` prefixes: if a match reaches EOF
    without balancing braces, scanning resumes immediately after that opening `{`
    so any subsequent valid `\\boxed{...}` is still recovered.
    """
    if not text:
        return None
    last_content: str | None = None
    best_start = -1
    for token in ("\\boxed", "\\fbox"):
        pos = 0
        while True:
            idx = text.find(token, pos)
            if idx == -1:
                break
            after = idx + len(token)
            while after < len(text) and text[after].isspace():
                after += 1
            if after < len(text) and text[after] == "{":
                depth = 0
                i = after
                closed = False
                while i < len(text):
                    ch = text[i]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            closed = True
                            if idx >= best_start:
                                best_start = idx
                                last_content = text[after + 1 : i]
                            break
                    i += 1
                pos = (i + 1) if closed else (after + 1)
            else:
                pos = after
    return last_content


def normalize_boxed_integer(raw_boxed: str | None) -> str | None:
    """Normalize a boxed answer string into a canonical integer if possible."""
    if raw_boxed is None:
        return None
    s = raw_boxed.strip()
    if not s:
        return None
    s = s.rstrip(". ")
    for _ in range(3):
        m = _TEXT_WRAP_RE.match(s)
        if not m:
            break
        s = m.group(1).strip()
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("$", "").strip()
    while s.startswith("{") and s.endswith("}") and len(s) > 2:
        s = s[1:-1].strip()
    return parse_clean_integer(s)


def _verify_with_math_verify(pred_raw: str, gold_answer: str) -> bool:
    """Verify mathematical equivalence using `math-verify` if installed."""
    try:
        from math_verify import parse, verify
    except Exception:
        return False

    timeout = None if sys.platform == "win32" else 5
    try:
        gold_parsed = parse(f"${gold_answer}$", parsing_timeout=timeout)
        pred_candidate = pred_raw.strip()
        if not pred_candidate:
            return False
        pred_parsed = parse(
            f"\\boxed{{{pred_candidate}}}", parsing_timeout=timeout
        )
        if not pred_parsed:
            pred_parsed = parse(f"${pred_candidate}$", parsing_timeout=timeout)
        if not gold_parsed or not pred_parsed:
            return False
        return bool(verify(gold_parsed, pred_parsed, timeout_seconds=timeout))
    except Exception:
        return False


def verify_answer(extracted_raw: str | None, gold_answer: str) -> bool:
    """Check whether `extracted_raw` matches `gold_answer` via int check + math-verify."""
    if extracted_raw is None or not extracted_raw.strip():
        return False
    gold_norm = parse_clean_integer(gold_answer)
    pred_norm = normalize_boxed_integer(extracted_raw)
    if gold_norm is not None and pred_norm is not None:
        # Both are exact canonical integers: exact equality is necessary & sufficient
        return pred_norm == gold_norm
    if _verify_with_math_verify(extracted_raw, gold_norm or str(gold_answer).strip()):
        return True
    return False


def grade_response(
    response_text: str,
    gold_answer: str,
) -> dict[str, Any]:
    """Grade a single model rollout strictly after `</think>`."""
    post_think, closed_think = extract_post_think(response_text)
    if not closed_think:
        return {
            "correct": False,
            "closed_think": False,
            "boxed_raw": None,
            "normalized_answer": None,
        }

    boxed_raw = extract_last_boxed(post_think)
    norm_ans = normalize_boxed_integer(boxed_raw)
    correct = verify_answer(boxed_raw, gold_answer)
    return {
        "correct": bool(correct),
        "closed_think": True,
        "boxed_raw": boxed_raw,
        "normalized_answer": norm_ans,
    }


def extract_forced_boxed_answer(continuation_text: str) -> str | None:
    """Extract brace-balanced answer emitted right after `...\\boxed{` in Stage 01 fallback."""
    if not continuation_text:
        return None
    # Brace-balanced scan starting at depth=1 (for the prompt's opening `\boxed{`)
    depth = 1
    end_idx = -1
    for i, ch in enumerate(continuation_text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i
                break
    snippet = continuation_text[:end_idx] if end_idx != -1 else continuation_text
    snippet = snippet.strip()
    if not snippet:
        return None
    norm = normalize_boxed_integer(snippet)
    if norm is not None:
        return norm
    # Preserve symbolic LaTeX expression (e.g. `\frac{84}{2}`) so verify_answer can check it
    if "\\" in snippet:
        return snippet[:64].strip() or None
    m = re.search(r"[+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+", snippet)
    if m:
        parsed = parse_clean_integer(m.group(0))
        if parsed is not None:
            return parsed
    return snippet[:32].strip() or None


def extract_modal_wrong_answer(
    graded_rollouts: Sequence[dict[str, Any]],
    gold_answer: str,
) -> tuple[str | None, dict[str, int]]:
    """Extract empirical wrong-answer histogram and modal wrong answer `a_hat`."""
    gold_norm = parse_clean_integer(gold_answer) or str(gold_answer).strip()
    counts: Counter[str] = Counter()
    for g in graded_rollouts:
        if g.get("correct"):
            continue
        cand = g.get("normalized_answer")
        if cand is None:
            raw = g.get("boxed_raw")
            if raw is not None and raw.strip():
                cand = raw.strip()
        if not cand:
            continue
        if cand == gold_norm or verify_answer(cand, gold_norm):
            continue
        counts[cand] += 1

    if not counts:
        return None, {}

    modal_answer = min(counts.keys(), key=lambda k: (-counts[k], k))
    return modal_answer, dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

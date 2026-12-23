"""Dataset loading, clean-integer filtering, and n-gram TF-IDF decontamination."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from marginal_unmix.grading import parse_clean_integer

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_NOISE_RE = re.compile(r"[^\w\s]")


def normalize_problem_text(text: str) -> str:
    """Normalize math problem text for exact-match and n-gram decontamination."""
    s = text.lower().strip()
    s = _WHITESPACE_RE.sub(" ", s)
    return s


def normalize_for_exact_match(text: str) -> str:
    s = normalize_problem_text(text)
    s = _PUNCT_NOISE_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def extract_problem_and_answer(row: dict[str, Any]) -> tuple[str | None, Any]:
    """Extract `(problem_text, raw_answer)` across common HF math dataset schemas."""
    problem: str | None = None
    for key in ("prompt", "problem", "question", "input", "Problem", "Question"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            problem = val.strip()
            break
        if isinstance(val, list) and val:
            user_parts = [
                m.get("content", "")
                for m in val
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            joined = "\n".join(p.strip() for p in user_parts if p and p.strip())
            if joined:
                problem = joined
                break

    # Prefer dedicated final-answer keys over `solution` (which may hold prose)
    answer: Any = None
    for key in ("answer", "Answer", "final_answer", "ground_truth", "target"):
        val = row.get(key)
        if val is not None and (not isinstance(val, str) or val.strip()):
            answer = val
            break
    if answer is None and isinstance(row.get("reward_model"), dict):
        rm_gt = row["reward_model"].get("ground_truth")
        if rm_gt is not None and (not isinstance(rm_gt, str) or rm_gt.strip()):
            answer = rm_gt
    if answer is None:
        sol = row.get("solution")
        if sol is not None and (not isinstance(sol, str) or sol.strip()):
            answer = sol

    return problem, answer


def strip_dapo_prompt_wrappers(problem: str) -> str:
    """Remove boilerplate DAPO instruction wrapper if present so prompts are uniform."""
    text = problem.strip()
    prefix = (
        "Solve the following math problem step by step. The last line of your "
        "response should be of the form Answer: $Answer (without quotes) where "
        "$Answer is the answer to the problem.\n\n"
    )
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    suffix = '\n\nRemember to put your answer on its own line after "Answer:".'
    if text.endswith(suffix):
        text = text[: -len(suffix)].strip()
    return text


def filter_clean_integer_records(
    rows: Sequence[dict[str, Any]],
    source_name: str,
    strip_dapo_wrapper: bool = False,
) -> list[dict[str, Any]]:
    """Filter raw HF rows to valid problem text + strictly clean integer answers."""
    out: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    for idx, row in enumerate(rows):
        problem, raw_ans = extract_problem_and_answer(row)
        if not problem:
            continue
        if strip_dapo_wrapper:
            problem = strip_dapo_prompt_wrappers(problem)
        clean_int = parse_clean_integer(raw_ans)
        if clean_int is None:
            continue
        norm_key = normalize_for_exact_match(problem)
        if not norm_key or norm_key in seen_exact:
            continue
        seen_exact.add(norm_key)
        out.append(
            {
                "source": source_name,
                "source_idx": int(idx),
                "problem": problem,
                "answer": clean_int,
            }
        )
    return out


def decontaminate_candidates(
    candidates: Sequence[dict[str, Any]],
    eval_problems: Sequence[str],
    cosine_threshold: float = 0.50,
    ngram_range: tuple[int, int] = (4, 4),
    batch_size: int = 2048,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop candidates matching eval problems via exact match or char 4-gram TF-IDF cosine."""
    if not candidates or not eval_problems:
        return list(candidates), {
            "total_candidates": len(candidates),
            "dropped_exact": 0,
            "dropped_tfidf": 0,
            "kept": len(candidates),
        }

    eval_exact = {normalize_for_exact_match(p) for p in eval_problems if p and p.strip()}
    eval_norm = [normalize_problem_text(p) for p in eval_problems if p and p.strip()]

    after_exact: list[dict[str, Any]] = []
    dropped_exact = 0
    for rec in candidates:
        if normalize_for_exact_match(rec["problem"]) in eval_exact:
            dropped_exact += 1
        else:
            after_exact.append(rec)

    if not after_exact or not eval_norm:
        return after_exact, {
            "total_candidates": len(candidates),
            "dropped_exact": dropped_exact,
            "dropped_tfidf": 0,
            "kept": len(after_exact),
        }

    # Single fit_transform pass over eval + candidates (avoids duplicate tokenization)
    cand_norm = [normalize_problem_text(rec["problem"]) for rec in after_exact]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        norm="l2",
        sublinear_tf=False,
        dtype=np.float32,
    )
    all_mat = vectorizer.fit_transform(eval_norm + cand_norm)
    n_eval = len(eval_norm)
    eval_mat_t = all_mat[:n_eval].T.tocsr()
    cand_mat_all = all_mat[n_eval:]

    kept: list[dict[str, Any]] = []
    dropped_tfidf = 0
    for start in range(0, len(after_exact), batch_size):
        end = min(start + batch_size, len(after_exact))
        sims = cand_mat_all[start:end] @ eval_mat_t
        max_sims = np.asarray(sims.max(axis=1).toarray()).ravel()
        for local_i, sim in enumerate(max_sims):
            if float(sim) >= cosine_threshold:
                dropped_tfidf += 1
            else:
                kept.append(after_exact[start + local_i])

    stats = {
        "total_candidates": len(candidates),
        "dropped_exact": dropped_exact,
        "dropped_tfidf": dropped_tfidf,
        "kept": len(kept),
    }
    return kept, stats

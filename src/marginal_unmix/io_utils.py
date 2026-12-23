"""Deterministic JSONL I/O, resume helpers, and GPU/vLLM memory cleanup."""

from __future__ import annotations

import gc
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

logger = logging.getLogger(__name__)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL records, tolerating a truncated final line after an abrupt crash."""
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError:
            if idx == len(lines) - 1:
                logger.warning(
                    "Ignoring truncated trailing JSONL line %d in %s (likely mid-write crash).",
                    idx + 1,
                    p,
                )
                break
            raise
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    """Atomically write records to a deterministic UTF-8 JSONL file."""
    p = ensure_parent(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return p


def sanitize_jsonl_tail(path: str | Path) -> None:
    """Truncate any malformed/incomplete trailing line on disk before appending.

    Prevents a prior mid-write crash (leaving a partial line without `\\n`)
    from concatenating onto newly appended records on resume.
    """
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return

    raw = p.read_bytes()
    # Find the start of the last non-empty line
    trimmed = raw.rstrip(b"\r\n")
    if not trimmed:
        return
    last_nl = trimmed.rfind(b"\n")
    tail_start = 0 if last_nl == -1 else (last_nl + 1)
    tail_bytes = trimmed[tail_start:]

    tail_valid = False
    try:
        json.loads(tail_bytes.decode("utf-8"))
        tail_valid = True
    except Exception:
        tail_valid = False

    if not tail_valid:
        logger.warning(
            "Truncating malformed trailing JSONL line in %s at byte %d before append.",
            p,
            tail_start,
        )
        with p.open("r+b") as f:
            f.truncate(tail_start)
            f.flush()
            os.fsync(f.fileno())
    elif not raw.endswith(b"\n"):
        with p.open("ab") as f:
            f.write(b"\n")
            f.flush()
            os.fsync(f.fileno())


def append_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> Path:
    """Append records to a JSONL file (sanitizing any crashed tail first) and flush."""
    p = ensure_parent(path)
    sanitize_jsonl_tail(p)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


def write_json(path: str | Path, payload: Any) -> Path:
    p = ensure_parent(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return p


def load_existing_keys(path: str | Path, key: str = "problem_id") -> set[str]:
    records = read_jsonl(path)
    return {str(r[key]) for r in records if key in r}


def shutdown_vllm_engine(llm: Any) -> None:
    """Explicitly shut down vLLM V0 or V1 engine workers before dropping references."""
    if llm is None:
        return
    engine = getattr(llm, "llm_engine", None)
    if engine is not None:
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            try:
                engine_core.shutdown()
            except Exception:
                pass
        model_executor = getattr(engine, "model_executor", None)
        if model_executor is not None and hasattr(model_executor, "shutdown"):
            try:
                model_executor.shutdown()
            except Exception:
                pass
    if hasattr(llm, "shutdown"):
        try:
            llm.shutdown()
        except Exception:
            pass


def cleanup_gpu_memory(llm: Any = None) -> None:
    """Release vLLM/HF distributed state and reclaim CUDA memory between stages.

    Note: Callers holding a reference to `llm` should call
    `shutdown_vllm_engine(llm); del llm` *before* calling `cleanup_gpu_memory()`
    so `gc.collect()` and `torch.cuda.empty_cache()` run after refcount hits 0.
    """
    if llm is not None:
        shutdown_vllm_engine(llm)
        del llm

    try:
        from vllm.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()

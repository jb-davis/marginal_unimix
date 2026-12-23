"""End-to-end integration test running Stages 01-04 CLI scripts on a tiny local Qwen3 model."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from marginal_unmix.io_utils import read_jsonl, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]

QWEN3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}"
    "{% endif %}"
)


def _create_tiny_qwen3_repo(model_dir: Path) -> None:
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "[UNK]": 5,
        "user": 6,
        "assistant": 7,
        "Find": 8,
        "x": 9,
        "Please": 10,
        "reason": 11,
        "step": 12,
        "by": 13,
        "and": 14,
        "put": 15,
        "your": 16,
        "final": 17,
        "answer": 18,
        "within": 19,
        "\\boxed{}": 20,
        "\\boxed{42}": 21,
        "42": 22,
        "13": 23,
        "wait": 24,
        "alternatively": 25,
        "Therefore,": 26,
        "the": 27,
        "is": 28,
        "\\boxed{": 29,
        "}": 30,
    }
    for i in range(len(vocab), 128):
        vocab[f"tok_{i}"] = i

    backend_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend_tok.pre_tokenizer = Whitespace()

    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend_tok,
        unk_token="[UNK]",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        chat_template=QWEN3_CHAT_TEMPLATE,
    )

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        pad_token_id=vocab["<|endoftext|>"],
        eos_token_id=vocab["<|im_end|>"],
    )
    model = Qwen3ForCausalLM(cfg)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    tok.save_pretrained(model_dir)


def _run_script(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script_name), *extra_args]
    res = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Script {script_name} failed (code={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def test_end_to_end_smoke_pipeline_stages_01_to_04(tmp_path: Path) -> None:
    model_dir = tmp_path / "tiny_qwen3"
    artifacts_dir = tmp_path / "artifacts"
    results_dir = tmp_path / "results"
    _create_tiny_qwen3_repo(model_dir)

    pool_records = [
        {
            "problem_id": f"dapo_{i:05d}",
            "source": "dapo_math_17k",
            "source_idx": i,
            "problem": f"Find x if x = {40 + i}.",
            "answer": str(40 + i),
        }
        for i in range(16)
    ]
    aime_records = [
        {
            "problem_id": f"aime25_{i:04d}",
            "source": "aime25",
            "source_idx": i,
            "problem": f"Find x if x = {100 + i}.",
            "answer": str(100 + i),
        }
        for i in range(4)
    ]
    beyond_records = [
        {
            "problem_id": f"beyond_aime_{i:04d}",
            "source": "beyond_aime",
            "source_idx": i,
            "problem": f"Find x if x = {200 + i}.",
            "answer": str(200 + i),
        }
        for i in range(4)
    ]
    write_jsonl(artifacts_dir / "pool_3k.jsonl", pool_records)
    write_jsonl(artifacts_dir / "eval_aime25.jsonl", aime_records)
    write_jsonl(artifacts_dir / "eval_beyond_aime.jsonl", beyond_records)

    # Stage 01: Blind mining
    _run_script(
        "01_mine_blind.py",
        [
            "--smoke-test",
            "--model",
            str(model_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--backend",
            "hf",
            "--max-tokens",
            "16",
            "--hf-batch-size",
            "8",
        ],
    )
    holdout = read_jsonl(artifacts_dir / "eval_holdout_k0.jsonl")
    train_k0 = read_jsonl(artifacts_dir / "train_k0.jsonl")
    assert len(holdout) > 0 and len(train_k0) > 0
    assert set(r["problem_id"] for r in holdout).isdisjoint(
        set(r["problem_id"] for r in train_k0)
    )
    for rec in train_k0:
        assert rec["modal_wrong_answer"] is not None
        assert str(rec["modal_wrong_answer"]) != str(rec["answer"])

    write_jsonl(artifacts_dir / "train_k0.jsonl", train_k0[:2])

    # Stage 02: All 3 experimental arms
    _run_script(
        "02_generate_traces.py",
        [
            "--model",
            str(model_dir),
            "--arm",
            "all",
            "--artifacts-dir",
            str(artifacts_dir),
            "--num-rollouts",
            "4",
            "--max-tokens",
            "16",
            "--max-guided-tokens",
            "8",
            "--handoff-w",
            "0.5",
            "--hf-prompt-batch-size",
            "1",
            "--backend",
            "hf",
        ],
    )
    for arm in ("naive_priv", "uncalibrated_bayes", "marginal_unmix"):
        assert (artifacts_dir / "traces" / f"{arm}_all.jsonl").exists()
        assert (artifacts_dir / "traces" / f"{arm}_selected.jsonl").exists()
        diag = json.loads(
            (artifacts_dir / "traces" / f"{arm}_diagnostics.json").read_text(encoding="utf-8")
        )
        assert diag["arm"] == arm
        assert diag["num_problems"] == 2

    # Stage 03: Blind SFT (--smoke-test runs 2 optimizer steps)
    _run_script(
        "03_train_sft.py",
        [
            "--smoke-test",
            "--model",
            str(model_dir),
            "--arm",
            "marginal_unmix",
            "--artifacts-dir",
            str(artifacts_dir),
            "--lr",
            "1e-5",
            "--attn-implementation",
            "eager",
        ],
    )
    ckpt_dir = artifacts_dir / "checkpoints" / "marginal_unmix_lr1e-5"
    assert (ckpt_dir / "config.json").exists()
    train_metrics = json.loads((ckpt_dir / "train_metrics.json").read_text(encoding="utf-8"))
    assert train_metrics["completed_steps"] == 2

    # Stage 04: fp32->bf16 checkpoint merge + benchmark evaluation
    _run_script(
        "04_merge_and_eval.py",
        [
            "--base-model",
            str(model_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--results-dir",
            str(results_dir),
            "--lambdas",
            "0.5",
            "1.0",
            "--num-attempts",
            "2",
            "--max-tokens",
            "16",
            "--backend",
            "hf",
        ],
    )

    assert (results_dir / "summary.md").exists()
    assert (results_dir / "metrics.csv").exists()
    with (results_dir / "metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    assert {r["benchmark"] for r in rows} == {"eval_holdout_k0", "beyond_aime", "aime25"}

    # Verify SFT actually mutated weights and linear merge is bit-exact in bf16
    merged_half = artifacts_dir / "merged" / "marginal_unmix_lr1e-5_lam0p50"
    assert (merged_half / ".merge_complete").exists()
    m0 = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    m1 = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.float32)
    mh = AutoModelForCausalLM.from_pretrained(merged_half, torch_dtype=torch.bfloat16)

    mutated = any(
        not torch.equal(m0.state_dict()[k], m1.state_dict()[k])
        for k in m0.state_dict()
        if m0.state_dict()[k].is_floating_point()
    )
    assert mutated, "SFT checkpoint weights did not change from base checkpoint!"

    for k in m0.state_dict():
        if m0.state_dict()[k].is_floating_point():
            expected = (0.5 * m0.state_dict()[k] + 0.5 * m1.state_dict()[k]).to(torch.bfloat16)
            assert torch.equal(mh.state_dict()[k], expected)

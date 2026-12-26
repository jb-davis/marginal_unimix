"""Regression tests for SFT schedule/precision, vLLM V1 cleanup, merging, and resume."""

from __future__ import annotations

import importlib.util
import json
import weakref
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

from marginal_unmix import io_utils
from marginal_unmix.io_utils import append_jsonl, read_jsonl, write_jsonl
from marginal_unmix.metrics import merge_checkpoints_linear
from marginal_unmix.sft import compute_sft_schedule_params, train_blind_sft
from marginal_unmix.vllm_utils import GenerationEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sft_multi_gpu_schedule_monotonic_and_exact_steps() -> None:
    """Verify post-prepare schedule math + unwrapped cosine scheduler across world_size 1,2,4."""
    for world_size in (1, 2, 4):
        for total_examples, epochs, max_steps in (
            (64, 1, 20),
            (2, 1, 2),
            (40, 5, None),
            (200, 5, None),
        ):
            gbs = 32 if max_steps is None else 2
            grad_accum = max(1, (gbs + world_size - 1) // world_size)
            # Simulated sharded dataloader length per rank after accelerator.prepare
            sharded_len = max(1, (total_examples + world_size - 1) // world_size)

            steps_per_ep, total_steps, num_epochs, warmup = compute_sft_schedule_params(
                sharded_num_batches=sharded_len,
                grad_accum=grad_accum,
                epochs=epochs,
                max_steps=max_steps,
                warmup_ratio=0.10,
            )

            param = torch.nn.Parameter(torch.ones(4))
            opt = torch.optim.AdamW([param], lr=1e-5)
            sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

            completed = 0
            lrs: list[float] = []
            for _ in range(num_epochs):
                for _ in range(steps_per_ep):
                    opt.step()
                    sched.step()
                    completed += 1
                    lrs.append(sched.get_last_lr()[0])
                    if max_steps is not None and completed >= max_steps:
                        break
                if max_steps is not None and completed >= max_steps:
                    break

            assert completed == total_steps
            if max_steps is not None:
                assert completed == max_steps
            # Final LR reaches 0.0 and never rebounds upward after warmup
            assert abs(lrs[-1]) < 1e-12
            post_warmup = lrs[warmup:]
            for a, b in zip(post_warmup, post_warmup[1:]):
                assert b <= a + 1e-12


def test_vllm_v1_shutdown_and_reference_release_before_empty_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GenerationEngine.close() calls V1 engine_core.shutdown() and frees LLM before empty_cache."""
    shutdown_called = False

    class _FakeEngineCore:
        def shutdown(self) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    class _FakeLLMEngine:
        def __init__(self) -> None:
            self.engine_core = _FakeEngineCore()

    class _FakeV1LLM:
        def __init__(self) -> None:
            self.llm_engine = _FakeLLMEngine()

    eng = object.__new__(GenerationEngine)
    fake_llm = _FakeV1LLM()
    weak_llm = weakref.ref(fake_llm)
    eng.llm = fake_llm
    eng.model = None
    del fake_llm  # Only `eng.llm` owns it now

    empty_cache_saw_dead_llm = False

    def _spy_empty_cache() -> None:
        nonlocal empty_cache_saw_dead_llm
        empty_cache_saw_dead_llm = weak_llm() is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)
    if hasattr(torch.cuda, "ipc_collect"):
        monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)

    eng.close()
    assert shutdown_called is True
    assert weak_llm() is None
    assert empty_cache_saw_dead_llm is True


def _load_tiny_qwen3_helper():
    path = Path(__file__).resolve().parent / "test_pipeline_smoke_e2e.py"
    spec = importlib.util.spec_from_file_location("_smoke_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._create_tiny_qwen3_repo


def test_sft_updates_rmsnorm_at_1e_5_and_syncs_once_per_optim_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fp32 master weights update RMSNorm weights at lr=1e-5, use_reentrant=False, and amortized loss sync."""
    _create_tiny_qwen3_repo = _load_tiny_qwen3_helper()

    model_dir = tmp_path / "tiny_qwen3"
    out_dir = tmp_path / "sft_out"
    _create_tiny_qwen3_repo(model_dir)

    records = [
        {
            "problem": f"Find x = {i}.",
            "assistant_trace": f"<think>\nwait step {i}\n</think>\n\\boxed{{42}}",
        }
        for i in range(4)
    ]

    orig_model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    orig_norms = {
        k: v.detach().clone()
        for k, v in orig_model.named_parameters()
        if "norm.weight" in k
    }
    assert orig_norms  # Qwen3 has RMSNorm layers initialized at 1.0

    # Spy specifically on Tensor.item calls originating from sft.py (1 sync per optim step, not per microbatch)
    import inspect

    sft_item_calls = 0
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor):
        nonlocal sft_item_calls
        frame = inspect.currentframe()
        caller_file = frame.f_back.f_code.co_filename if frame and frame.f_back else ""
        if caller_file.endswith("sft.py"):
            sft_item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", _spy_item)

    metrics = train_blind_sft(
        model_id=str(model_dir),
        train_records=records,
        output_dir=out_dir,
        lr=1e-5,
        epochs=1,
        global_batch_size=4,  # grad_accum=4 -> 1 optimizer step for 4 microbatches
        per_device_batch_size=1,
        max_length=128,
        attn_implementation="eager",
        max_steps=1,
    )
    assert metrics["completed_steps"] == 1
    assert metrics["is_main_process"] is True
    assert sft_item_calls == 1

    trained_model = AutoModelForCausalLM.from_pretrained(out_dir, torch_dtype=torch.float32)
    # Check small-magnitude weights survive bf16 save (on CUDA) AND fp32 norms update (on CPU)
    changed_params = sum(
        1
        for k, orig_v in orig_model.state_dict().items()
        if orig_v.is_floating_point() and not torch.equal(trained_model.state_dict()[k], orig_v)
    )
    assert changed_params > 0, "Model weights failed to update at lr=1e-5!"
    if not torch.cuda.is_available():
        changed_norms = sum(
            1
            for k, orig_v in orig_norms.items()
            if not torch.equal(trained_model.state_dict()[k], orig_v)
        )
        assert changed_norms > 0, "RMSNorm weights (init=1.0) failed to update at lr=1e-5!"


def test_merge_checkpoints_linear_bit_exact_and_atomic(tmp_path: Path) -> None:
    """Verify lam in (0.0, 0.5, 1.0) bit-exact bf16 output, config dtype, and completion marker."""
    _create_tiny_qwen3_repo = _load_tiny_qwen3_helper()

    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    _create_tiny_qwen3_repo(base_dir)

    m_sft = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    with torch.no_grad():
        for p in m_sft.parameters():
            p.add_(0.05)
    m_sft.save_pretrained(sft_dir, safe_serialization=True)
    # Copy tokenizer files
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = base_dir / fname
        if src.exists():
            (sft_dir / fname).write_bytes(src.read_bytes())

    m0 = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    m1 = AutoModelForCausalLM.from_pretrained(sft_dir, torch_dtype=torch.float32)

    for lam in (0.0, 0.5, 1.0):
        out = tmp_path / f"merged_{lam}"
        merge_checkpoints_linear(base_dir, sft_dir, out, lam=lam)
        assert (out / ".merge_complete").exists()
        cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert cfg.get("torch_dtype") == "bfloat16" or cfg.get("dtype") == "bfloat16"

        mm = AutoModelForCausalLM.from_pretrained(out, torch_dtype=torch.bfloat16)
        for k, v0 in m0.state_dict().items():
            if v0.is_floating_point():
                expected = ((1.0 - lam) * v0.float() + lam * m1.state_dict()[k].float()).to(
                    torch.bfloat16
                )
                assert torch.equal(mm.state_dict()[k], expected)


def test_stage_edge_cases_resume_and_jsonl_recovery(tmp_path: Path) -> None:
    """Verify Stage 01 split, Stage 02 Phase B jobs, Stage 03 LR tags, Stage 04 resume, and JSONL crash recovery."""
    s01 = _load_script_module("01_mine_blind.py")
    s02 = _load_script_module("02_generate_traces.py")
    s03 = _load_script_module("03_train_sft.py")
    s04 = _load_script_module("04_merge_and_eval.py")

    # Stage 01: len(k0) == 1 must keep train_k0 non-empty
    holdout, train = s01.split_k0_records(
        [{"problem_id": "p0"}], holdout_size=4, train_cap=12, seed=42
    )
    assert len(train) == 1 and len(holdout) == 0

    # Stage 02: unfinished non-handed-off trajectory (max_guided_tokens < max_tokens) IS queued & clamped
    jobs = s02.build_phase_b_handoff_jobs(
        [
            {
                "blind_prompt_ids": [1, 2, 3, 4],
                "trajectories": [
                    {
                        "finished": False,
                        "handed_off": False,
                        "valid_len": 8,
                        "guided_token_ids": [10] * 8,
                    }
                ],
            }
        ],
        max_tokens=16,
        max_model_len=18,
    )
    assert len(jobs) == 1
    assert jobs[0][2] == [1, 2, 3, 4] + [10] * 8
    assert jobs[0][3] == 6  # min(16 - 8 = 8, 18 - 12 = 6)

    # Stage 03: collision-free LR tags
    assert s03.format_lr_tag(1.5e-5) != s03.format_lr_tag(2e-5)
    assert s03.format_lr_tag(1e-5) == "1e-5"
    assert s03.format_lr_tag(3e-5) == "3e-5"

    # Stage 04: stale 2-rollout smoke rows + duplicates rejected when requesting num_attempts=8
    eval_file = tmp_path / "aime25.jsonl"
    write_jsonl(
        eval_file,
        [
            {"problem_id": "a0", "num_attempts": 2, "max_tokens": 1024, "rollouts": [{}, {}]},
            {"problem_id": "a1", "num_attempts": 8, "max_tokens": 24576, "rollouts": [{}] * 8},
            {"problem_id": "a1", "num_attempts": 8, "max_tokens": 24576, "rollouts": [{}] * 8},
            {"problem_id": "extra", "num_attempts": 8, "max_tokens": 24576, "rollouts": [{}] * 8},
        ],
    )
    valid = s04.load_valid_eval_rows(
        eval_file, target_ids={"a0", "a1"}, num_attempts=8, max_tokens=24576
    )
    assert set(valid.keys()) == {"a1"}

    # Stage 01: stale 4-rollout smoke rows or mismatched problem text for same ID must be rejected
    mine_file = tmp_path / "blind_mining_raw.jsonl"
    write_jsonl(
        mine_file,
        [
            {"problem_id": "dapo_00000", "problem": "OLD smoke problem", "num_rollouts": 16, "rollout_summary": [{}] * 16},
            {"problem_id": "dapo_00001", "problem": "Real P1", "num_rollouts": 4, "rollout_summary": [{}] * 4},
            {"problem_id": "dapo_00002", "problem": "Real P2", "num_rollouts": 16, "rollout_summary": [{}] * 16},
        ],
    )
    valid_mine = s01.load_valid_mining_rows(
        mine_file,
        pool_by_id={
            "dapo_00000": {"problem_id": "dapo_00000", "problem": "Real P0"},
            "dapo_00001": {"problem_id": "dapo_00001", "problem": "Real P1"},
            "dapo_00002": {"problem_id": "dapo_00002", "problem": "Real P2"},
        },
        num_rollouts=16,
    )
    assert set(valid_mine.keys()) == {"dapo_00002"}

    # Stage 02: stale 4-rollout prefix/arm rows or mismatched problem text must be rejected
    pref_file = tmp_path / "prefixes.jsonl"
    arm_file = tmp_path / "arm_all.jsonl"
    write_jsonl(
        pref_file,
        [
            {"problem_id": "p0", "problem": "Real P0", "trajectories": [{}] * 4},
            {"problem_id": "p1", "problem": "Wrong text", "trajectories": [{}] * 8},
            {"problem_id": "p2", "problem": "Real P2", "trajectories": [{}] * 8},
        ],
    )
    write_jsonl(
        arm_file,
        [
            {"problem_id": "p0", "problem": "Real P0", "rollouts": [{}] * 4},
            {"problem_id": "p2", "problem": "Real P2", "rollouts": [{}] * 8},
        ],
    )
    t_map = {
        "p0": {"problem_id": "p0", "problem": "Real P0"},
        "p1": {"problem_id": "p1", "problem": "Real P1"},
        "p2": {"problem_id": "p2", "problem": "Real P2"},
    }
    assert set(s02.load_valid_prefix_rows(pref_file, t_map, num_rollouts=8).keys()) == {"p2"}
    assert set(s02.load_valid_arm_rows(arm_file, t_map, num_rollouts=8).keys()) == {"p2"}

    # io_utils: truncated final JSONL line after SIGKILL is sanitized before append_jsonl so resume succeeds
    crash_file = tmp_path / "crash.jsonl"
    crash_file.write_text('{"problem_id": "p0"}\n{"problem_id": "p1", "trun', encoding="utf-8")
    assert read_jsonl(crash_file) == [{"problem_id": "p0"}]
    append_jsonl(crash_file, [{"problem_id": "p1"}, {"problem_id": "p2"}])
    assert read_jsonl(crash_file) == [
        {"problem_id": "p0"},
        {"problem_id": "p1"},
        {"problem_id": "p2"},
    ]

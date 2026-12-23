"""Blind SFT dataset construction, Qwen3 <think> label masking, and distributed training loop."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from marginal_unmix.prompts import align_trace_to_prompt, format_chat_prompt

logger = logging.getLogger(__name__)


def compute_sft_schedule_params(
    sharded_num_batches: int,
    grad_accum: int,
    epochs: int,
    max_steps: int | None,
    warmup_ratio: float,
) -> tuple[int, int, int, int]:
    """Compute `(steps_per_epoch, total_optim_steps, num_loop_epochs, warmup_steps)`
    from the post-`accelerator.prepare` per-rank dataloader length."""
    steps_per_epoch = max(1, math.ceil(max(1, sharded_num_batches) / max(1, grad_accum)))
    total_optim_steps = (
        int(max_steps) if max_steps is not None else max(1, steps_per_epoch * epochs)
    )
    num_loop_epochs = (
        epochs
        if max_steps is None
        else max(epochs, math.ceil(total_optim_steps / steps_per_epoch))
    )
    warmup_steps = max(0, int(round(total_optim_steps * warmup_ratio)))
    return steps_per_epoch, total_optim_steps, num_loop_epochs, warmup_steps


def build_sft_token_tensors(
    tokenizer: Any,
    problem: str,
    canonical_trace: str,
    max_length: int = 18432,
    enable_thinking: bool = True,
) -> dict[str, list[int]]:
    """Format blind prompt + assistant trace and mask prompt tokens with `-100`.

    Guarantees:
    - All answer hints are stripped (strictly uses blind chat prompt `x`).
    - Handles both `Qwen3-1.7B` (prompt ends before `<think>`) and
      `Qwen3-4B-Thinking-2507` (prompt ends with `<think>\\n`) without
      duplicating `<think>` tags.
    - `labels[i] == -100` for every prompt token (`0 <= i < prompt_len`), and
      `labels[i] == input_ids[i]` strictly on assistant response tokens.
    """
    blind_prompt = format_chat_prompt(
        tokenizer,
        problem=problem,
        hint_answer=None,
        enable_thinking=enable_thinking,
    )
    aligned_trace = align_trace_to_prompt(blind_prompt, canonical_trace)

    prompt_ids = tokenizer.encode(blind_prompt, add_special_tokens=False)
    assistant_ids = tokenizer.encode(aligned_trace, add_special_tokens=False)

    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is not None and (not assistant_ids or assistant_ids[-1] != eos_id):
        assistant_ids = assistant_ids + [int(eos_id)]

    input_ids = prompt_ids + assistant_ids
    labels = ([-100] * len(prompt_ids)) + list(assistant_ids)

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_len": min(len(prompt_ids), max_length),
    }


class BlindSFTDataset(Dataset):
    """Unpacked blind SFT dataset (no cross-example packing)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 18432,
        enable_thinking: bool = True,
    ) -> None:
        self.examples: list[dict[str, list[int]]] = []
        truncated = 0
        for rec in records:
            item = build_sft_token_tensors(
                tokenizer=tokenizer,
                problem=rec["problem"],
                canonical_trace=rec["assistant_trace"],
                max_length=max_length,
                enable_thinking=enable_thinking,
            )
            if len(item["input_ids"]) >= max_length:
                truncated += 1
            if any(lbl != -100 for lbl in item["labels"]):
                self.examples.append(item)
        if truncated > 0:
            logger.warning(
                "%d / %d SFT examples reached max_length=%d",
                truncated,
                len(records),
                max_length,
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]


@dataclass
class BlindSFTCollator:
    """Right-pad variable-length examples with `labels = -100` on pad positions."""

    pad_token_id: int

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def resolve_attn_implementation(requested: str) -> str | None:
    if requested == "auto":
        if torch.cuda.is_available():
            try:
                import flash_attn  # noqa: F401

                return "flash_attention_2"
            except Exception:
                return "sdpa"
        return "sdpa"
    if requested == "flash_attention_2":
        if not torch.cuda.is_available():
            logger.warning(
                "flash_attention_2 requested without CUDA; falling back to sdpa."
            )
            return "sdpa"
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except Exception:
            logger.warning(
                "flash_attn package unavailable; falling back to sdpa."
            )
            return "sdpa"
    return requested


def train_blind_sft(
    model_id: str,
    train_records: Sequence[dict[str, Any]],
    output_dir: str | Path,
    lr: float = 1e-5,
    epochs: int = 5,
    global_batch_size: int = 32,
    per_device_batch_size: int = 1,
    max_length: int = 18432,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.10,
    max_grad_norm: float = 1.0,
    attn_implementation: str = "flash_attention_2",
    seed: int = 42,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run full-parameter bf16 mixed-precision blind SFT via `accelerate`.

    Key invariants:
    - Master weights stay in `fp32` while `Accelerator(mixed_precision="bf16")`
      runs bf16 autocast compute, preventing bf16 ULP weight-freeze at `lr=1e-5`.
    - Final checkpoint is saved cleanly in `bfloat16` safetensors.
    - Schedule step counts and loop epochs are computed *after* `accelerator.prepare`
      on the sharded dataloader, and `scheduler.step()` is called directly (not
      wrapped in `AcceleratedScheduler`) strictly under `accelerator.sync_gradients`
      so 1 optimizer step == 1 LR step across any `world_size`.
    """
    if not train_records:
        raise ValueError("train_records is empty; cannot run blind SFT.")

    use_bf16 = torch.cuda.is_available()
    accelerator = Accelerator(mixed_precision="bf16" if use_bf16 else "no")
    world_size = max(1, accelerator.num_processes)
    denom = max(1, per_device_batch_size * world_size)
    grad_accum = max(1, math.ceil(global_batch_size / denom))
    accelerator.gradient_accumulation_steps = grad_accum

    torch.manual_seed(seed + accelerator.process_index)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = BlindSFTDataset(
        records=train_records,
        tokenizer=tokenizer,
        max_length=max_length,
        enable_thinking=True,
    )
    if len(dataset) == 0:
        raise ValueError("All SFT examples had zero trainable assistant tokens.")

    collator = BlindSFTCollator(pad_token_id=int(tokenizer.pad_token_id))
    dataloader = DataLoader(
        dataset,
        batch_size=per_device_batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=False,
    )

    attn_impl = resolve_attn_implementation(attn_implementation)
    # Keep fp32 master weights for lossless AdamW updates at lr=1e-5 under bf16 autocast
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.float32,
        "trust_remote_code": True,
    }
    if attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    param_groups = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    # Prepare model, optimizer, dataloader FIRST so `len(dataloader)` reflects DDP sharding
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    _, total_optim_steps, num_loop_epochs, warmup_steps = compute_sft_schedule_params(
        sharded_num_batches=len(dataloader),
        grad_accum=grad_accum,
        epochs=epochs,
        max_steps=max_steps,
        warmup_ratio=warmup_ratio,
    )

    # Keep scheduler unwrapped so 1 synced optimizer step == exactly 1 LR step across all ranks
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    model.train()
    completed_steps = 0
    loss_history: list[float] = []
    running_loss_gpu: torch.Tensor | None = None
    micro_in_step = 0

    for epoch in range(num_loop_epochs):
        for batch in dataloader:
            with accelerator.accumulate(model):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss
                loss_det = loss.detach().float()
                running_loss_gpu = (
                    loss_det if running_loss_gpu is None else (running_loss_gpu + loss_det)
                )
                micro_in_step += 1

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                scheduler.step()
                completed_steps += 1
                mean_local = running_loss_gpu / max(1, micro_in_step)
                mean_global = accelerator.reduce(mean_local, reduction="mean")
                avg_step_loss = float(mean_global.item())
                loss_history.append(avg_step_loss)
                if accelerator.is_main_process:
                    logger.info(
                        "epoch=%d step=%d/%d loss=%.4f lr=%.2e",
                        epoch + 1,
                        completed_steps,
                        total_optim_steps,
                        avg_step_loss,
                        scheduler.get_last_lr()[0],
                    )
                running_loss_gpu = None
                micro_in_step = 0
                if max_steps is not None and completed_steps >= max_steps:
                    break
        if max_steps is not None and completed_steps >= max_steps:
            break

    accelerator.wait_for_everyone()
    out_path = Path(output_dir)
    if accelerator.is_main_process:
        out_path.mkdir(parents=True, exist_ok=True)
        # Clear stale shard files when overwriting an existing checkpoint directory
        for stale in list(out_path.glob("*.safetensors")) + [
            out_path / "model.safetensors.index.json",
            out_path / "pytorch_model.bin",
            out_path / "pytorch_model.bin.index.json",
        ]:
            if stale.exists():
                stale.unlink()
        unwrapped = accelerator.unwrap_model(model)
        if use_bf16:
            unwrapped = unwrapped.to(torch.bfloat16)
            unwrapped.config.torch_dtype = torch.bfloat16
        unwrapped.save_pretrained(
            out_path,
            is_main_process=True,
            save_function=accelerator.save,
            safe_serialization=True,
        )
        tokenizer.save_pretrained(out_path)

    accelerator.wait_for_everyone()
    return {
        "is_main_process": bool(accelerator.is_main_process),
        "num_examples": len(dataset),
        "completed_steps": completed_steps,
        "total_optim_steps": total_optim_steps,
        "grad_accum": grad_accum,
        "world_size": world_size,
        "effective_global_batch_size": per_device_batch_size * world_size * grad_accum,
        "final_loss": loss_history[-1] if loss_history else None,
        "loss_history": loss_history,
        "output_dir": str(out_path),
    }

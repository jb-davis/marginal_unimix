"""vLLM generation engine (with exact TokensPrompt handoff) + HF fallback for local dev."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from marginal_unmix.io_utils import cleanup_gpu_memory, shutdown_vllm_engine
from marginal_unmix.prompts import (
    decode_completion_preserving_think,
    strip_non_think_special_tokens,
)

logger = logging.getLogger(__name__)


def is_vllm_available() -> bool:
    try:
        import vllm  # noqa: F401

        return True
    except Exception:
        return False


def collect_eos_token_ids(tokenizer: Any, model: Any = None) -> list[int]:
    """Collect all EOS token IDs across tokenizer, generation_config, and model config."""
    ids: list[int] = []
    sources: list[Any] = [getattr(tokenizer, "eos_token_id", None)]
    if model is not None:
        sources.append(getattr(getattr(model, "generation_config", None), "eos_token_id", None))
        sources.append(getattr(getattr(model, "config", None), "eos_token_id", None))
    for candidate in sources:
        if isinstance(candidate, int):
            ids.append(candidate)
        elif isinstance(candidate, (list, tuple)):
            ids.extend(int(x) for x in candidate if x is not None)
    seen: set[int] = set()
    uniq: list[int] = []
    for x in ids:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


@dataclass
class GeneratedSample:
    text: str
    token_ids: list[int]
    finish_reason: str | None = None


class GenerationEngine:
    """Unified high-throughput text & exact token-ID generator.

    Defaults to `vllm` (`LLM` + `TokensPrompt(prompt_token_ids=...)`). Preserves
    `<think>` / `</think>` tokens even when a tokenizer marks them special, while
    stripping chat/EOS control tokens (`<|im_end|>`, `<|endoftext|>`).
    """

    def __init__(
        self,
        model_id: str,
        backend: str = "auto",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
        max_num_seqs: int = 64,
        dtype: str = "bfloat16",
        seed: int = 42,
        hf_batch_size: int = 4,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.hf_batch_size = hf_batch_size
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs

        if backend == "auto":
            self.backend = "vllm" if is_vllm_available() else "hf"
        else:
            self.backend = backend

        if self.backend == "vllm" and not is_vllm_available():
            raise RuntimeError(
                "Requested backend='vllm' but vllm is not installed in this environment."
            )

        self.llm: Any = None
        self.model: Any = None
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.backend == "vllm":
            from vllm import LLM

            kwargs: dict[str, Any] = {
                "model": model_id,
                "tensor_parallel_size": tensor_parallel_size,
                "gpu_memory_utilization": gpu_memory_utilization,
                "max_num_seqs": max_num_seqs,
                "disable_log_stats": False,
                "dtype": dtype,
                "trust_remote_code": True,
                "seed": seed,
            }
            if max_model_len is not None:
                kwargs["max_model_len"] = max_model_len
            logger.info("Initializing vLLM engine for %s", model_id)
            self.llm = LLM(**kwargs)
        else:
            logger.warning(
                "Using Hugging Face generation backend for %s (vLLM unavailable or --backend hf selected).",
                model_id,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch_dtype = (
                torch.bfloat16
                if (dtype == "bfloat16" and device.type == "cuda")
                else torch.float32
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
            ).to(device)
            self.model.eval()
            self.tokenizer.padding_side = "left"

        self.eos_token_ids = collect_eos_token_ids(self.tokenizer, self.model)

    def generate_text(
        self,
        prompts: Sequence[str],
        n: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 16384,
        seed: int | None = None,
    ) -> list[list[GeneratedSample]]:
        """Generate `n` completions per pre-formatted chat prompt."""
        if not prompts:
            return []
        if temperature == 0.0 and n > 1:
            raise ValueError("Cannot sample n > 1 distinct rollouts with temperature=0.0.")

        # Pre-tokenize with add_special_tokens=False so vLLM and HF have identical prompt IDs
        prompt_ids_list = [
            self.tokenizer.encode(p, add_special_tokens=False) for p in prompts
        ]

        if self.backend == "vllm":
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            token_prompts = [
                TokensPrompt(prompt_token_ids=[int(t) for t in ids])
                for ids in prompt_ids_list
            ]
            sp = SamplingParams(
                n=n,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max(1, int(max_tokens)),
                seed=self.seed if seed is None else seed,
                skip_special_tokens=False,
            )
            outputs = self.llm.generate(token_prompts, sp)
            results: list[list[GeneratedSample]] = []
            for req_out in outputs:
                samples = [
                    GeneratedSample(
                        text=strip_non_think_special_tokens(o.text, self.tokenizer),
                        token_ids=list(o.token_ids),
                        finish_reason=getattr(o, "finish_reason", None),
                    )
                    for o in req_out.outputs
                ]
                results.append(samples)
            return results

        return self._generate_hf_token_ids(
            prompt_token_ids_list=prompt_ids_list,
            max_tokens_list=[max_tokens] * len(prompt_ids_list),
            n=n,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )

    def generate_from_token_ids(
        self,
        prompt_token_ids_list: Sequence[Sequence[int]],
        max_tokens_list: Sequence[int],
        temperature: float = 1.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> list[GeneratedSample]:
        """Generate 1 continuation per exact `prompt_token_ids` with per-item `max_tokens`.

        Used for Stage 02 fast vLLM suffix handoff via `TokensPrompt(prompt_token_ids=...)`
        without ever decoding and re-tokenizing mid-stream.
        """
        if not prompt_token_ids_list:
            return []
        if len(prompt_token_ids_list) != len(max_tokens_list):
            raise ValueError("prompt_token_ids_list and max_tokens_list length mismatch.")

        if self.backend == "vllm":
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt

            token_prompts = [
                TokensPrompt(prompt_token_ids=[int(t) for t in ids])
                for ids in prompt_token_ids_list
            ]
            sampling_params = [
                SamplingParams(
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max(1, int(mt)),
                    seed=(self.seed if seed is None else seed) + idx,
                    skip_special_tokens=False,
                )
                for idx, mt in enumerate(max_tokens_list)
            ]
            outputs = self.llm.generate(token_prompts, sampling_params)
            return [
                GeneratedSample(
                    text=strip_non_think_special_tokens(
                        req_out.outputs[0].text, self.tokenizer
                    ),
                    token_ids=list(req_out.outputs[0].token_ids),
                    finish_reason=getattr(req_out.outputs[0], "finish_reason", None),
                )
                for req_out in outputs
            ]

        nested = self._generate_hf_token_ids(
            prompt_token_ids_list=prompt_token_ids_list,
            max_tokens_list=max_tokens_list,
            n=1,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        return [samples[0] for samples in nested]

    @torch.inference_mode()
    def _generate_hf_token_ids(
        self,
        prompt_token_ids_list: Sequence[Sequence[int]],
        max_tokens_list: Sequence[int],
        n: int,
        temperature: float,
        top_p: float,
        seed: int | None,
    ) -> list[list[GeneratedSample]]:
        device = next(self.model.parameters()).device
        pad_id = int(self.tokenizer.pad_token_id)
        eos_list = self.eos_token_ids or (
            [int(self.tokenizer.eos_token_id)]
            if isinstance(self.tokenizer.eos_token_id, int)
            else []
        )
        eos_set = set(eos_list)
        do_sample = temperature > 0.0

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        results: list[list[GeneratedSample]] = []
        bs = max(1, self.hf_batch_size)
        for start in range(0, len(prompt_token_ids_list), bs):
            batch_ids = prompt_token_ids_list[start : start + bs]
            batch_max_tokens = max_tokens_list[start : start + bs]
            max_new = max(1, int(max(batch_max_tokens)))
            max_len = max(len(x) for x in batch_ids)

            input_ids = torch.full(
                (len(batch_ids), max_len), pad_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (len(batch_ids), max_len), dtype=torch.long, device=device
            )
            for i, seq in enumerate(batch_ids):
                input_ids[i, max_len - len(seq) :] = torch.tensor(
                    seq, dtype=torch.long, device=device
                )
                attention_mask[i, max_len - len(seq) :] = 1

            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new,
                "do_sample": do_sample,
                "num_return_sequences": n,
                "pad_token_id": pad_id,
                "eos_token_id": eos_list if len(eos_list) > 1 else (eos_list[0] if eos_list else None),
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                # Disable model generation_config.top_k (e.g. Qwen3 top_k=20) to match vLLM
                gen_kwargs["top_k"] = 0

            out_ids = self.model.generate(**gen_kwargs)
            for i in range(len(batch_ids)):
                per_item_limit = max(1, int(batch_max_tokens[i]))
                item_samples: list[GeneratedSample] = []
                for j in range(n):
                    row = out_ids[i * n + j, max_len:].tolist()[:per_item_limit]
                    finish_reason = "length"
                    for pos, tid in enumerate(row):
                        if tid in eos_set:
                            row = row[: pos + 1]
                            finish_reason = "stop"
                            break
                    while row and row[-1] == pad_id and pad_id not in eos_set:
                        row.pop()
                    text = decode_completion_preserving_think(
                        self.tokenizer, row, eos_token_ids=eos_list
                    )
                    item_samples.append(
                        GeneratedSample(
                            text=text,
                            token_ids=row,
                            finish_reason=finish_reason,
                        )
                    )
                results.append(item_samples)
        return results

    def close(self) -> None:
        # Shut down engine and drop ALL strong references BEFORE cleanup_gpu_memory()
        if self.llm is not None:
            shutdown_vllm_engine(self.llm)
            self.llm = None
        if self.model is not None:
            self.model = None
        cleanup_gpu_memory()

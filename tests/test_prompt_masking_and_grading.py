"""Unit tests for Qwen3 <think> masking, special-token decoding, grading, and decontamination."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from marginal_unmix import grading as grading_mod
from marginal_unmix.decontam import (
    decontaminate_candidates,
    filter_clean_integer_records,
)
from marginal_unmix.grading import (
    extract_forced_boxed_answer,
    extract_last_boxed,
    extract_modal_wrong_answer,
    grade_response,
    parse_clean_integer,
    verify_answer,
)
from marginal_unmix.metrics import pass_at_k
from marginal_unmix.prompts import (
    align_trace_to_prompt,
    build_forced_boxed_continuation_prompt,
    build_hint_suffix,
    canonicalize_assistant_trace,
    decode_completion_preserving_think,
    format_chat_prompt,
    has_valid_single_think_block,
    prompt_ends_with_think,
)
from marginal_unmix.sft import BlindSFTCollator, BlindSFTDataset, build_sft_token_tensors


@dataclass
class MockQwen3Tokenizer:
    """Minimal deterministic tokenizer mimicking Qwen3-1.7B vs Qwen3-4B-Thinking-2507."""

    opens_think_in_prompt: bool
    eos_token_id: int = 151645
    pad_token_id: int = 151643

    def __post_init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<think>": 151667,
            "</think>": 151668,
            "\n": 198,
        }
        self._next_id = 1000

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        assert not tokenize
        user_content = messages[0]["content"]
        prompt = f"<|im_start|>user\n{user_content}<|im_end|>\n"
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n"
            if enable_thinking and self.opens_think_in_prompt:
                prompt += "<think>\n"
        return prompt

    def _token_id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = self._next_id
            self._next_id += 1
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        specials = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "\n")
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._token_id(matched))
                i += len(matched)
            else:
                j = i + 1
                while (
                    j < len(text)
                    and not any(text.startswith(sp, j) for sp in specials)
                    and not text[j].isspace()
                ):
                    j += 1
                ids.append(self._token_id(text[i:j]))
                i = j
        return ids


def test_qwen3_1_7b_prompt_label_boundary_masking() -> None:
    """Qwen3-1.7B style: prompt ends at `<|im_start|>assistant\\n`, trace starts with `<think>\\n`."""
    tok = MockQwen3Tokenizer(opens_think_in_prompt=False)
    problem = "Compute 6 * 7."
    raw_completion = "<think>\n6 times 7 equals 42.\n</think>\n\nThe answer is \\boxed{42}."

    blind_prompt = format_chat_prompt(tok, problem, hint_answer=None, enable_thinking=True)
    assert not prompt_ends_with_think(blind_prompt)
    assert "Internal verification target" not in blind_prompt

    canon = canonicalize_assistant_trace(raw_completion, prompt_opens_think=False)
    assert has_valid_single_think_block(canon)

    item = build_sft_token_tensors(tok, problem, canon, max_length=1024, enable_thinking=True)
    prompt_ids = tok.encode(blind_prompt, add_special_tokens=False)
    p_len = len(prompt_ids)

    assert item["prompt_len"] == p_len
    assert item["input_ids"][:p_len] == prompt_ids
    assert all(lbl == -100 for lbl in item["labels"][:p_len])
    assert item["input_ids"][p_len] == tok._vocab["<think>"]
    assert item["labels"][p_len] == tok._vocab["<think>"]
    assert item["labels"][p_len:] == item["input_ids"][p_len:]
    assert item["input_ids"][-1] == tok.eos_token_id


def test_qwen3_4b_thinking_prompt_label_boundary_masking_and_whitespace() -> None:
    """Qwen3-4B-Thinking-2507 style: prompt already ends with `<think>\\n`, zero duplicate `<think>`."""
    tok = MockQwen3Tokenizer(opens_think_in_prompt=True)
    problem = "Compute 6 * 7."
    raw_completion = "6 times 7 equals 42.\n</think>\n\nThe answer is \\boxed{42}."

    blind_prompt = format_chat_prompt(tok, problem, hint_answer=None, enable_thinking=True)
    assert prompt_ends_with_think(blind_prompt)

    canon = canonicalize_assistant_trace(raw_completion, prompt_opens_think=True)
    assert canon.startswith("<think>\n")
    assert has_valid_single_think_block(canon)

    aligned = align_trace_to_prompt(blind_prompt, canon)
    full_text = blind_prompt + aligned
    assert full_text.count("<think>") == 1
    assert full_text.count("</think>") == 1

    # Leading whitespace before `<think>` must ALSO align cleanly with zero duplicate `<think>`
    ws_canon = canonicalize_assistant_trace(
        "\n  <think>\nReasoning.\n</think>\n\\boxed{42}", prompt_opens_think=True
    )
    ws_full = blind_prompt + align_trace_to_prompt(blind_prompt, ws_canon)
    assert ws_full.count("<think>") == 1
    assert ws_full.count("</think>") == 1

    item = build_sft_token_tensors(tok, problem, canon, max_length=1024, enable_thinking=True)
    prompt_ids = tok.encode(blind_prompt, add_special_tokens=False)
    p_len = len(prompt_ids)

    assert item["prompt_len"] == p_len
    assert all(lbl == -100 for lbl in item["labels"][:p_len])
    assert tok._vocab["<think>"] not in item["input_ids"][p_len:]
    assert tok._vocab["</think>"] in item["input_ids"][p_len:]
    assert item["labels"][p_len:] == item["input_ids"][p_len:]
    assert item["input_ids"][-1] == tok.eos_token_id


def test_decode_completion_preserving_think_when_marked_special() -> None:
    """Even if `<think>`/`</think>` are registered as special tokens, decode preserves them."""
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "[UNK]": 5,
        "Reasoning": 6,
        "\\boxed{42}": 7,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    )

    ids = [3, 6, 4, 7, 2, 0]
    decoded = decode_completion_preserving_think(tok, ids, eos_token_ids=[2, 0])
    assert "<think>" in decoded and "</think>" in decoded
    assert "<|im_end|>" not in decoded and "<|endoftext|>" not in decoded
    assert has_valid_single_think_block(decoded)
    g = grade_response(decoded, "42")
    assert g["closed_think"] is True
    assert g["correct"] is True


def test_collator_and_dataset_truncation() -> None:
    tok = MockQwen3Tokenizer(opens_think_in_prompt=False)
    ex1 = build_sft_token_tensors(tok, "Short?", "<think>\nok\n</think>\n\\boxed{1}")
    ex2 = build_sft_token_tensors(
        tok,
        "A much longer problem statement with extra tokens?",
        "<think>\nlong reasoning trace here\n</think>\nTherefore \\boxed{2}.",
    )
    collator = BlindSFTCollator(pad_token_id=tok.pad_token_id)
    batch = collator([ex1, ex2])

    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    pad_positions = batch["attention_mask"] == 0
    assert pad_positions.any()
    assert (batch["labels"][pad_positions] == -100).all()

    # Examples whose prompt alone exceeds max_length have zero trainable labels and must be dropped
    ds = BlindSFTDataset(
        records=[{"problem": "A " * 50, "assistant_trace": "<think>x</think>\\boxed{1}"}],
        tokenizer=tok,
        max_length=10,
    )
    assert len(ds) == 0


def test_hint_prompt_parity_and_forced_continuation() -> None:
    tok = MockQwen3Tokenizer(opens_think_in_prompt=False)
    p_true = format_chat_prompt(tok, "Find x.", hint_answer="42")
    p_wrong = format_chat_prompt(tok, "Find x.", hint_answer="13")
    assert build_hint_suffix("42") in p_true
    assert build_hint_suffix("13") in p_wrong
    assert p_true.replace("\\boxed{42}", "\\boxed{13}") == p_wrong

    # Forced continuation must not duplicate </think> if already closed
    c_open = build_forced_boxed_continuation_prompt("PROMPT", "<think>\npartial")
    c_closed = build_forced_boxed_continuation_prompt("PROMPT", "<think>\nok\n</think>\nno box")
    assert c_open.count("</think>") == 1
    assert c_closed.count("</think>") == 1


def test_grading_edge_cases_and_decontam(monkeypatch: pytest.MonkeyPatch) -> None:
    # Clean integer parsing (rejects comma/space lists, multi-box, >200-digit spam)
    assert parse_clean_integer(" 1,024 ") == "1024"
    assert parse_clean_integer("1,234,567") == "1234567"
    assert parse_clean_integer("-007") == "-7"
    assert parse_clean_integer("3.14") is None
    assert parse_clean_integer("1/2") is None
    assert parse_clean_integer("1, 2") is None
    assert parse_clean_integer("1 2") is None
    assert parse_clean_integer("\\boxed{1} + \\boxed{2}") is None
    assert parse_clean_integer("1" * 5000) is None

    # Comma-list boxed answer must NOT grade equal to concatenated integer
    assert grade_response("<think>x</think>\\boxed{1, 2}", "12")["correct"] is False
    # Huge 5000-digit repetition must not crash
    assert grade_response(f"<think>x</think>\\boxed{{{'1' * 5000}}}", "42")["correct"] is False

    # Unclosed earlier \boxed{ must NOT swallow a later valid \boxed{42}
    assert extract_last_boxed("Draft \\boxed{10 + 20 ... Final: \\boxed{42}.") == "42"

    # Truncated without </think> must be incorrect & closed_think=False
    g_trunc = grade_response("<think>\nStill thinking... \\boxed{42}", "42")
    assert g_trunc["closed_think"] is False
    assert g_trunc["correct"] is False

    # Post-think grading with nested fraction equal to integer 42
    g_ok = grade_response("<think>\nReasoning.\n</think>\nFinal: \\boxed{\\frac{84}{2}}", "42")
    assert g_ok["closed_think"] is True
    assert g_ok["correct"] is True

    # Brace-balanced forced continuation extraction preserves nested \frac{84}{2}
    assert extract_forced_boxed_answer("256}.\nDone") == "256"
    assert extract_forced_boxed_answer("\\frac{84}{2}}.") == "\\frac{84}{2}"
    assert verify_answer(extract_forced_boxed_answer("\\frac{84}{2}}."), "42") is True

    # Two distinct clean integers must short-circuit without calling SymPy / math_verify
    def _forbid_math_verify(*args, **kwargs):
        raise AssertionError("math_verify should not be called for two distinct clean integers!")

    monkeypatch.setattr(grading_mod, "_verify_with_math_verify", _forbid_math_verify)
    assert verify_answer("17", "42") is False

    # Modal wrong answer extraction
    rollouts = [
        grade_response("<think>a</think>\\boxed{17}", "42"),
        grade_response("<think>b</think>\\boxed{19}", "42"),
        grade_response("<think>c</think>\\boxed{17}", "42"),
        grade_response("<think>d", "42"),
    ]
    modal, hist = extract_modal_wrong_answer(rollouts, "42")
    assert modal == "17"
    assert hist == {"17": 2, "19": 1}

    # Decontam schema extraction prefers `answer` over prose `solution`
    filtered = filter_clean_integer_records(
        [
            {"problem": "Compute 2+2.", "solution": "Step 1: 2+2=4.", "answer": "4"},
            {"problem": "Compute 3+3.", "solution": "6"},
            {"problem": "Compute 4+4.", "solution": "Prose", "reward_model": {"ground_truth": "8"}},
        ],
        source_name="test",
    )
    assert [r["answer"] for r in filtered] == ["4", "6", "8"]

    # Decontamination exact + 4-gram TF-IDF cosine >= 0.50
    eval_probs = ["Find the sum of all positive integers n such that n^2 + 3n + 1 is prime."]
    cands = [
        {"problem": "Find the sum of all positive integers n such that n^2 + 3n + 1 is prime.", "answer": "5"},
        {"problem": "Find the sum of all positive integers m such that m^2 + 3m + 1 is prime.", "answer": "5"},
        {"problem": "How many distinct triangles can be formed from the vertices of a regular decagon?", "answer": "120"},
    ]
    kept, stats = decontaminate_candidates(cands, eval_probs, cosine_threshold=0.50)
    assert stats["dropped_exact"] == 1
    assert stats["dropped_tfidf"] == 1
    assert len(kept) == 1
    assert "decagon" in kept[0]["problem"]

    # Unbiased pass@k
    assert abs(pass_at_k(8, 0, 8) - 0.0) < 1e-12
    assert abs(pass_at_k(8, 1, 8) - 1.0) < 1e-12
    assert abs(pass_at_k(16, 1, 8) - 0.5) < 1e-12

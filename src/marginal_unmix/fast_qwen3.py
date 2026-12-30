"""High-throughput CUDA-graphed FlashInfer PagedAttention 3-stream Qwen3 decoder.

Loads standard Hugging Face `Qwen3ForCausalLM` weights (e.g. `Qwen/Qwen3-1.7B`,
`Qwen/Qwen3-4B-Thinking-2507`), fuses QKV and GateUp projections, stores KV in
an O(1) in-place paged pool with FlashInfer prefill/decode kernels, captures
the entire decode forward pass into a single `torch.cuda.CUDAGraph`, compiles
`unmix_sample_step`, and continuously refills slots as trajectories hand off or
hit EOS.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from marginal_unmix.config import BISECTION_ITERS, HANDOFF_W, LOG_ODDS_CLAMP
from marginal_unmix.unmix import unmix_sample_step_with_stats

logger = logging.getLogger(__name__)


def is_fast_qwen3_available() -> bool:
    """Return True iff CUDA + FlashInfer are available for fast 3-stream decoding."""
    if not torch.cuda.is_available():
        return False
    try:
        import flashinfer  # noqa: F401

        return True
    except Exception:
        return False


def _get_rope_theta(config: Any) -> float:
    rp = getattr(config, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    rt = getattr(config, "rope_theta", None)
    if rt is not None:
        return float(rt)
    return 1_000_000.0


def _build_cos_sin_cache(
    max_position_embeddings: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
) -> torch.Tensor:
    """Build `[max_pos, head_dim]` fp32 cos_sin_cache matching HF Qwen3RotaryEmbedding."""
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim // 2]
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


@dataclass
class ThreeStreamJob:
    """One trajectory `(blind, true, wrong, w0)` queued into continuous slot refill."""

    job_id: int
    blind_prompt_ids: list[int]
    true_prompt_ids: list[int]
    wrong_prompt_ids: list[int]
    w0: float


@dataclass
class ThreeStreamJobResult:
    """Completed trajectory output from `FastQwen3ThreeStreamEngine`."""

    job_id: int
    guided_token_ids: list[int]
    valid_len: int
    finished: bool
    handed_off: bool
    handoff_step: int | None
    initial_w0: float
    final_w: float
    active_steps: int = 0
    closed_think_in_engine: bool = False


class PagedKVPool:
    """Fixed-page-size KV cache pool with O(1) free-list allocation across layers."""

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_layers = num_layers
        self.num_pages = num_pages
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        # Page 0 is reserved permanently as a scratch dummy page for inactive CUDA-graph slots
        self.dummy_page_id = 0
        self.free_list: list[int] = list(range(num_pages - 1, 0, -1))

        self.k_caches: list[torch.Tensor] = [
            torch.zeros(
                (num_pages, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            )
            for _ in range(num_layers)
        ]
        self.v_caches: list[torch.Tensor] = [
            torch.zeros(
                (num_pages, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=device,
            )
            for _ in range(num_layers)
        ]

    @property
    def num_free_pages(self) -> int:
        return len(self.free_list)

    def alloc(self, n: int) -> list[int]:
        if n <= 0:
            return []
        if len(self.free_list) < n:
            raise RuntimeError(
                f"PagedKVPool out of pages: requested {n}, free {len(self.free_list)} / {self.num_pages}"
            )
        out = self.free_list[-n:]
        del self.free_list[-n:]
        return out

    def free(self, pages: Sequence[int]) -> None:
        for p in pages:
            if p != self.dummy_page_id:
                self.free_list.append(int(p))


class FastQwen3Model:
    """Fused-weight Qwen3 inference model backed by FlashInfer CUDA kernels."""

    def __init__(
        self,
        hf_model: Any,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        cfg = hf_model.config
        if getattr(cfg, "model_type", None) != "qwen3":
            raise ValueError(
                f"FastQwen3Model only supports model_type='qwen3', got {getattr(cfg, 'model_type', None)!r}"
            )
        if getattr(cfg, "attention_bias", False):
            raise ValueError("FastQwen3Model expects attention_bias=False (standard Qwen3).")

        self.config = cfg
        self.device = device
        self.dtype = dtype
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // self.num_q_heads))
        self.q_size = self.num_q_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.rms_norm_eps = float(cfg.rms_norm_eps)
        self.vocab_size = int(cfg.vocab_size)
        self.max_position_embeddings = int(cfg.max_position_embeddings)
        self.rope_theta = _get_rope_theta(cfg)

        self.embed_weight = hf_model.model.embed_tokens.weight.detach().to(
            device=device, dtype=dtype
        ).contiguous()
        self.final_norm_weight = hf_model.model.norm.weight.detach().to(
            device=device, dtype=dtype
        ).contiguous()
        if getattr(cfg, "tie_word_embeddings", False):
            self.lm_head_weight = self.embed_weight
        else:
            self.lm_head_weight = hf_model.lm_head.weight.detach().to(
                device=device, dtype=dtype
            ).contiguous()

        self.input_ln_w: list[torch.Tensor] = []
        self.post_ln_w: list[torch.Tensor] = []
        self.qkv_w: list[torch.Tensor] = []
        self.o_w: list[torch.Tensor] = []
        self.q_norm_w: list[torch.Tensor] = []
        self.k_norm_w: list[torch.Tensor] = []
        self.gate_up_w: list[torch.Tensor] = []
        self.down_w: list[torch.Tensor] = []

        for layer in hf_model.model.layers:
            attn = layer.self_attn
            mlp = layer.mlp
            self.input_ln_w.append(
                layer.input_layernorm.weight.detach().to(device=device, dtype=dtype).contiguous()
            )
            self.post_ln_w.append(
                layer.post_attention_layernorm.weight.detach()
                .to(device=device, dtype=dtype)
                .contiguous()
            )
            qkv = torch.cat(
                [
                    attn.q_proj.weight.detach(),
                    attn.k_proj.weight.detach(),
                    attn.v_proj.weight.detach(),
                ],
                dim=0,
            ).to(device=device, dtype=dtype).contiguous()
            self.qkv_w.append(qkv)
            self.o_w.append(
                attn.o_proj.weight.detach().to(device=device, dtype=dtype).contiguous()
            )
            self.q_norm_w.append(
                attn.q_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
            )
            self.k_norm_w.append(
                attn.k_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
            )
            gate_up = torch.cat(
                [mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()],
                dim=0,
            ).to(device=device, dtype=dtype).contiguous()
            self.gate_up_w.append(gate_up)
            self.down_w.append(
                mlp.down_proj.weight.detach().to(device=device, dtype=dtype).contiguous()
            )

        self.cos_sin_cache = _build_cos_sin_cache(
            max_position_embeddings=self.max_position_embeddings,
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            device=device,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "FastQwen3Model":
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map="cpu",
            trust_remote_code=True,
        )
        hf_model.eval()
        try:
            return cls(hf_model, device=device, dtype=dtype)
        finally:
            del hf_model
            gc.collect()

    def _run_layers(
        self,
        hidden_states: torch.Tensor,
        positions_i64: torch.Tensor,
        batch_indices_i32: torch.Tensor,
        kv_positions_i32: torch.Tensor,
        kv_indices_i32: torch.Tensor,
        kv_indptr_i32: torch.Tensor,
        kv_last_page_len_i32: torch.Tensor,
        attn_wrapper: Any,
        kv_pool: PagedKVPool,
    ) -> torch.Tensor:
        import flashinfer

        num_tokens = hidden_states.shape[0]
        # Layer 0 input norm (no prior residual add)
        residual = hidden_states
        h = flashinfer.rmsnorm(hidden_states, self.input_ln_w[0], eps=self.rms_norm_eps)

        for layer_idx in range(self.num_layers):
            qkv = F.linear(h, self.qkv_w[layer_idx])
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            # Qwen3 applies per-head RMSNorm to Q and K BEFORE RoPE
            q = flashinfer.rmsnorm(
                q.contiguous().view(num_tokens * self.num_q_heads, self.head_dim),
                self.q_norm_w[layer_idx],
                eps=self.rms_norm_eps,
            ).view(num_tokens, self.q_size)
            k = flashinfer.rmsnorm(
                k.contiguous().view(num_tokens * self.num_kv_heads, self.head_dim),
                self.k_norm_w[layer_idx],
                eps=self.rms_norm_eps,
            ).view(num_tokens, self.kv_size)

            flashinfer.apply_rope_with_cos_sin_cache_inplace(
                positions_i64,
                q,
                k,
                self.head_dim,
                self.cos_sin_cache,
                is_neox=True,
            )

            q_3d = q.view(num_tokens, self.num_q_heads, self.head_dim)
            k_3d = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            v_3d = v.contiguous().view(num_tokens, self.num_kv_heads, self.head_dim)

            flashinfer.append_paged_kv_cache(
                k_3d,
                v_3d,
                batch_indices_i32,
                kv_positions_i32,
                (kv_pool.k_caches[layer_idx], kv_pool.v_caches[layer_idx]),
                kv_indices_i32,
                kv_indptr_i32,
                kv_last_page_len_i32,
                kv_layout="NHD",
            )

            attn_out = attn_wrapper.run(
                q_3d,
                (kv_pool.k_caches[layer_idx], kv_pool.v_caches[layer_idx]),
            ).view(num_tokens, self.q_size)

            o_proj_out = F.linear(attn_out, self.o_w[layer_idx])

            # Fused residual add + post-attention RMSNorm (in-place on o_proj_out & residual)
            flashinfer.fused_add_rmsnorm(
                o_proj_out, residual, self.post_ln_w[layer_idx], eps=self.rms_norm_eps
            )

            gate_up = F.linear(o_proj_out, self.gate_up_w[layer_idx])
            act = flashinfer.silu_and_mul(gate_up)
            mlp_out = F.linear(act, self.down_w[layer_idx])

            if layer_idx + 1 < self.num_layers:
                # Fused residual add + next layer's input RMSNorm
                flashinfer.fused_add_rmsnorm(
                    mlp_out, residual, self.input_ln_w[layer_idx + 1], eps=self.rms_norm_eps
                )
                h = mlp_out
            else:
                # Final residual add + final RMSNorm
                flashinfer.fused_add_rmsnorm(
                    mlp_out, residual, self.final_norm_weight, eps=self.rms_norm_eps
                )
                h = mlp_out

        return h

    @torch.inference_mode()
    def forward_prefill(
        self,
        token_ids_flat: torch.Tensor,
        positions_i64: torch.Tensor,
        qo_indptr_i32: torch.Tensor,
        kv_indptr_i32: torch.Tensor,
        kv_indices_i32: torch.Tensor,
        kv_last_page_len_i32: torch.Tensor,
        batch_indices_i32: torch.Tensor,
        kv_positions_i32: torch.Tensor,
        prefill_wrapper: Any,
        kv_pool: PagedKVPool,
    ) -> torch.Tensor:
        """Prefill variable-length sequences and return `[num_seqs, vocab_size]` last logits."""
        hidden = F.embedding(token_ids_flat, self.embed_weight)
        h = self._run_layers(
            hidden_states=hidden,
            positions_i64=positions_i64,
            batch_indices_i32=batch_indices_i32,
            kv_positions_i32=kv_positions_i32,
            kv_indices_i32=kv_indices_i32,
            kv_indptr_i32=kv_indptr_i32,
            kv_last_page_len_i32=kv_last_page_len_i32,
            attn_wrapper=prefill_wrapper,
            kv_pool=kv_pool,
        )
        last_indices = (qo_indptr_i32[1:] - 1).to(torch.long)
        last_h = h.index_select(0, last_indices)
        return F.linear(last_h, self.lm_head_weight)

    @torch.inference_mode()
    def forward_decode_step(
        self,
        token_ids_1d: torch.Tensor,
        positions_i64: torch.Tensor,
        batch_indices_i32: torch.Tensor,
        kv_positions_i32: torch.Tensor,
        kv_indices_i32: torch.Tensor,
        kv_indptr_i32: torch.Tensor,
        kv_last_page_len_i32: torch.Tensor,
        decode_wrapper: Any,
        kv_pool: PagedKVPool,
    ) -> torch.Tensor:
        """Run one single-token decode step across `S` streams -> `[S, vocab_size]`."""
        hidden = F.embedding(token_ids_1d, self.embed_weight)
        h = self._run_layers(
            hidden_states=hidden,
            positions_i64=positions_i64,
            batch_indices_i32=batch_indices_i32,
            kv_positions_i32=kv_positions_i32,
            kv_indices_i32=kv_indices_i32,
            kv_indptr_i32=kv_indptr_i32,
            kv_last_page_len_i32=kv_last_page_len_i32,
            attn_wrapper=decode_wrapper,
            kv_pool=kv_pool,
        )
        return F.linear(h, self.lm_head_weight)


class FastQwen3ThreeStreamEngine:
    """Continuous-batching, CUDA-graphed FlashInfer 3-stream marginal un-mixing engine."""

    def __init__(
        self,
        model_id: str | None = None,
        fast_model: FastQwen3Model | None = None,
        max_slots: int = 16,
        max_seq_len: int = 17408,
        page_size: int = 16,
        kv_memory_fraction: float = 0.72,
        use_cuda_graph: bool = True,
        compile_unmix: bool = True,
        device: torch.device | None = None,
    ) -> None:
        import flashinfer

        self.device = device or torch.device("cuda")
        if fast_model is not None:
            self.model = fast_model
        elif model_id is not None:
            self.model = FastQwen3Model.from_pretrained(model_id, device=self.device)
        else:
            raise ValueError("Provide either `model_id` or `fast_model`.")

        self.max_slots = max(1, int(max_slots))
        self.num_streams = 3 * self.max_slots
        self.page_size = int(page_size)
        self.max_seq_len = min(int(max_seq_len), self.model.max_position_embeddings)
        self.use_cuda_graph = bool(use_cuda_graph)

        # Size KV pool dynamically from free GPU VRAM
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        bytes_per_page = (
            self.model.num_layers
            * 2  # K + V
            * self.page_size
            * self.model.num_kv_heads
            * self.model.head_dim
            * 2  # bf16
        )
        # Keep room for workspaces + CUDA graph capture + activations
        usable_bytes = max(256 * 1024 * 1024, int(free_bytes * kv_memory_fraction) - 1024 * 1024 * 1024)
        max_needed_pages = self.num_streams * ((self.max_seq_len + self.page_size - 1) // self.page_size) + 64
        num_pages = min(max_needed_pages, max(self.num_streams * 8, usable_bytes // bytes_per_page))

        self.kv_pool = PagedKVPool(
            num_layers=self.model.num_layers,
            num_pages=int(num_pages),
            page_size=self.page_size,
            num_kv_heads=self.model.num_kv_heads,
            head_dim=self.model.head_dim,
            device=self.device,
            dtype=self.model.dtype,
        )
        logger.info(
            "FastQwen3ThreeStreamEngine ready | slots=%d (streams=%d) | pages=%d (%d KV tok) | cuda_graph=%s",
            self.max_slots,
            self.num_streams,
            self.kv_pool.num_pages,
            self.kv_pool.num_pages * self.page_size,
            self.use_cuda_graph,
        )

        # FlashInfer workspaces
        self._prefill_workspace = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self._decode_workspace = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self._prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._prefill_workspace, kv_layout="NHD"
        )

        # Fixed-address CUDA-graph buffers for decode step across `S = 3 * max_slots` streams.
        # Add `+ S + 64` headroom because empty/refilled slots append 1 dummy page each even when
        # all `kv_pool.num_pages` real pages are allocated across active streams.
        S = self.num_streams
        self._max_pages_buf = max(S * 4, self.kv_pool.num_pages + S + 64)
        self._g_tokens = torch.zeros((S,), dtype=torch.long, device=self.device)
        self._g_pos_i64 = torch.zeros((S,), dtype=torch.long, device=self.device)
        self._g_kv_pos_i32 = torch.zeros((S,), dtype=torch.int32, device=self.device)
        self._g_batch_idx_i32 = torch.arange(S, dtype=torch.int32, device=self.device)
        self._g_kv_indptr = torch.arange(0, S + 1, dtype=torch.int32, device=self.device)
        self._g_kv_indices = torch.zeros((self._max_pages_buf,), dtype=torch.int32, device=self.device)
        self._g_kv_last_page_len = torch.ones((S,), dtype=torch.int32, device=self.device)
        self._g_out_logits = torch.empty(
            (S, self.model.vocab_size), dtype=self.model.dtype, device=self.device
        )

        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._decode_workspace,
            kv_layout="NHD",
            use_cuda_graph=self.use_cuda_graph,
            use_tensor_cores=False,
            paged_kv_indptr_buffer=self._g_kv_indptr,
            paged_kv_indices_buffer=self._g_kv_indices,
            paged_kv_last_page_len_buffer=self._g_kv_last_page_len,
        )

        self._decode_graph: torch.cuda.CUDAGraph | None = None
        if self.use_cuda_graph:
            self._capture_decode_graph()

        self._unmix_fn = (
            torch.compile(unmix_sample_step_with_stats)
            if compile_unmix
            else unmix_sample_step_with_stats
        )

    def _plan_decode(
        self,
        indptr_i32: torch.Tensor,
        indices_i32: torch.Tensor,
        last_page_len_i32: torch.Tensor,
    ) -> None:
        self._decode_wrapper.plan(
            indptr_i32,
            indices_i32,
            last_page_len_i32,
            self.model.num_q_heads,
            self.model.num_kv_heads,
            self.model.head_dim,
            self.page_size,
            pos_encoding_mode="NONE",
            q_data_type=self.model.dtype,
            kv_data_type=self.model.dtype,
        )

    @torch.inference_mode()
    def _capture_decode_graph(self) -> None:
        S = self.num_streams
        # Plan dummy 1-page-per-stream layout on page 0 for capture
        init_indptr = torch.arange(0, S + 1, dtype=torch.int32, device=self.device)
        init_indices = torch.zeros((S,), dtype=torch.int32, device=self.device)
        init_last_len = torch.ones((S,), dtype=torch.int32, device=self.device)
        self._g_kv_indptr.copy_(init_indptr)
        self._g_kv_indices[:S].copy_(init_indices)
        self._g_kv_last_page_len.copy_(init_last_len)
        self._g_tokens.zero_()
        self._g_pos_i64.zero_()
        self._g_kv_pos_i32.zero_()
        self._plan_decode(init_indptr, init_indices, init_last_len)

        # Warmup on a side stream before CUDA graph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                logits = self.model.forward_decode_step(
                    self._g_tokens,
                    self._g_pos_i64,
                    self._g_batch_idx_i32,
                    self._g_kv_pos_i32,
                    self._g_kv_indices,
                    self._g_kv_indptr,
                    self._g_kv_last_page_len,
                    self._decode_wrapper,
                    self.kv_pool,
                )
                self._g_out_logits.copy_(logits)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = self.model.forward_decode_step(
                self._g_tokens,
                self._g_pos_i64,
                self._g_batch_idx_i32,
                self._g_kv_pos_i32,
                self._g_kv_indices,
                self._g_kv_indptr,
                self._g_kv_last_page_len,
                self._decode_wrapper,
                self.kv_pool,
            )
            self._g_out_logits.copy_(logits)
        torch.cuda.synchronize(self.device)
        self._decode_graph = graph

    @torch.inference_mode()
    def _prefill_streams(
        self,
        prompt_seqs: Sequence[Sequence[int]],
    ) -> tuple[list[list[int]], list[int], torch.Tensor]:
        """Allocate pages and prefill a batch of variable-length sequences."""
        num_seqs = len(prompt_seqs)
        pages_list: list[list[int]] = []
        seq_lens: list[int] = []
        qo_indptr_py = [0]
        kv_indptr_py = [0]
        kv_indices_py: list[int] = []
        kv_last_len_py: list[int] = []
        tokens_py: list[int] = []
        pos_py: list[int] = []
        batch_idx_py: list[int] = []

        for s_idx, seq in enumerate(prompt_seqs):
            L = len(seq)
            if L <= 0:
                raise ValueError("Prompt sequence cannot be empty.")
            n_pages = (L + self.page_size - 1) // self.page_size
            pages = self.kv_pool.alloc(n_pages)
            pages_list.append(pages)
            seq_lens.append(L)
            qo_indptr_py.append(qo_indptr_py[-1] + L)
            kv_indptr_py.append(kv_indptr_py[-1] + n_pages)
            kv_indices_py.extend(pages)
            rem = L % self.page_size
            kv_last_len_py.append(self.page_size if rem == 0 else rem)
            tokens_py.extend(int(t) for t in seq)
            pos_py.extend(range(L))
            batch_idx_py.extend([s_idx] * L)

        tokens_t = torch.tensor(tokens_py, dtype=torch.long, device=self.device)
        pos_i64 = torch.tensor(pos_py, dtype=torch.long, device=self.device)
        kv_pos_i32 = pos_i64.to(torch.int32)
        batch_idx_i32 = torch.tensor(batch_idx_py, dtype=torch.int32, device=self.device)
        qo_indptr = torch.tensor(qo_indptr_py, dtype=torch.int32, device=self.device)
        kv_indptr = torch.tensor(kv_indptr_py, dtype=torch.int32, device=self.device)
        kv_indices = torch.tensor(kv_indices_py, dtype=torch.int32, device=self.device)
        kv_last_len = torch.tensor(kv_last_len_py, dtype=torch.int32, device=self.device)

        self._prefill_wrapper.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_len,
            self.model.num_q_heads,
            self.model.num_kv_heads,
            self.model.head_dim,
            self.page_size,
            causal=True,
            pos_encoding_mode="NONE",
            q_data_type=self.model.dtype,
            kv_data_type=self.model.dtype,
        )

        last_logits = self.model.forward_prefill(
            token_ids_flat=tokens_t,
            positions_i64=pos_i64,
            qo_indptr_i32=qo_indptr,
            kv_indptr_i32=kv_indptr,
            kv_indices_i32=kv_indices,
            kv_last_page_len_i32=kv_last_len,
            batch_indices_i32=batch_idx_i32,
            kv_positions_i32=kv_pos_i32,
            prefill_wrapper=self._prefill_wrapper,
            kv_pool=self.kv_pool,
        )
        return pages_list, seq_lens, last_logits

    @torch.inference_mode()
    def run_jobs(
        self,
        jobs: Sequence[ThreeStreamJob],
        eos_token_ids: Sequence[int],
        calibrate_marginal: bool = True,
        handoff_w: float = HANDOFF_W,
        max_guided_tokens: int = 16384,
        max_total_tokens: int | None = None,
        clamp_val: float = LOG_ODDS_CLAMP,
        num_bisection_iters: int = BISECTION_ITERS,
        d_p_min: float = 0.0,
        d_tau: float = 0.0,
        w_update_gamma: float = 1.0,
        w_max_in_think: float | None = None,
        handoff_after_think: bool = False,
        min_handoff_remaining: int = 256,
        think_end_token_ids: Sequence[int] | None = None,
        seed: int | None = None,
        on_job_complete: Callable[[ThreeStreamJobResult], None] | None = None,
    ) -> list[ThreeStreamJobResult]:
        """Run all 3-stream jobs with continuous slot refill and CUDA-graphed decode."""
        eos_set = {int(x) for x in eos_token_ids}
        think_end_list = [int(x) for x in (think_end_token_ids or [])]
        think_end_len = len(think_end_list)
        total_budget = int(max_guided_tokens if max_total_tokens is None else max_total_tokens)
        results_by_id: dict[int, ThreeStreamJobResult] = {}
        queue: list[ThreeStreamJob] = []

        # Immediately emit jobs already above handoff_w (unless waiting for </think>) or budget <= 0
        for job in jobs:
            w0_f = float(job.w0)
            pre_handed = (not handoff_after_think) and (w0_f >= handoff_w)
            if pre_handed or max_guided_tokens <= 0:
                res = ThreeStreamJobResult(
                    job_id=job.job_id,
                    guided_token_ids=[],
                    valid_len=0,
                    finished=False,
                    handed_off=pre_handed,
                    handoff_step=(0 if pre_handed else None),
                    initial_w0=w0_f,
                    final_w=w0_f,
                    active_steps=0,
                    closed_think_in_engine=False,
                )
                results_by_id[job.job_id] = res
                if on_job_complete is not None:
                    on_job_complete(res)
            else:
                queue.append(job)

        if not queue:
            return [results_by_id[j.job_id] for j in jobs]

        K = self.max_slots
        S = self.num_streams
        generator: torch.Generator | None = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed))

        # Per-slot runtime state (length K)
        slot_job: list[ThreeStreamJob | None] = [None] * K
        # Each slot owns 3 streams: [blind (slot), true (K+slot), wrong (2K+slot)]
        slot_pages: list[list[list[int]]] = [[[], [], []] for _ in range(K)]
        slot_seq_lens: list[list[int]] = [[0, 0, 0] for _ in range(K)]
        slot_tokens: list[list[int]] = [[] for _ in range(K)]
        slot_active_steps: list[int] = [0] * K
        slot_closed_think: list[bool] = [False] * K

        cur_logits = torch.zeros(
            (S, self.model.vocab_size), dtype=self.model.dtype, device=self.device
        )
        w_vec = torch.full((K,), 0.1, dtype=torch.float32, device=self.device)
        in_think_vec = torch.ones((K,), dtype=torch.bool, device=self.device)

        def _prompt_pages_for_job(job: ThreeStreamJob) -> int:
            return sum(
                (len(seq) + self.page_size - 1) // self.page_size
                for seq in (job.blind_prompt_ids, job.true_prompt_ids, job.wrong_prompt_ids)
            )

        # Keep an 8% KV-pool watermark before admitting new slots when other slots are active,
        # preventing preemption ping-pong when many 16k trajectories are in flight.
        admit_reserve_pages = max(256, int(0.08 * self.kv_pool.num_pages))

        def _refill_empty_slots() -> list[int]:
            """Prefill as many queued jobs as fit in empty slots & free KV pages."""
            refilled: list[int] = []
            batch_seqs: list[list[int]] = []
            batch_slots: list[int] = []
            batch_jobs: list[ThreeStreamJob] = []
            projected_free = self.kv_pool.num_free_pages
            active_count = sum(1 for j in slot_job if j is not None)

            for s_idx in range(K):
                if slot_job[s_idx] is not None or not queue:
                    continue
                next_job = queue[0]
                req_pages = _prompt_pages_for_job(next_job)
                # Always allow at least 1 active slot; require reserve headroom for additional slots
                reserve = admit_reserve_pages if (active_count + len(batch_slots)) > 0 else 12
                if projected_free < req_pages + reserve:
                    break
                queue.pop(0)
                projected_free -= req_pages
                batch_slots.append(s_idx)
                batch_jobs.append(next_job)
                batch_seqs.extend(
                    [
                        next_job.blind_prompt_ids,
                        next_job.true_prompt_ids,
                        next_job.wrong_prompt_ids,
                    ]
                )

            if not batch_slots:
                return refilled

            pages_all, lens_all, logits_all = self._prefill_streams(batch_seqs)
            for idx_in_b, (s_idx, job) in enumerate(zip(batch_slots, batch_jobs)):
                base = 3 * idx_in_b
                slot_job[s_idx] = job
                slot_pages[s_idx] = [
                    pages_all[base],
                    pages_all[base + 1],
                    pages_all[base + 2],
                ]
                slot_seq_lens[s_idx] = [
                    lens_all[base],
                    lens_all[base + 1],
                    lens_all[base + 2],
                ]
                slot_tokens[s_idx] = []
                slot_active_steps[s_idx] = 0
                slot_closed_think[s_idx] = False
                cur_logits[s_idx].copy_(logits_all[base])
                cur_logits[K + s_idx].copy_(logits_all[base + 1])
                cur_logits[2 * K + s_idx].copy_(logits_all[base + 2])
                w_vec[s_idx] = float(job.w0)
                in_think_vec[s_idx] = True
                refilled.append(s_idx)
            return refilled

        # Initial fill
        _refill_empty_slots()

        # Main continuous-batching decode loop
        while any(j is not None for j in slot_job):
            # 1. Sample next token & posterior update across all K slots (compiled, 0 inner syncs)
            z_b = cur_logits[:K]
            z_t = cur_logits[K : 2 * K]
            z_w = cur_logits[2 * K : 3 * K]
            v_sampled, w_next, _, is_active = self._unmix_fn(
                z_b,
                z_t,
                z_w,
                w_vec,
                calibrate_marginal=calibrate_marginal,
                clamp_val=clamp_val,
                num_iters=num_bisection_iters,
                generator=generator,
                d_p_min=d_p_min,
                d_tau=d_tau,
                w_update_gamma=w_update_gamma,
                w_max_in_think=w_max_in_think,
                in_think_mask=in_think_vec,
            )

            # Keep w_vec updated purely on-device (single D2D copy; refilled slots overwrite in _refill_empty_slots)
            w_vec.copy_(w_next)

            # Single tiny host sync of K ints + K floats + K bools (~160 bytes)
            v_list = v_sampled.cpu().tolist()
            w_list = w_next.cpu().tolist()
            active_list = is_active.cpu().tolist()

            continuing_slots: list[int] = []
            for s_idx in range(K):
                job = slot_job[s_idx]
                if job is None:
                    continue
                tok = int(v_list[s_idx])
                wn = float(w_list[s_idx])
                slot_tokens[s_idx].append(tok)
                if active_list[s_idx]:
                    slot_active_steps[s_idx] += 1

                if (not slot_closed_think[s_idx]) and think_end_len > 0:
                    if think_end_len == 1:
                        if tok == think_end_list[0]:
                            slot_closed_think[s_idx] = True
                            in_think_vec[s_idx] = False
                    elif (
                        len(slot_tokens[s_idx]) >= think_end_len
                        and slot_tokens[s_idx][-think_end_len:] == think_end_list
                    ):
                        slot_closed_think[s_idx] = True
                        in_think_vec[s_idx] = False

                vlen = len(slot_tokens[s_idx])
                is_eos = tok in eos_set
                max_len_hit = (
                    vlen >= max_guided_tokens
                    or max(slot_seq_lens[s_idx]) + 1 >= self.max_seq_len
                )
                remaining_tokens = total_budget - vlen
                if handoff_after_think:
                    is_handed = (
                        (not is_eos)
                        and (not max_len_hit)
                        and slot_closed_think[s_idx]
                        and (remaining_tokens >= min_handoff_remaining)
                    )
                else:
                    is_handed = (not is_eos) and (wn >= handoff_w)

                if is_eos or is_handed or max_len_hit:
                    res = ThreeStreamJobResult(
                        job_id=job.job_id,
                        guided_token_ids=list(slot_tokens[s_idx]),
                        valid_len=vlen,
                        finished=is_eos,
                        handed_off=is_handed,
                        handoff_step=(vlen if is_handed else None),
                        initial_w0=float(job.w0),
                        final_w=wn,
                        active_steps=slot_active_steps[s_idx],
                        closed_think_in_engine=slot_closed_think[s_idx],
                    )
                    results_by_id[job.job_id] = res
                    # Immediately free KV pages for all 3 streams of this slot
                    for st in range(3):
                        self.kv_pool.free(slot_pages[s_idx][st])
                        slot_pages[s_idx][st] = []
                        slot_seq_lens[s_idx][st] = 0
                    slot_job[s_idx] = None
                    slot_tokens[s_idx] = []
                    slot_active_steps[s_idx] = 0
                    slot_closed_think[s_idx] = False
                    in_think_vec[s_idx] = True
                    if on_job_complete is not None:
                        on_job_complete(res)
                else:
                    continuing_slots.append(s_idx)

            # 2. Refill freed slots immediately (prefill puts their logits directly into cur_logits)
            refilled_slots = _refill_empty_slots()
            refilled_set = set(refilled_slots)

            if not continuing_slots:
                # Only newly refilled slots remain (or all jobs finished); they already have prefill logits
                continue

            # 3. Allocate new pages on page boundaries for continuing slots & build decode metadata
            # Stream ordering in graph: [blind 0..K-1, true K..2K-1, wrong 2K..3K-1]
            indptr_py = [0]
            indices_py: list[int] = []
            last_len_py: list[int] = []
            pos_py = [0] * S
            tok_py = [0] * S

            cont_set = set(continuing_slots)
            # Ensure enough free pages for all continuing slots needing a page boundary;
            # if pool is tight (e.g. many 16k stragglers), preempt the shortest slot back to queue.
            while len(cont_set) > 1:
                pages_needed_now = sum(
                    1
                    for s_idx in cont_set
                    for st in range(3)
                    if slot_seq_lens[s_idx][st] % self.page_size == 0
                )
                if self.kv_pool.num_free_pages >= pages_needed_now:
                    break
                victim = min(cont_set, key=lambda idx: len(slot_tokens[idx]))
                victim_job = slot_job[victim]
                logger.warning(
                    "PagedKVPool tight (%d free < %d needed); preempting slot %d (job=%d, len=%d) back to queue.",
                    self.kv_pool.num_free_pages,
                    pages_needed_now,
                    victim,
                    victim_job.job_id if victim_job else -1,
                    len(slot_tokens[victim]),
                )
                for st in range(3):
                    self.kv_pool.free(slot_pages[victim][st])
                    slot_pages[victim][st] = []
                    slot_seq_lens[victim][st] = 0
                slot_job[victim] = None
                slot_tokens[victim] = []
                slot_active_steps[victim] = 0
                slot_closed_think[victim] = False
                in_think_vec[victim] = True
                cont_set.remove(victim)
                continuing_slots.remove(victim)
                if victim_job is not None:
                    queue.insert(0, victim_job)

            for st in range(3):
                for s_idx in range(K):
                    flat = st * K + s_idx
                    if s_idx in cont_set:
                        cur_l = slot_seq_lens[s_idx][st]
                        # Check if writing at `cur_l` requires a fresh page
                        if cur_l % self.page_size == 0:
                            slot_pages[s_idx][st].extend(self.kv_pool.alloc(1))
                        new_l = cur_l + 1
                        slot_seq_lens[s_idx][st] = new_l
                        pages = slot_pages[s_idx][st]
                        indptr_py.append(indptr_py[-1] + len(pages))
                        indices_py.extend(pages)
                        rem = new_l % self.page_size
                        last_len_py.append(self.page_size if rem == 0 else rem)
                        pos_py[flat] = cur_l
                        tok_py[flat] = int(v_list[s_idx])
                    else:
                        # Empty or just-refilled slot uses scratch dummy page 0 so its KV is untouched
                        indptr_py.append(indptr_py[-1] + 1)
                        indices_py.append(self.kv_pool.dummy_page_id)
                        last_len_py.append(1)
                        pos_py[flat] = 0
                        tok_py[flat] = 0

            indptr_t = torch.tensor(indptr_py, dtype=torch.int32, device=self.device)
            indices_t = torch.tensor(indices_py, dtype=torch.int32, device=self.device)
            last_len_t = torch.tensor(last_len_py, dtype=torch.int32, device=self.device)
            pos_i64 = torch.tensor(pos_py, dtype=torch.long, device=self.device)
            tok_t = torch.tensor(tok_py, dtype=torch.long, device=self.device)

            self._g_tokens.copy_(tok_t)
            self._g_pos_i64.copy_(pos_i64)
            self._g_kv_pos_i32.copy_(pos_i64.to(torch.int32))
            self._g_kv_indptr.copy_(indptr_t)
            self._g_kv_indices[: indices_t.numel()].copy_(indices_t)
            self._g_kv_last_page_len.copy_(last_len_t)

            self._plan_decode(indptr_t, indices_t, last_len_t)

            if self._decode_graph is not None:
                self._decode_graph.replay()
                step_logits = self._g_out_logits
            else:
                step_logits = self.model.forward_decode_step(
                    self._g_tokens,
                    self._g_pos_i64,
                    self._g_batch_idx_i32,
                    self._g_kv_pos_i32,
                    self._g_kv_indices,
                    self._g_kv_indptr,
                    self._g_kv_last_page_len,
                    self._decode_wrapper,
                    self.kv_pool,
                )

            # Copy decoded logits ONLY for continuing slots (preserving newly refilled slots' prefill logits)
            if not refilled_set and len(continuing_slots) == K:
                cur_logits.copy_(step_logits)
            else:
                cont_flat = [st * K + s_idx for st in range(3) for s_idx in continuing_slots]
                idx_t = torch.tensor(cont_flat, dtype=torch.long, device=self.device)
                cur_logits.index_copy_(0, idx_t, step_logits.index_select(0, idx_t))

        return [results_by_id[j.job_id] for j in jobs]

    def close(self) -> None:
        self._decode_graph = None
        del self.kv_pool
        del self.model
        del self._prefill_workspace
        del self._decode_workspace
        del self._g_out_logits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

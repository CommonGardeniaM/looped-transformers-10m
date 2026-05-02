from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_looped_transformer import LoopedTransformerConfig

type AttentionCache = tuple[torch.Tensor, torch.Tensor]


def rms_norm_function(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RMSNorm(nn.RMSNorm):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps=eps, elementwise_affine=True)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        max_position_embeddings: int = 0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max(0, int(max_position_embeddings))
        if self.max_position_embeddings:
            positions = torch.arange(
                self.max_position_embeddings,
                dtype=inv_freq.dtype,
            )
            freqs = torch.outer(positions, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer("cos_cached", emb.cos(), persistent=False)
            self.register_buffer("sin_cached", emb.sin(), persistent=False)
        else:
            self.register_buffer("cos_cached", torch.empty(0, head_dim), persistent=False)
            self.register_buffer("sin_cached", torch.empty(0, head_dim), persistent=False)

    def _compute(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(offset, offset + seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=dtype)[None, None, :, :]
        sin = emb.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stop = offset + seq_len
        if stop <= self.cos_cached.size(0):
            cos_cache = self.cos_cached
            sin_cache = self.sin_cached
            if cos_cache.device != device:
                cos_cache = cos_cache.to(device=device)
                sin_cache = sin_cache.to(device=device)
            cos = cos_cache[offset:stop].to(dtype=dtype)[None, None, :, :]
            sin = sin_cache[offset:stop].to(dtype=dtype)[None, None, :, :]
            return cos, sin
        return self._compute(seq_len, device, dtype, offset)


def _cache_seq_len(past_key_value: AttentionCache | None) -> int:
    if past_key_value is None:
        return 0
    first = past_key_value[0]
    if first.dim() == 4:
        return first.size(-2)
    return first.size(1)


def _causal_attention_visibility(
    batch_size: int,
    attention_mask: torch.Tensor | None,
    query_len: int,
    key_len: int,
    past_len: int,
    device: torch.device,
) -> torch.Tensor:
    if query_len == 1:
        if attention_mask is None:
            return torch.ones(
                batch_size,
                1,
                1,
                key_len,
                dtype=torch.bool,
                device=device,
            )
        if attention_mask.size(-1) != key_len:
            raise ValueError("attention_mask length must match the key length")
        return attention_mask[:, None, None, :].to(
            dtype=torch.bool,
            device=device,
        )

    query_positions = torch.arange(
        past_len,
        past_len + query_len,
        device=device,
    )
    key_positions = torch.arange(key_len, device=device)
    causal = key_positions[None, :] <= query_positions[:, None]
    visible = causal[None, None, :, :].expand(batch_size, 1, -1, -1)

    if attention_mask is not None:
        # attention_mask: [B, key_len], 1 for real tokens and 0 for padding.
        if attention_mask.size(-1) != key_len:
            raise ValueError("attention_mask length must match the key length")
        key_mask = attention_mask[:, None, None, :].to(
            dtype=torch.bool,
            device=device,
        )
        visible = visible & key_mask

    return visible


def _apply_causal_and_padding_mask(
    attn_scores: torch.Tensor,
    attention_mask: torch.Tensor | None,
    query_len: int,
    key_len: int,
    past_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    visible = _causal_attention_visibility(
        batch_size=attn_scores.size(0),
        attention_mask=attention_mask,
        query_len=query_len,
        key_len=key_len,
        past_len=past_len,
        device=attn_scores.device,
    )
    attn_scores = attn_scores.masked_fill(
        ~visible,
        torch.finfo(attn_scores.dtype).min,
    )
    return attn_scores, visible


def _softmax_with_visibility(
    attn_scores: torch.Tensor,
    visible: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    attn_probs = F.softmax(attn_scores.float(), dim=-1).to(dtype=dtype)
    return attn_probs.masked_fill(~visible, 0.0)


def _dropout_probability(dropout: nn.Dropout, training: bool) -> float:
    return float(dropout.p) if training else 0.0


def _scaled_dot_product_attention_or_none(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    query_len: int,
    key_len: int,
    past_len: int,
    dropout_p: float,
    scale: float,
) -> torch.Tensor | None:
    if not q.is_cuda:
        return None

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    if attention_mask is None:
        if past_len == 0:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=True,
                scale=scale,
            )
        if query_len == 1:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=False,
                scale=scale,
            )

    visible = _causal_attention_visibility(
        batch_size=q.size(0),
        attention_mask=attention_mask,
        query_len=query_len,
        key_len=key_len,
        past_len=past_len,
        device=q.device,
    )
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=visible,
        dropout_p=dropout_p,
        is_causal=False,
        scale=scale,
    )


class MHAAttention(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.softmax_scale = self.head_dim**-0.5
        self.qkv_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.residual_dropout)
        self.rotary = RotaryEmbedding(
            self.head_dim,
            config.rope_theta,
            config.max_position_embeddings,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: AttentionCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, AttentionCache | None]:
        batch_size, seq_len, _ = x.shape
        past_len = _cache_seq_len(past_key_value)

        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rotary(seq_len, x.device, q.dtype, offset=past_len)
        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        present_key_value = (k, v) if use_cache else None
        key_len = k.size(-2)

        y = _scaled_dot_product_attention_or_none(
            q,
            k,
            v,
            attention_mask,
            query_len=seq_len,
            key_len=key_len,
            past_len=past_len,
            dropout_p=_dropout_probability(self.attn_dropout, self.training),
            scale=self.softmax_scale,
        )
        if y is None:
            attn_scores = torch.matmul(q * self.softmax_scale, k.transpose(-1, -2))
            attn_scores, visible = _apply_causal_and_padding_mask(
                attn_scores,
                attention_mask,
                query_len=seq_len,
                key_len=key_len,
                past_len=past_len,
            )
            attn_probs = _softmax_with_visibility(attn_scores, visible, x.dtype)
            attn_probs = self.attn_dropout(attn_probs)
            y = torch.matmul(attn_probs, v)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        y = self.out_proj(y)
        return self.resid_dropout(y), present_key_value


class MLAAttention(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.softmax_scale = self.q_head_dim**-0.5

        if self.q_lora_rank == 0:
            self.q_proj = nn.Linear(
                config.hidden_size,
                self.num_heads * self.q_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank,
                self.num_heads * self.q_head_dim,
                bias=False,
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.out_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=False,
        )
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.residual_dropout)
        self.rotary = RotaryEmbedding(
            self.qk_rope_head_dim,
            config.rope_theta,
            config.max_position_embeddings,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: AttentionCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, AttentionCache | None]:
        batch_size, seq_len, _ = x.shape
        past_len = _cache_seq_len(past_key_value)

        if self.q_lora_rank == 0:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(batch_size, seq_len, self.num_heads, self.q_head_dim)
        q = q.transpose(1, 2)  # [B, H, T, Dq]
        q_nope, q_pe = torch.split(
            q,
            [self.qk_nope_head_dim, self.qk_rope_head_dim],
            dim=-1,
        )

        compressed_kv = self.kv_a_proj_with_mqa(x)
        kv_latent, k_pe = torch.split(
            compressed_kv,
            [self.kv_lora_rank, self.qk_rope_head_dim],
            dim=-1,
        )
        kv_latent = self.kv_a_layernorm(kv_latent)

        k_pe = k_pe.view(batch_size, seq_len, 1, self.qk_rope_head_dim)
        k_pe = k_pe.transpose(1, 2)  # [B, 1, T, Dr]

        cos, sin = self.rotary(seq_len, x.device, q_pe.dtype, offset=past_len)
        q_pe = (q_pe * cos) + (rotate_half(q_pe) * sin)
        k_pe = (k_pe * cos) + (rotate_half(k_pe) * sin)

        current_k_pe = k_pe.squeeze(1)
        if past_key_value is not None:
            past_kv_latent, past_k_pe = past_key_value
            kv_cache = torch.cat([past_kv_latent, kv_latent], dim=1)
            pe_cache = torch.cat([past_k_pe, current_k_pe], dim=1)
        else:
            kv_cache = kv_latent
            pe_cache = current_k_pe
        present_key_value = (kv_cache, pe_cache) if use_cache else None
        key_len = kv_cache.size(1)

        if past_key_value is None:
            kv = self.kv_b_proj(kv_latent)
            kv = kv.view(
                batch_size,
                seq_len,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            )
            kv = kv.transpose(1, 2)  # [B, H, T, Dk + Dv]
            k_nope, v = torch.split(
                kv,
                [self.qk_nope_head_dim, self.v_head_dim],
                dim=-1,
            )
            k_pe = k_pe.expand(-1, self.num_heads, -1, -1)
            q = torch.cat([q_nope, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe], dim=-1)

            y = _scaled_dot_product_attention_or_none(
                q,
                k,
                v,
                attention_mask,
                query_len=seq_len,
                key_len=key_len,
                past_len=past_len,
                dropout_p=_dropout_probability(self.attn_dropout, self.training),
                scale=self.softmax_scale,
            )
            if y is None:
                attn_scores = torch.matmul(q * self.softmax_scale, k.transpose(-1, -2))
                attn_scores, visible = _apply_causal_and_padding_mask(
                    attn_scores,
                    attention_mask,
                    query_len=seq_len,
                    key_len=key_len,
                    past_len=past_len,
                )
                attn_probs = _softmax_with_visibility(attn_scores, visible, x.dtype)
                attn_probs = self.attn_dropout(attn_probs)
                y = torch.matmul(attn_probs, v)
        else:
            wkv_b = self.kv_b_proj.weight.view(
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            q_nope = torch.einsum(
                "bhtp,hpl->bhtl",
                q_nope,
                wkv_b[:, : self.qk_nope_head_dim],
            )
            q_nope = q_nope * self.softmax_scale
            q_pe = q_pe * self.softmax_scale
            attn_scores = torch.einsum("bhtl,bsl->bhts", q_nope, kv_cache)
            attn_scores = attn_scores + torch.einsum("bhtr,bsr->bhts", q_pe, pe_cache)
            attn_scores, visible = _apply_causal_and_padding_mask(
                attn_scores,
                attention_mask,
                query_len=seq_len,
                key_len=key_len,
                past_len=past_len,
            )
            attn_probs = _softmax_with_visibility(attn_scores, visible, x.dtype)
            attn_probs = self.attn_dropout(attn_probs)
            y = torch.einsum("bhts,bsl->bhtl", attn_probs, kv_cache)
            y = torch.einsum("bhtl,hvl->bhtv", y, wkv_b[:, -self.v_head_dim :])
        y = y.transpose(1, 2).contiguous()
        y = y.view(batch_size, seq_len, self.num_heads * self.v_head_dim)
        y = self.out_proj(y)
        return self.resid_dropout(y), present_key_value


class SwiGLUMLP(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.residual_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


def build_attention_layer(config: LoopedTransformerConfig) -> nn.Module:
    if config.attention_type == "mha":
        return MHAAttention(config)
    if config.attention_type == "mla":
        return MLAAttention(config)
    raise ValueError(f"Unknown attention_type: {config.attention_type}")


CausalSelfAttention = MHAAttention
MultiHeadLatentAttention = MLAAttention


class LoopedTransformerBlock(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = build_attention_layer(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: AttentionCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, AttentionCache | None]:
        attn_output, present_key_value = self.self_attn(
            self.input_layernorm(x),
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attn_output
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_key_value


def run_stack_with_cache(
    stack: Iterable[LoopedTransformerBlock],
    x: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: tuple[AttentionCache, ...] | None = None,
    use_cache: bool = False,
    cache_index: int = 0,
) -> tuple[torch.Tensor, list[AttentionCache], int]:
    present_key_values: list[AttentionCache] = []
    for block in stack:
        if past_key_values is not None:
            if cache_index >= len(past_key_values):
                raise ValueError("past_key_values has fewer layers than this model run")
            past_key_value = past_key_values[cache_index]
        else:
            past_key_value = None
        x, present_key_value = block(
            x,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        if use_cache:
            if present_key_value is None:
                raise RuntimeError("attention block did not return a cache")
            present_key_values.append(present_key_value)
        cache_index += 1
    return x, present_key_values, cache_index

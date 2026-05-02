from __future__ import annotations

from typing import Any, Literal

from transformers import PretrainedConfig


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_probability(name: str, value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def _require_token_id(name: str, value: int | None, vocab_size: int) -> None:
    if value is None:
        return
    if not isinstance(value, int) or not 0 <= value < vocab_size:
        raise ValueError(f"{name} must be None or an integer in [0, vocab_size)")


LOSS_IMPLEMENTATIONS = {"standard", "cut_cross_entropy", "chunked_linear"}


class LoopedTransformerConfig(PretrainedConfig):
    """Configuration for 10M-class looped decoder-only Transformers.

    Architectures:
        - "vanilla": begin -> loop(shared middle) -> end.
        - "hyperloop": Hyperloop-style parallel residual streams and loop-level
          hyper-connections.
        - "stable_hres": Hyperloop with Parcae-style stable diagonal H_res.

    The default configuration is intentionally around 10M trainable parameters
    with tied embeddings:
        vocab_size=8192, hidden_size=384, three physical transformer blocks.
    """

    model_type = "looped_transformer_10m"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 8192,
        hidden_size: int = 384,
        intermediate_size: int = 1536,
        num_attention_heads: int = 6,
        num_begin_layers: int = 1,
        num_middle_layers: int = 1,
        num_end_layers: int = 1,
        num_loops: int = 4,
        num_streams: int = 4,
        max_position_embeddings: int = 1024,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        attention_dropout: float = 0.0,
        residual_dropout: float = 0.0,
        initializer_range: float = 0.02,
        architecture: Literal["vanilla", "hyperloop", "stable_hres"] = "vanilla",
        attention_type: Literal["mha", "mla"] = "mla",
        q_lora_rank: int = 128,
        kv_lora_rank: int = 128,
        qk_nope_head_dim: int = 48,
        qk_rope_head_dim: int = 16,
        v_head_dim: int = 64,
        use_stable_read_softmax: bool = True,
        stable_min_decay: float = 1e-4,
        stable_init_retention: float = 0.98,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        use_cache: bool = True,
        loss_implementation: Literal[
            "standard", "cut_cross_entropy", "chunked_linear"
        ] = "cut_cross_entropy",
        loss_chunk_size: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )

        if architecture not in {"vanilla", "hyperloop", "stable_hres"}:
            raise ValueError(
                "architecture must be one of 'vanilla', 'hyperloop', 'stable_hres'"
            )
        if attention_type not in {"mha", "mla"}:
            raise ValueError("attention_type must be 'mha' or 'mla'")
        if loss_implementation not in LOSS_IMPLEMENTATIONS:
            raise ValueError(
                "loss_implementation must be 'standard', "
                "'cut_cross_entropy', or 'chunked_linear'"
            )
        _require_positive_int("vocab_size", vocab_size)
        _require_positive_int("hidden_size", hidden_size)
        _require_positive_int("intermediate_size", intermediate_size)
        _require_positive_int("num_attention_heads", num_attention_heads)
        _require_non_negative_int("num_begin_layers", num_begin_layers)
        _require_non_negative_int("num_middle_layers", num_middle_layers)
        _require_non_negative_int("num_end_layers", num_end_layers)
        _require_positive_int("num_loops", num_loops)
        _require_positive_int("num_streams", num_streams)
        _require_positive_int("max_position_embeddings", max_position_embeddings)
        if attention_type == "mha":
            if hidden_size % num_attention_heads != 0:
                raise ValueError("hidden_size must be divisible by num_attention_heads")
            if (hidden_size // num_attention_heads) % 2 != 0:
                raise ValueError("attention head_dim must be even for RoPE")
        _require_non_negative_int("q_lora_rank", q_lora_rank)
        _require_positive_int("kv_lora_rank", kv_lora_rank)
        _require_positive_int("qk_nope_head_dim", qk_nope_head_dim)
        _require_positive_int("qk_rope_head_dim", qk_rope_head_dim)
        _require_positive_int("v_head_dim", v_head_dim)
        if qk_rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be even for RoPE")
        if rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if initializer_range <= 0:
            raise ValueError("initializer_range must be positive")
        _require_probability("attention_dropout", attention_dropout)
        _require_probability("residual_dropout", residual_dropout)
        if stable_min_decay < 0:
            raise ValueError("stable_min_decay must be non-negative")
        if not 0.0 < stable_init_retention < 1.0:
            raise ValueError("stable_init_retention must be in (0, 1)")
        _require_token_id("pad_token_id", pad_token_id, vocab_size)
        _require_token_id("bos_token_id", bos_token_id, vocab_size)
        _require_token_id("eos_token_id", eos_token_id, vocab_size)
        _require_positive_int("loss_chunk_size", loss_chunk_size)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_begin_layers = num_begin_layers
        self.num_middle_layers = num_middle_layers
        self.num_end_layers = num_end_layers
        # Effective depth used by generation/cache utilities.
        self.num_hidden_layers = num_begin_layers + (num_middle_layers * num_loops) + num_end_layers
        self.num_loops = num_loops
        self.num_streams = num_streams
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.attention_dropout = attention_dropout
        self.residual_dropout = residual_dropout
        self.initializer_range = initializer_range
        self.architecture = architecture
        self.attention_type = attention_type
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.use_stable_read_softmax = use_stable_read_softmax
        self.stable_min_decay = stable_min_decay
        self.stable_init_retention = stable_init_retention
        self.use_cache = use_cache
        self.loss_implementation = loss_implementation
        self.loss_chunk_size = loss_chunk_size

from scripts.verify_package import smoke_10m, smoke_transformers_auto_and_generate
from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM
from looped_transformers_10m.architectures import (
    HyperloopTransformerModel,
    StableHResLoopedTransformerModel,
    VanillaLoopedTransformerModel,
)
from looped_transformers_10m.layers import MLAAttention, MHAAttention, RotaryEmbedding
from looped_transformers_10m.loop_controller import _weighted_stream_sum


def _tiny_config(architecture: str) -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        architecture=architecture,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        num_loops=2,
        num_streams=2,
        max_position_embeddings=64,
    )


def test_vanilla_10m():
    result = smoke_10m("vanilla")
    assert 9_000_000 <= result["parameters"] <= 11_500_000


def test_hyperloop_10m():
    result = smoke_10m("hyperloop")
    assert 9_000_000 <= result["parameters"] <= 11_500_000


def test_stable_hres_10m():
    result = smoke_10m("stable_hres")
    assert 9_000_000 <= result["parameters"] <= 11_500_000


def test_transformers_auto_and_generate():
    result = smoke_transformers_auto_and_generate()
    assert result["auto_config"] and result["auto_model"]


def test_architecture_model_selection():
    cases = {
        "vanilla": VanillaLoopedTransformerModel,
        "hyperloop": HyperloopTransformerModel,
        "stable_hres": StableHResLoopedTransformerModel,
    }

    for architecture, expected_type in cases.items():
        model = LoopedTransformerForCausalLM(_tiny_config(architecture))
        assert isinstance(model.model, expected_type)


def test_config_rejects_invalid_rope_head_dim_early():
    import pytest

    with pytest.raises(ValueError, match="head_dim"):
        LoopedTransformerConfig(
            attention_type="mha",
            hidden_size=60,
            num_attention_heads=4,
        )


def test_mla_allows_hidden_size_not_divisible_by_heads():
    import torch

    config = LoopedTransformerConfig(
        architecture="vanilla",
        vocab_size=128,
        hidden_size=66,
        intermediate_size=132,
        num_attention_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        num_loops=1,
        max_position_embeddings=64,
    )
    model = LoopedTransformerForCausalLM(config)
    input_ids = torch.randint(3, model.config.vocab_size, (1, 6))
    out = model(input_ids=input_ids, labels=input_ids, return_logits=True)

    assert out.logits.shape == (1, 6, model.config.vocab_size)
    assert torch.isfinite(out.loss).item()


def test_config_rejects_invalid_mla_rope_head_dim_early():
    import pytest

    with pytest.raises(ValueError, match="qk_rope_head_dim"):
        LoopedTransformerConfig(qk_rope_head_dim=15)


def test_mla_allows_direct_query_projection_when_q_lora_rank_is_zero():
    import torch

    config = LoopedTransformerConfig(
        architecture="vanilla",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        q_lora_rank=0,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        num_loops=2,
        num_streams=2,
        max_position_embeddings=64,
    )
    model = LoopedTransformerForCausalLM(config)
    input_ids = torch.randint(3, model.config.vocab_size, (1, 8))
    out = model(input_ids=input_ids, labels=input_ids, return_logits=True)

    assert hasattr(model.model.begin[0].self_attn, "q_proj")
    assert not hasattr(model.model.begin[0].self_attn, "q_a_proj")
    assert out.logits.shape == (1, 8, model.config.vocab_size)
    assert torch.isfinite(out.loss).item()


def test_mha_attention_path_remains_available_for_comparison():
    import torch

    config = _tiny_config("vanilla")
    config.attention_type = "mha"
    model = LoopedTransformerForCausalLM(config)
    input_ids = torch.randint(3, model.config.vocab_size, (1, 8))
    out = model(input_ids=input_ids, labels=input_ids, return_logits=True)

    assert hasattr(model.model.begin[0].self_attn, "qkv_proj")
    assert out.logits.shape == (1, 8, model.config.vocab_size)
    assert torch.isfinite(out.loss).item()


def test_tied_pad_embedding_row_gets_no_lm_head_gradient():
    import torch

    torch.manual_seed(17)
    config = _tiny_config("vanilla")
    config.loss_implementation = "standard"
    model = LoopedTransformerForCausalLM(config)
    model.train()

    pad_token_id = model.config.pad_token_id
    input_ids = torch.randint(3, model.config.vocab_size, (2, 8))
    labels = input_ids.clone()

    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert torch.count_nonzero(input_ids.eq(pad_token_id)).item() == 0

    output = model(input_ids=input_ids, labels=labels)
    output.loss.backward()

    weight_grad = model.get_input_embeddings().weight.grad
    assert weight_grad is not None
    assert weight_grad[pad_token_id].norm().item() == 0.0
    assert weight_grad[3:].norm().item() > 0.0


def test_zero_model_pad_token_embedding_restores_step_drift():
    import torch

    from scripts.train_tiny_stories import zero_model_pad_token_embedding

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
    weight = model.get_input_embeddings().weight
    pad_token_id = model.config.pad_token_id

    weight.grad = torch.zeros_like(weight)
    weight.grad[pad_token_id].fill_(1.0)
    optimizer.step()

    assert weight[pad_token_id].norm().item() > 0.0
    zero_model_pad_token_embedding(model)
    assert weight[pad_token_id].norm().item() == 0.0


def test_load_zeros_tied_pad_embedding_row(tmp_path):
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    pad_token_id = model.config.pad_token_id
    with torch.no_grad():
        model.get_input_embeddings().weight[pad_token_id].fill_(1.0)
    model.save_pretrained(tmp_path)

    loaded = LoopedTransformerForCausalLM.from_pretrained(tmp_path)

    assert loaded.get_input_embeddings().weight[pad_token_id].norm().item() == 0.0


def test_attention_type_selects_attention_class_at_init():
    for attention_type, expected_type in {
        "mla": MLAAttention,
        "mha": MHAAttention,
    }.items():
        config = _tiny_config("vanilla")
        config.attention_type = attention_type
        model = LoopedTransformerForCausalLM(config)

        assert isinstance(model.model.begin[0].self_attn, expected_type)
        assert isinstance(model.model.middle[0].self_attn, expected_type)
        assert isinstance(model.model.end[0].self_attn, expected_type)


def test_cuda_sdpa_attention_matches_manual_fallback(monkeypatch):
    import pytest
    import torch

    import looped_transformers_10m.layers as layers

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for SDPA fast-path coverage")

    device = torch.device("cuda")
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 0, 1, 1, 1],
        ],
        device=device,
        dtype=torch.long,
    )

    for attention_type, layer_type in {
        "mla": MLAAttention,
        "mha": MHAAttention,
    }.items():
        torch.manual_seed(23)
        config = _tiny_config("vanilla")
        config.attention_type = attention_type
        fast = layer_type(config).to(device=device, dtype=torch.float16).eval()
        manual = layer_type(config).to(device=device, dtype=torch.float16).eval()
        manual.load_state_dict(fast.state_dict())
        x = torch.randn(
            2,
            7,
            config.hidden_size,
            device=device,
            dtype=torch.float16,
        )

        for mask in (None, attention_mask):
            with torch.no_grad():
                fast_out, fast_cache = fast(x, attention_mask=mask, use_cache=True)
                with monkeypatch.context() as patch:
                    patch.setattr(
                        layers,
                        "_scaled_dot_product_attention_or_none",
                        lambda *args, **kwargs: None,
                    )
                    manual_out, manual_cache = manual(
                        x,
                        attention_mask=mask,
                        use_cache=True,
                    )

            assert torch.allclose(fast_out, manual_out, atol=1e-3, rtol=1e-3)
            _assert_cache_tensors_close(fast_cache, manual_cache, atol=1e-3)

            prefix_mask = None if mask is None else mask[:, :4]
            next_mask = None if mask is None else mask[:, :5]
            with torch.no_grad():
                _, fast_prefix_cache = fast(
                    x[:, :4],
                    attention_mask=prefix_mask,
                    use_cache=True,
                )
                fast_next, _ = fast(
                    x[:, 4:5],
                    attention_mask=next_mask,
                    past_key_value=fast_prefix_cache,
                    use_cache=True,
                )
                with monkeypatch.context() as patch:
                    patch.setattr(
                        layers,
                        "_scaled_dot_product_attention_or_none",
                        lambda *args, **kwargs: None,
                    )
                    _, manual_prefix_cache = manual(
                        x[:, :4],
                        attention_mask=prefix_mask,
                        use_cache=True,
                    )
                    manual_next, _ = manual(
                        x[:, 4:5],
                        attention_mask=next_mask,
                        past_key_value=manual_prefix_cache,
                        use_cache=True,
                    )

            assert torch.allclose(fast_next, manual_next, atol=1e-3, rtol=1e-3)


def test_rotary_embedding_cache_matches_direct_computation_and_is_not_persistent():
    import torch

    cached = RotaryEmbedding(8, max_position_embeddings=8)
    direct = RotaryEmbedding(8, max_position_embeddings=0)
    direct.inv_freq.copy_(cached.inv_freq)

    for offset, seq_len in ((0, 8), (3, 4), (6, 4)):
        cached_cos, cached_sin = cached(seq_len, torch.device("cpu"), torch.float32, offset)
        direct_cos, direct_sin = direct(seq_len, torch.device("cpu"), torch.float32, offset)

        assert torch.equal(cached_cos, direct_cos)
        assert torch.equal(cached_sin, direct_sin)

    assert "cos_cached" not in cached.state_dict()
    assert "sin_cached" not in cached.state_dict()


def test_weighted_stream_sum_matches_batched_matmul_reference():
    import torch

    torch.manual_seed(31)
    weights = torch.randn(2, 5, 3, requires_grad=True)
    streams = torch.randn(2, 5, 3, 7, requires_grad=True)
    reference_weights = weights.detach().clone().requires_grad_(True)
    reference_streams = streams.detach().clone().requires_grad_(True)

    actual = _weighted_stream_sum(weights, streams)
    expected = torch.bmm(
        reference_weights.reshape(-1, 1, 3),
        reference_streams.reshape(-1, 3, 7),
    ).reshape(2, 5, 7)
    actual.square().sum().backward()
    expected.square().sum().backward()

    assert torch.equal(actual, expected)
    assert torch.allclose(weights.grad, reference_weights.grad)
    assert torch.allclose(streams.grad, reference_streams.grad)


def _cache_length(layer_cache) -> int:
    first = layer_cache[0]
    if first.dim() == 4:
        return first.size(-2)
    return first.size(1)


def _cache_numel(past_key_values) -> int:
    return sum(tensor.numel() for layer_cache in past_key_values for tensor in layer_cache)


def _assert_cache_tensors_close(left, right, atol: float = 1e-6) -> None:
    import torch

    assert len(left) == len(right)
    for left_layer, right_layer in zip(left, right):
        assert len(left_layer) == len(right_layer)
        for left_tensor, right_tensor in zip(left_layer, right_layer):
            assert left_tensor.shape == right_tensor.shape
            assert torch.allclose(left_tensor, right_tensor, atol=atol)


def _assert_cached_forward_matches_full(
    architecture: str,
    attention_type: str,
    attention_mask=None,
) -> None:
    import torch

    torch.manual_seed(11)
    config = _tiny_config(architecture)
    config.attention_type = attention_type
    model = LoopedTransformerForCausalLM(config)
    model.eval()

    input_ids = torch.randint(3, model.config.vocab_size, (2, 7))
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        input_ids = torch.tensor(
            [
                [0, 0, 5, 6, 7, 8, 9],
                [0, 4, 5, 0, 7, 8, 9],
            ],
            dtype=torch.long,
        )

    with torch.no_grad():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits

        prefill = model(
            input_ids=input_ids[:, :4],
            attention_mask=attention_mask[:, :4],
            use_cache=True,
        )
        next_from_prefill = model(
            input_ids=input_ids[:, 4:5],
            attention_mask=attention_mask[:, :5],
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )

        prefix_past_key_values = None
        for index in range(4):
            prefix_step = model(
                input_ids=input_ids[:, index : index + 1],
                attention_mask=attention_mask[:, : index + 1],
                past_key_values=prefix_past_key_values,
                use_cache=True,
            )
            prefix_past_key_values = prefix_step.past_key_values
        _assert_cache_tensors_close(prefill.past_key_values, prefix_past_key_values)

        past_key_values = None
        cached_logits = []
        for index in range(input_ids.size(1)):
            out = model(
                input_ids=input_ids[:, index : index + 1],
                attention_mask=attention_mask[:, : index + 1],
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cached_logits.append(out.logits)

    cached = torch.cat(cached_logits, dim=1)

    assert torch.allclose(next_from_prefill.logits, full[:, 4:5], atol=1e-5)
    assert torch.allclose(cached, full, atol=1e-5)
    assert len(past_key_values) == config.num_hidden_layers
    assert all(_cache_length(layer_cache) == input_ids.size(1) for layer_cache in past_key_values)

    first_layer = past_key_values[0]
    if attention_type == "mla":
        assert first_layer[0].shape[-1] == config.kv_lora_rank
        assert first_layer[1].shape[-1] == config.qk_rope_head_dim
    else:
        assert first_layer[0].shape[1] == config.num_attention_heads


def test_mla_kv_cache_matches_full_forward_for_all_architectures():
    for architecture in ("vanilla", "hyperloop", "stable_hres"):
        _assert_cached_forward_matches_full(architecture, "mla")


def test_mha_kv_cache_matches_full_forward_for_comparison_path():
    _assert_cached_forward_matches_full("vanilla", "mha")


def test_mla_kv_cache_matches_full_forward_with_padding_mask():
    import torch

    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1],
            [0, 1, 1, 0, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    for architecture in ("vanilla", "hyperloop", "stable_hres"):
        _assert_cached_forward_matches_full(architecture, "mla", attention_mask)


def test_mla_kv_cache_matches_full_forward_with_chunked_decode():
    import torch

    torch.manual_seed(13)
    config = _tiny_config("vanilla")
    model = LoopedTransformerForCausalLM(config)
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (2, 8))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits
        prefill = model(
            input_ids=input_ids[:, :3],
            attention_mask=attention_mask[:, :3],
            use_cache=True,
        )
        chunk = model(
            input_ids=input_ids[:, 3:5],
            attention_mask=attention_mask[:, :5],
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )

    assert torch.allclose(chunk.logits, full[:, 3:5], atol=1e-5)
    assert all(_cache_length(layer_cache) == 5 for layer_cache in chunk.past_key_values)


def test_mla_cache_uses_latent_storage_not_expanded_kv():
    import torch

    input_ids = torch.randint(3, 128, (2, 5))
    attention_mask = torch.ones_like(input_ids)

    mla_config = _tiny_config("vanilla")
    mha_config = _tiny_config("vanilla")
    mha_config.attention_type = "mha"

    mla = LoopedTransformerForCausalLM(mla_config).eval()
    mha = LoopedTransformerForCausalLM(mha_config).eval()

    with torch.no_grad():
        mla_cache = mla(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        ).past_key_values
        mha_cache = mha(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        ).past_key_values

    batch_size, seq_len = input_ids.shape
    layers = mla_config.num_hidden_layers
    mla_dims_per_token_layer = _cache_numel(mla_cache) // (batch_size * seq_len * layers)
    mha_dims_per_token_layer = _cache_numel(mha_cache) // (batch_size * seq_len * layers)

    assert mla_dims_per_token_layer == mla_config.kv_lora_rank + mla_config.qk_rope_head_dim
    assert mha_dims_per_token_layer == 2 * mha_config.hidden_size
    assert mla_dims_per_token_layer < mha_dims_per_token_layer


def test_cached_forward_rejects_short_attention_mask():
    import pytest
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 5))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        prefill = model(
            input_ids=input_ids[:, :4],
            attention_mask=attention_mask[:, :4],
            use_cache=True,
        )

    with pytest.raises(ValueError, match="attention_mask length"):
        model(
            input_ids=input_ids[:, 4:5],
            attention_mask=attention_mask[:, 4:5],
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )


def test_vanilla_kv_cache_respects_loop_override():
    import torch

    config = _tiny_config("vanilla")
    model = LoopedTransformerForCausalLM(config)
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 6))
    attention_mask = torch.ones_like(input_ids)
    override_loops = config.num_loops + 1

    with torch.no_grad():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_loops=override_loops,
            use_cache=False,
        ).logits

        past_key_values = None
        cached_logits = []
        for index in range(input_ids.size(1)):
            out = model(
                input_ids=input_ids[:, index : index + 1],
                attention_mask=attention_mask[:, : index + 1],
                num_loops=override_loops,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cached_logits.append(out.logits)

    cached = torch.cat(cached_logits, dim=1)
    expected_layers = config.num_begin_layers + config.num_middle_layers * override_loops + config.num_end_layers

    assert torch.allclose(cached, full, atol=1e-5)
    assert len(past_key_values) == expected_layers
    assert all(_cache_length(layer_cache) == input_ids.size(1) for layer_cache in past_key_values)


def test_num_loops_override_rejects_non_integer_values():
    import pytest
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    input_ids = torch.randint(3, model.config.vocab_size, (1, 4))

    for value in (1.9, "2", True):
        with pytest.raises(ValueError, match="num_loops must be a positive integer"):
            model(input_ids=input_ids, num_loops=value)


def test_kv_cache_rejects_layer_count_mismatch():
    import pytest
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 5))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        prefill = model(
            input_ids=input_ids[:, :4],
            attention_mask=attention_mask[:, :4],
            use_cache=True,
        )

    with pytest.raises(ValueError, match="fewer layers"):
        model(
            input_ids=input_ids[:, 4:5],
            attention_mask=attention_mask[:, :5],
            past_key_values=prefill.past_key_values[:-1],
            use_cache=True,
        )

    with pytest.raises(ValueError, match="more layers"):
        model(
            input_ids=input_ids[:, 4:5],
            attention_mask=attention_mask[:, :5],
            past_key_values=prefill.past_key_values + prefill.past_key_values[:1],
            use_cache=True,
        )


def test_kv_cache_supports_multiple_physical_layers():
    import torch

    config = _tiny_config("vanilla")
    config.num_begin_layers = 2
    config.num_middle_layers = 2
    config.num_end_layers = 2
    config.num_loops = 3
    config.num_hidden_layers = 10
    model = LoopedTransformerForCausalLM(config)
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 6))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits

        past_key_values = None
        cached_logits = []
        for index in range(input_ids.size(1)):
            out = model(
                input_ids=input_ids[:, index : index + 1],
                attention_mask=attention_mask[:, : index + 1],
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            cached_logits.append(out.logits)

    cached = torch.cat(cached_logits, dim=1)

    assert torch.allclose(cached, full, atol=1e-5)
    assert len(past_key_values) == config.num_hidden_layers
    assert all(_cache_length(layer_cache) == input_ids.size(1) for layer_cache in past_key_values)


def test_generate_uses_kv_cache_after_prefill():
    import types

    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    original_forward = model.forward
    calls = []

    def recording_forward(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids")
        calls.append(
            {
                "input_len": int(input_ids.shape[1]),
                "has_past": kwargs.get("past_key_values") is not None,
            }
        )
        return original_forward(*args, **kwargs)

    model.forward = types.MethodType(recording_forward, model)
    input_ids = torch.randint(3, model.config.vocab_size, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=model.config.pad_token_id,
            eos_token_id=None,
        )

    assert generated.shape == (1, 7)
    assert calls[0] == {"input_len": 4, "has_past": False}
    assert all(call == {"input_len": 1, "has_past": True} for call in calls[1:])


def test_beam_generate_reorders_tuple_kv_cache():
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    input_ids = torch.randint(3, model.config.vocab_size, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=3,
            num_beams=2,
            do_sample=False,
            pad_token_id=model.config.pad_token_id,
            eos_token_id=None,
        )

    assert generated.shape == (1, 7)


def test_generate_suppresses_config_pad_token_by_default():
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    pad_token_id = model.config.pad_token_id
    input_ids = torch.randint(3, model.config.vocab_size, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    assert model.generation_config.suppress_tokens == [pad_token_id]

    cases = [
        {"do_sample": False},
        {"do_sample": True, "top_k": 0},
        {"num_beams": 2, "do_sample": False},
    ]
    for generate_kwargs in cases:
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=1,
                pad_token_id=pad_token_id,
                eos_token_id=None,
                return_dict_in_generate=True,
                output_scores=True,
                **generate_kwargs,
            )

        pad_scores = output.scores[0][:, pad_token_id]
        assert torch.isneginf(pad_scores).all()


def test_generate_can_explicitly_allow_pad_token():
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    model.eval()
    pad_token_id = model.config.pad_token_id
    input_ids = torch.randint(3, model.config.vocab_size, (1, 4))
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=pad_token_id,
            eos_token_id=None,
            suppress_tokens=None,
            return_dict_in_generate=True,
            output_scores=True,
        )

    pad_scores = output.scores[0][:, pad_token_id]
    assert not torch.isneginf(pad_scores).any()


def test_generation_config_keeps_eos_when_pad_is_eos():
    config = _tiny_config("vanilla")
    config.pad_token_id = config.eos_token_id
    model = LoopedTransformerForCausalLM(config)

    assert model.generation_config.suppress_tokens is None


def test_infer_pad_suppression_skips_pad_when_it_is_eos():
    from scripts.infer import apply_pad_suppression, pad_suppress_tokens

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 2

    tokenizer = Tokenizer()

    assert pad_suppress_tokens(tokenizer, True) == [0]
    assert pad_suppress_tokens(tokenizer, False) is None

    tokenizer.eos_token_id = 0
    assert pad_suppress_tokens(tokenizer, True) is None

    generate_kwargs = {}
    apply_pad_suppression(generate_kwargs, tokenizer, True)
    assert "suppress_tokens" not in generate_kwargs

    apply_pad_suppression(generate_kwargs, tokenizer, False)
    assert generate_kwargs["suppress_tokens"] is None


def test_infer_context_budget_errors_on_long_prompt():
    import pytest
    import torch

    from scripts.infer import apply_context_budget

    input_ids = torch.tensor([[1, 4, 5, 6]])
    attention_mask = torch.ones_like(input_ids)

    with pytest.raises(ValueError, match="context budget"):
        apply_context_budget(
            input_ids,
            attention_mask,
            max_new_tokens=2,
            max_context_tokens=5,
            truncate_prompt="error",
            bos_token_id=1,
        )


def test_infer_prompt_truncation_policies():
    import torch

    from scripts.infer import apply_context_budget

    input_ids = torch.tensor([[1, 4, 5, 6, 7]])
    attention_mask = torch.ones_like(input_ids)

    left_ids, left_mask = apply_context_budget(
        input_ids,
        attention_mask,
        max_new_tokens=2,
        max_context_tokens=5,
        truncate_prompt="left",
        bos_token_id=1,
    )
    right_ids, right_mask = apply_context_budget(
        input_ids,
        attention_mask,
        max_new_tokens=2,
        max_context_tokens=5,
        truncate_prompt="right",
        bos_token_id=1,
    )

    assert left_ids.tolist() == [[1, 6, 7]]
    assert left_mask.tolist() == [[1, 1, 1]]
    assert right_ids.tolist() == [[1, 4, 5]]
    assert right_mask.tolist() == [[1, 1, 1]]


def test_infer_encode_prompt_avoids_duplicate_bos():
    import torch

    from scripts.infer import encode_prompt

    class Tokenizer:
        bos_token_id = 1

        def __call__(self, prompt, add_special_tokens, return_tensors):
            del prompt
            assert add_special_tokens is False
            assert return_tensors == "pt"
            input_ids = torch.tensor([[1, 4, 5]])
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }

    inputs = encode_prompt(
        Tokenizer(),
        "ignored",
        torch.device("cpu"),
        max_new_tokens=1,
        max_context_tokens=4,
        truncate_prompt="error",
    )

    assert inputs["input_ids"].tolist() == [[1, 4, 5]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1]]


def test_infer_resolves_default_context_from_smallest_usable_limit():
    from scripts.infer import resolve_max_context_tokens

    class Tokenizer:
        model_max_length = 16

    class Config:
        max_position_embeddings = 64

    assert resolve_max_context_tokens(None, Tokenizer(), Config()) == 16
    assert resolve_max_context_tokens(32, Tokenizer(), Config()) == 32


def test_hyperconnection_controllers_only_register_active_architecture():
    hyperloop = LoopedTransformerForCausalLM(_tiny_config("hyperloop")).model.controller
    assert hasattr(hyperloop, "hyper_proj")
    assert not hasattr(hyperloop, "stable_proj")

    stable = LoopedTransformerForCausalLM(_tiny_config("stable_hres")).model.controller
    assert hasattr(stable, "stable_proj")
    assert not hasattr(stable, "hyper_proj")


def _loop_stream_diffs(model, input_ids):
    import torch

    core = model.model
    x, _, _, _ = core._prepare_hidden_states_with_cache(input_ids, None, False, None, False)
    batch_size, seq_len, hidden_size = x.shape
    y = x.unsqueeze(2).expand(
        batch_size, seq_len, core.config.num_streams, hidden_size
    ).contiguous()

    diffs = []
    with torch.no_grad():
        for loop_index in range(core.config.num_loops):
            y = getattr(core.controller, core.update_method_name)(
                y, core.middle, None, loop_index
            )
            diffs.append((y - y[:, :, :1, :]).abs().max().item())
    return diffs


def _row_spread(tensor):
    return (tensor - tensor[:1]).abs().max().item()


def test_hyperconnection_streams_diverge_from_duplicate_input():
    import torch

    for architecture in ("hyperloop", "stable_hres"):
        torch.manual_seed(0)
        model = LoopedTransformerForCausalLM(_tiny_config(architecture))
        input_ids = torch.randint(3, model.config.vocab_size, (2, 16))

        assert max(_loop_stream_diffs(model, input_ids)) > 1e-6


def test_hyperconnection_controller_rows_receive_distinct_gradients():
    import torch

    for architecture in ("hyperloop", "stable_hres"):
        torch.manual_seed(1)
        model = LoopedTransformerForCausalLM(_tiny_config(architecture))
        input_ids = torch.randint(3, model.config.vocab_size, (2, 16))
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()

        controller = model.model.controller
        n = model.config.num_streams
        if architecture == "hyperloop":
            grad = controller.hyper_proj[0].weight.grad
            grads = [
                grad[:n],
                grad[n : 2 * n],
                grad[2 * n : 3 * n],
            ]
        else:
            grad = controller.stable_proj[0].weight.grad
            grads = [
                grad[:n],
                grad[n : 2 * n],
                grad[2 * n : 3 * n],
                grad[3 * n : 4 * n],
            ]

        assert any(_row_spread(grad) > 0 for grad in grads)


def test_hyperloop_gate_alpha_does_not_scale_projection_bias():
    import torch
    import torch.nn.functional as F

    from looped_transformers_10m.layers import rms_norm_function

    model = LoopedTransformerForCausalLM(_tiny_config("hyperloop"))
    controller = model.model.controller
    projection = controller.hyper_proj[0]
    config = model.config
    n = config.num_streams
    batch_size = 2
    seq_len = 3

    y = torch.arange(
        batch_size * seq_len * n * config.hidden_size,
        dtype=torch.float32,
    ).reshape(batch_size, seq_len, n, config.hidden_size)
    y = y / y.numel()

    with torch.no_grad():
        projection.weight.fill_(0.01)
        projection.bias.copy_(torch.tensor([-1.0, 0.5, -0.25, 0.75, 0.4, -0.8]))
        controller.alpha_pre[0].fill_(2.0)
        controller.alpha_post[0].fill_(0.5)
        controller.alpha_res[0].fill_(1.5)
        controller.loop_pos.zero_()

    actual = controller.hyperloop_update(y, (), None, loop_index=0)

    z = rms_norm_function(y.flatten(2), config.rms_norm_eps)
    pre_logits, post_logits, res_logits = F.linear(z, projection.weight, None).chunk(
        3,
        dim=-1,
    )
    pre_bias, post_bias, res_bias = projection.bias.chunk(3, dim=0)

    h_pre = torch.sigmoid(controller.alpha_pre[0] * pre_logits + pre_bias)
    h_post = 2.0 * torch.sigmoid(controller.alpha_post[0] * post_logits + post_bias)
    h_res = torch.sigmoid(controller.alpha_res[0] * res_logits + res_bias)
    expected_x = torch.bmm(
        h_pre.reshape(-1, 1, n),
        y.reshape(-1, n, config.hidden_size),
    ).reshape(batch_size, seq_len, config.hidden_size)
    expected = h_res.unsqueeze(-1) * y + h_post.unsqueeze(-1) * expected_x.unsqueeze(2)

    legacy_pre, legacy_post, legacy_res = projection(z).chunk(3, dim=-1)
    legacy_h_pre = torch.sigmoid(controller.alpha_pre[0] * legacy_pre)
    legacy_h_post = 2.0 * torch.sigmoid(controller.alpha_post[0] * legacy_post)
    legacy_h_res = torch.sigmoid(controller.alpha_res[0] * legacy_res)
    legacy_x = torch.bmm(
        legacy_h_pre.reshape(-1, 1, n),
        y.reshape(-1, n, config.hidden_size),
    ).reshape(batch_size, seq_len, config.hidden_size)
    legacy = legacy_h_res.unsqueeze(-1) * y + legacy_h_post.unsqueeze(-1) * legacy_x.unsqueeze(2)

    assert torch.allclose(actual, expected)
    assert not torch.allclose(actual, legacy)


def test_hyperconnection_loop_override_is_rejected():
    import pytest
    import torch

    for architecture in ("hyperloop", "stable_hres"):
        model = LoopedTransformerForCausalLM(_tiny_config(architecture))
        input_ids = torch.randint(3, model.config.vocab_size, (1, 8))

        with pytest.raises(ValueError, match="loop-specific controller"):
            model(input_ids=input_ids, num_loops=model.config.num_loops + 1)


def test_chunked_linear_cross_entropy_matches_standard_loss_and_grads():
    import torch
    import torch.nn.functional as F

    from looped_transformers_10m.losses import chunked_linear_cross_entropy

    torch.manual_seed(3)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    weight = torch.randn(11, 8, requires_grad=True)
    labels = torch.randint(0, 11, (2, 5))
    labels[0, 2] = -100

    expected_hidden = hidden.detach().clone().requires_grad_(True)
    expected_weight = weight.detach().clone().requires_grad_(True)
    expected_logits = expected_hidden[..., :-1, :] @ expected_weight.T
    expected = F.cross_entropy(
        expected_logits.reshape(-1, expected_weight.size(0)).float(),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
    )

    actual = chunked_linear_cross_entropy(
        hidden,
        weight,
        labels,
        ignore_index=-100,
        shift=1,
        chunk_size=3,
    )
    actual_sum = chunked_linear_cross_entropy(
        hidden.detach(),
        weight.detach(),
        labels,
        ignore_index=-100,
        shift=1,
        chunk_size=3,
        reduction="sum",
    )

    expected.backward()
    actual.backward()

    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(
        actual_sum,
        expected * labels[..., 1:].ne(-100).sum(),
        atol=1e-6,
    )
    assert torch.allclose(hidden.grad, expected_hidden.grad, atol=1e-6)
    assert torch.allclose(weight.grad, expected_weight.grad, atol=1e-6)


def test_chunked_linear_model_loss_matches_standard_and_keeps_eval_logits():
    import torch

    torch.manual_seed(4)
    standard_config = _tiny_config("vanilla")
    standard_config.loss_implementation = "standard"
    chunked_config = _tiny_config("vanilla")
    chunked_config.loss_implementation = "chunked_linear"
    chunked_config.loss_chunk_size = 5

    standard = LoopedTransformerForCausalLM(standard_config)
    chunked = LoopedTransformerForCausalLM(chunked_config)
    chunked.load_state_dict(standard.state_dict())

    input_ids = torch.randint(3, standard.config.vocab_size, (2, 9))
    standard_loss = standard(input_ids=input_ids, labels=input_ids).loss
    chunked.train()
    chunked_output = chunked(input_ids=input_ids, labels=input_ids)

    assert chunked_output.logits is None
    assert torch.allclose(chunked_output.loss, standard_loss, atol=1e-6)

    chunked.eval()
    eval_output = chunked(input_ids=input_ids, labels=input_ids)

    assert eval_output.logits.shape == (2, 9, chunked.config.vocab_size)
    assert torch.allclose(eval_output.loss, standard_loss, atol=1e-6)


def test_model_loss_reduction_sum_matches_standard_token_sum():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(41)
    config = _tiny_config("vanilla")
    config.loss_implementation = "standard"
    input_ids = torch.randint(3, config.vocab_size, (2, 7))
    labels = input_ids.clone()
    labels[0, -2] = -100
    model = LoopedTransformerForCausalLM(config)

    output = model(input_ids=input_ids, labels=labels, loss_reduction="sum")
    logits = output.logits
    expected = F.cross_entropy(
        logits[..., :-1, :].reshape(-1, config.vocab_size),
        labels[..., 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )

    assert torch.allclose(output.loss, expected, atol=1e-5)


def test_model_loss_rejects_label_shape_mismatches_for_all_implementations():
    import pytest
    import torch

    torch.manual_seed(42)
    input_ids = torch.randint(3, 23, (2, 6))
    mismatched_labels = (
        torch.randint(0, 23, (2, 8)),
        torch.randint(0, 23, (2, 4)),
        torch.randint(0, 23, (1, 11)),
        torch.randint(0, 23, (5, 3)),
    )
    for loss_implementation in ("standard", "cut_cross_entropy", "chunked_linear"):
        config = _tiny_config("vanilla")
        config.loss_implementation = loss_implementation
        config.loss_chunk_size = 2
        model = LoopedTransformerForCausalLM(config)
        for labels in mismatched_labels:
            for reduction in ("mean", "sum"):
                with pytest.raises(
                    ValueError,
                    match="labels shape must match input_ids shape",
                ):
                    model(
                        input_ids=input_ids,
                        labels=labels,
                        loss_reduction=reduction,
                    )


def test_loss_helpers_reject_hidden_label_shape_mismatches():
    import pytest
    import torch

    from looped_transformers_10m.losses import (
        chunked_linear_cross_entropy,
        cut_cross_entropy_loss,
    )

    hidden = torch.randn(2, 6, 8, requires_grad=True)
    weight = torch.randn(23, 8, requires_grad=True)
    mismatched_labels = (
        torch.randint(0, 23, (2, 8)),
        torch.randint(0, 23, (2, 4)),
        torch.randint(0, 23, (1, 13)),
        torch.randint(0, 23, (5, 3)),
    )
    for labels in mismatched_labels:
        for reduction in ("mean", "sum"):
            with pytest.raises(ValueError, match="expects labels shape"):
                cut_cross_entropy_loss(
                    hidden,
                    weight,
                    labels,
                    shift=1,
                    reduction=reduction,
                )
            with pytest.raises(ValueError, match="expects labels shape"):
                chunked_linear_cross_entropy(
                    hidden,
                    weight,
                    labels,
                    shift=1,
                    chunk_size=2,
                    reduction=reduction,
                )


def test_model_loss_rejects_zero_valid_causal_tokens_for_all_implementations():
    import pytest
    import torch

    cases = (
        (torch.tensor([[1, 2, 3, 4]]), torch.full((1, 4), -100)),
        (torch.tensor([[1]]), torch.tensor([[1]])),
    )
    for loss_implementation in ("standard", "cut_cross_entropy", "chunked_linear"):
        config = _tiny_config("vanilla")
        config.loss_implementation = loss_implementation
        config.loss_chunk_size = 2
        model = LoopedTransformerForCausalLM(config)
        for input_ids, labels in cases:
            for reduction in ("mean", "sum"):
                with pytest.raises(
                    ValueError,
                    match="causal LM loss requires at least one non-ignored label",
                ):
                    model(
                        input_ids=input_ids,
                        labels=labels,
                        loss_reduction=reduction,
                    )


def test_model_loss_validation_can_be_skipped_for_trusted_batches():
    import torch

    config = _tiny_config("vanilla")
    config.loss_implementation = "standard"
    model = LoopedTransformerForCausalLM(config)
    input_ids = torch.tensor([[1, 2, 3, 4]])

    checked = model(input_ids=input_ids, labels=input_ids, loss_reduction="sum")
    trusted = model(
        input_ids=input_ids,
        labels=input_ids,
        loss_reduction="sum",
        validate_labels=False,
    )

    assert torch.equal(checked.loss, trusted.loss)

    ignored = torch.full_like(input_ids, -100)
    skipped = model(
        input_ids=input_ids,
        labels=ignored,
        loss_reduction="sum",
        validate_labels=False,
    )
    assert skipped.loss.item() == 0.0


def test_loss_helpers_reject_zero_valid_labels():
    import pytest
    import torch

    from looped_transformers_10m.losses import (
        chunked_linear_cross_entropy,
        cut_cross_entropy_loss,
    )

    weight = torch.randn(11, 8, requires_grad=True)
    cases = (
        (torch.randn(1, 4, 8, requires_grad=True), torch.full((1, 4), -100)),
        (torch.randn(1, 1, 8, requires_grad=True), torch.tensor([[1]])),
    )
    for hidden, labels in cases:
        for reduction in ("mean", "sum"):
            with pytest.raises(ValueError, match="non-ignored label"):
                cut_cross_entropy_loss(
                    hidden,
                    weight,
                    labels,
                    shift=1,
                    reduction=reduction,
                )
            with pytest.raises(ValueError, match="non-ignored label"):
                chunked_linear_cross_entropy(
                    hidden,
                    weight,
                    labels,
                    shift=1,
                    chunk_size=2,
                    reduction=reduction,
                )


def test_model_loss_with_mixed_ignored_labels_has_finite_grads():
    import torch

    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[1, -100, 3, -100]])
    for loss_implementation in ("standard", "cut_cross_entropy", "chunked_linear"):
        config = _tiny_config("vanilla")
        config.loss_implementation = loss_implementation
        config.loss_chunk_size = 2
        model = LoopedTransformerForCausalLM(config)
        for reduction in ("mean", "sum"):
            model.zero_grad(set_to_none=True)
            output = model(
                input_ids=input_ids,
                labels=labels,
                loss_reduction=reduction,
            )
            assert output.loss is not None
            assert torch.isfinite(output.loss).item()
            output.loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads
            assert all(torch.isfinite(grad).all().item() for grad in grads)


def test_cut_cross_entropy_model_loss_matches_standard_and_keeps_eval_logits():
    import torch

    torch.manual_seed(5)
    standard_config = _tiny_config("vanilla")
    standard_config.loss_implementation = "standard"
    cce_config = _tiny_config("vanilla")
    cce_config.loss_implementation = "cut_cross_entropy"

    standard = LoopedTransformerForCausalLM(standard_config)
    cce = LoopedTransformerForCausalLM(cce_config)
    cce.load_state_dict(standard.state_dict())

    input_ids = torch.randint(3, standard.config.vocab_size, (2, 9))
    standard_loss = standard(input_ids=input_ids, labels=input_ids).loss
    cce.train()
    cce_output = cce(input_ids=input_ids, labels=input_ids)

    assert cce_output.logits is None
    assert torch.allclose(cce_output.loss, standard_loss, atol=1e-5)

    cce.eval()
    eval_output = cce(input_ids=input_ids, labels=input_ids)

    assert eval_output.logits.shape == (2, 9, cce.config.vocab_size)
    assert torch.allclose(eval_output.loss, standard_loss, atol=1e-5)


def test_cut_cross_entropy_all_valid_fast_path_matches_compact_cuda():
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for torch.compile all-valid fast path")

    from looped_transformers_10m.losses import cut_cross_entropy_loss

    torch.manual_seed(51)
    hidden = torch.randn(2, 7, 16, device="cuda", requires_grad=True)
    weight = torch.randn(23, 16, device="cuda", requires_grad=True)
    labels = torch.randint(0, 23, (2, 7), device="cuda")

    expected_hidden = hidden.detach().clone().requires_grad_(True)
    expected_weight = weight.detach().clone().requires_grad_(True)

    expected = cut_cross_entropy_loss(
        expected_hidden,
        expected_weight,
        labels,
        shift=1,
        reduction="sum",
    )
    actual = cut_cross_entropy_loss(
        hidden,
        weight,
        labels,
        shift=1,
        reduction="sum",
        _assume_all_valid=True,
    )

    expected.backward()
    actual.backward()

    assert torch.equal(actual, expected)
    assert torch.equal(hidden.grad, expected_hidden.grad)
    assert torch.equal(weight.grad, expected_weight.grad)


def test_return_dict_false_omits_none_logits_for_memory_saving_loss():
    import torch

    config = _tiny_config("vanilla")
    config.loss_implementation = "cut_cross_entropy"
    model = LoopedTransformerForCausalLM(config)
    model.train()
    input_ids = torch.randint(3, config.vocab_size, (2, 6))

    output = model(input_ids=input_ids, labels=input_ids, return_dict=False)

    assert output
    assert all(value is not None for value in output)
    assert output[0].ndim == 0


def test_vanilla_loop_override_remains_available():
    import torch

    model = LoopedTransformerForCausalLM(_tiny_config("vanilla"))
    input_ids = torch.randint(3, model.config.vocab_size, (1, 8))
    out = model(input_ids=input_ids, num_loops=model.config.num_loops + 1)

    assert out.logits.shape == (1, 8, model.config.vocab_size)


def test_hf_tiny_stories_batching_pipeline(tmp_path):
    from itertools import chain

    from datasets import Dataset

    from scripts.train_tiny_stories import (
        build_lm_dataset,
        make_dataloader,
        train_byte_level_bpe_tokenizer,
    )

    dataset = Dataset.from_dict(
        {
            "text": [
                "Once upon a time, a small robot learned to read stories.",
                "The little bird found a bright red button near the tree.",
            ]
            * 8
        }
    )
    tokenizer = train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )

    def tokenize_examples(examples):
        tokenized = tokenizer(
            ["" if text is None else str(text) for text in examples["text"]],
            add_special_tokens=True,
            return_attention_mask=True,
            truncation=False,
        )
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        }

    tokenized_dataset = dataset.map(
        tokenize_examples,
        batched=True,
        batch_size=4,
        remove_columns=dataset.column_names,
    )
    reference_input_ids = list(chain.from_iterable(tokenized_dataset["input_ids"]))
    reference_attention_mask = list(
        chain.from_iterable(tokenized_dataset["attention_mask"])
    )
    total_length = (len(reference_input_ids) // 16) * 16
    reference_blocks = [
        {
            "input_ids": reference_input_ids[index : index + 16],
            "attention_mask": reference_attention_mask[index : index + 16],
            "labels": reference_input_ids[index : index + 16],
        }
        for index in range(0, total_length, 16)
    ]
    old_batch_local_block_count = 0
    for index in range(0, len(tokenized_dataset), 4):
        batch_input_ids = list(
            chain.from_iterable(tokenized_dataset[index : index + 4]["input_ids"])
        )
        old_batch_local_block_count += len(batch_input_ids) // 16

    lm_dataset = build_lm_dataset(
        dataset,
        tokenizer,
        "text",
        seq_len=16,
        preprocessing_num_workers=None,
        preprocessing_batch_size=4,
        split_label="test",
    )
    assert len(lm_dataset) == len(reference_blocks)
    assert len(lm_dataset) >= old_batch_local_block_count
    for actual, expected in zip(lm_dataset, reference_blocks):
        assert actual["input_ids"].tolist() == expected["input_ids"]
        assert actual["attention_mask"].tolist() == expected["attention_mask"]
        assert actual["labels"].tolist() == expected["labels"]

    dataloader = make_dataloader(
        lm_dataset,
        batch_size=2,
        shuffle=False,
        seed=0,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
        prefetch_factor=2,
    )
    batch = next(iter(dataloader))

    assert batch["input_ids"].shape == (2, 16)
    assert batch["attention_mask"].shape == (2, 16)
    assert batch["labels"].shape == (2, 16)


def test_tokenizer_ids_sync_to_config_and_saved_checkpoint(tmp_path):
    import json

    from datasets import Dataset

    from scripts.train_tiny_stories import (
        sync_config_with_tokenizer,
        train_byte_level_bpe_tokenizer,
    )

    dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    tokenizer = train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    config = _tiny_config("vanilla")
    config.vocab_size = 512

    sync_config_with_tokenizer(config, tokenizer)
    model = LoopedTransformerForCausalLM(config)
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "model")
    saved_config = json.loads((tmp_path / "model" / "config.json").read_text())

    assert config.vocab_size == len(tokenizer)
    assert saved_config["vocab_size"] == len(tokenizer)
    assert saved_config["pad_token_id"] == tokenizer.pad_token_id
    assert saved_config["bos_token_id"] == tokenizer.bos_token_id
    assert saved_config["eos_token_id"] == tokenizer.eos_token_id


def test_strict_tokenizer_vocab_size_rejects_mismatch(tmp_path):
    from argparse import Namespace

    import pytest
    from datasets import Dataset

    from scripts.train_tiny_stories import (
        load_or_train_tokenizer,
        train_byte_level_bpe_tokenizer,
    )

    dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    tokenizer_dir = tmp_path / "tokenizer"
    train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tokenizer_dir,
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    args = Namespace(
        tokenizer_name_or_path=None,
        tokenizer_dir=tokenizer_dir,
        tokenizer_vocab_size=None,
        preprocessing_batch_size=4,
        tokenizer_train_examples=None,
        seq_len=16,
        strict_tokenizer_vocab_size=True,
    )
    config = _tiny_config("vanilla")
    config.vocab_size = 512

    with pytest.raises(ValueError, match="strict-tokenizer-vocab-size"):
        load_or_train_tokenizer(dataset, "text", args, config)


def test_config_file_loads_and_explicit_cli_overrides(tmp_path):
    from argparse import Namespace

    from scripts.train_tiny_stories import load_training_config

    config = _tiny_config("vanilla")
    config.loss_implementation = "standard"
    config.loss_chunk_size = 7
    config.to_json_file(str(tmp_path / "config.json"))

    args = Namespace(
        config_name_or_path=str(tmp_path / "config.json"),
        architecture="stable_hres",
        loss_implementation="cut_cross_entropy",
        loss_chunk_size=1024,
        _provided_cli_options=set(),
    )
    loaded = load_training_config(args)

    assert loaded.architecture == "vanilla"
    assert loaded.loss_implementation == "standard"
    assert loaded.loss_chunk_size == 7
    assert args.architecture == "vanilla"

    args = Namespace(
        config_name_or_path=str(tmp_path / "config.json"),
        architecture="hyperloop",
        loss_implementation="chunked_linear",
        loss_chunk_size=5,
        _provided_cli_options={
            "--architecture",
            "--loss-implementation",
            "--loss-chunk-size",
        },
    )
    loaded = load_training_config(args)

    assert loaded.architecture == "hyperloop"
    assert loaded.loss_implementation == "chunked_linear"
    assert loaded.loss_chunk_size == 5


def test_processed_lm_dataset_cache_loads_from_disk(tmp_path, monkeypatch):
    from datasets import Dataset

    import scripts.train_tiny_stories as train_script

    dataset = Dataset.from_dict(
        {
            "text": [
                "A tiny robot read a small story.",
                "The red bird sat near the tree.",
            ]
            * 8
        }
    )
    tokenizer = train_script.train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    metadata = train_script.build_lm_dataset_cache_metadata(
        dataset,
        tokenizer,
        "text",
        seq_len=16,
        preprocessing_num_workers=None,
        preprocessing_batch_size=4,
        split_label="train",
        max_examples=None,
    )
    cache_path = train_script.resolve_lm_dataset_cache_path(
        tmp_path / "processed",
        metadata,
    )

    first = train_script.load_or_build_lm_dataset(
        dataset,
        tokenizer,
        "text",
        seq_len=16,
        preprocessing_num_workers=None,
        preprocessing_batch_size=4,
        split_label="train",
        processed_data_dir=tmp_path / "processed",
        use_processed_cache=True,
        max_examples=None,
    )

    assert (cache_path / "state.json").exists()
    assert (cache_path / train_script.PROCESSED_DATASET_METADATA_NAME).exists()

    def fail_build(*args, **kwargs):
        raise AssertionError("processed cache was not reused")

    monkeypatch.setattr(train_script, "build_lm_dataset", fail_build)
    second = train_script.load_or_build_lm_dataset(
        dataset,
        tokenizer,
        "text",
        seq_len=16,
        preprocessing_num_workers=None,
        preprocessing_batch_size=4,
        split_label="train",
        processed_data_dir=tmp_path / "processed",
        use_processed_cache=True,
        max_examples=None,
    )

    assert len(second) == len(first)
    assert second[0]["input_ids"].tolist() == first[0]["input_ids"].tolist()


def test_tiny_stories_download_uses_default_dataset_cache(tmp_path, monkeypatch):
    from datasets import Dataset, DatasetDict

    import scripts.train_tiny_stories as train_script

    def fake_load_dataset(dataset_id, **kwargs):
        assert dataset_id == train_script.DATASET_ID
        assert "cache_dir" not in kwargs
        return DatasetDict(
            {
                "train": Dataset.from_dict({"text": ["one story"]}),
                "validation": Dataset.from_dict({"text": ["another story"]}),
            }
        )

    monkeypatch.setattr(train_script, "load_dataset", fake_load_dataset)

    dataset_path = tmp_path / "tiny_stories"
    dataset = train_script.load_or_download_tiny_stories(dataset_path)

    assert set(dataset.keys()) == {"train", "validation"}
    assert (dataset_path / "dataset_dict.json").exists()


def test_training_lr_scheduler_warmup():
    import torch

    from scripts.train_tiny_stories import build_lr_scheduler

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = build_lr_scheduler(
        optimizer,
        scheduler_type="linear",
        warmup_steps=2,
        max_steps=4,
    )

    values = []
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        values.append(scheduler.get_last_lr()[0])

    assert values[0] > 0
    assert values[1] >= values[0]
    assert values[-1] == 0


def _optimizer_args(**overrides):
    from argparse import Namespace

    values = {
        "optimizer": "adamw",
        "learning_rate": 3e-4,
        "weight_decay": 0.1,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "muon_learning_rate": None,
        "muon_weight_decay": None,
        "muon_momentum": 0.95,
        "muon_nesterov": True,
        "muon_ns_steps": 5,
        "muon_eps": 1e-7,
        "muon_adjust_lr_fn": "match_rms_adamw",
    }
    values.update(overrides)
    return Namespace(**values)


def _resume_args(**overrides):
    values = vars(_optimizer_args()).copy()
    values.update(
        {
            "seq_len": 16,
            "train_loops": None,
            "train_split": "train",
            "val_split": "validation",
            "max_train_examples": None,
            "max_val_examples": None,
            "allow_incompatible_resume": False,
        }
    )
    values.update(overrides)
    from argparse import Namespace

    return Namespace(**values)


def _write_resume_checkpoint(tmp_path, config, tokenizer, args=None):
    import json

    from scripts.train_tiny_stories import (
        TRAINING_ARGS_NAME,
        build_training_args_snapshot,
        sync_config_with_tokenizer,
        update_resume_metadata_args,
    )

    if args is None:
        args = _resume_args()
    tmp_path.mkdir(parents=True, exist_ok=True)
    sync_config_with_tokenizer(config, tokenizer)
    update_resume_metadata_args(args, config, tokenizer, "text")
    config.to_json_file(str(tmp_path / "config.json"))
    tokenizer.save_pretrained(str(tmp_path))
    (tmp_path / TRAINING_ARGS_NAME).write_text(
        json.dumps(build_training_args_snapshot(args)),
        encoding="utf-8",
    )
    return args


def test_model_config_fingerprint_ignores_save_pretrained_metadata(tmp_path):
    import json

    from scripts.train_tiny_stories import model_config_fingerprint

    model = LoopedTransformerForCausalLM(_tiny_config("hyperloop"))
    before = model_config_fingerprint(model.config)

    model.save_pretrained(tmp_path)
    saved_config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert "architectures" in saved_config
    assert "dtype" in saved_config or "torch_dtype" in saved_config

    reloaded = LoopedTransformerConfig.from_pretrained(tmp_path)
    assert model_config_fingerprint(reloaded) == before


def test_muon_parameter_split_targets_hidden_linear_weights_only():
    from scripts.train_tiny_stories import split_muon_parameters

    model = LoopedTransformerForCausalLM(_tiny_config("hyperloop"))
    muon_parameters, adamw_parameters, counts = split_muon_parameters(model)
    muon_ids = {id(parameter) for parameter in muon_parameters}
    adamw_ids = {id(parameter) for parameter in adamw_parameters}

    assert id(model.model.begin[0].self_attn.q_b_proj.weight) in muon_ids
    assert id(model.model.begin[0].self_attn.kv_b_proj.weight) in muon_ids
    assert id(model.model.middle[0].mlp.down_proj.weight) in muon_ids
    assert id(model.model.controller.hyper_proj[0].weight) in muon_ids
    assert id(model.model.embed_tokens.weight) in adamw_ids
    assert id(model.model.controller.loop_pos) in adamw_ids
    assert id(model.model.final_layernorm.weight) in adamw_ids
    assert counts["muon_parameters"] > 0
    assert counts["adamw_parameters"] > 0


def test_adamw_parameter_groups_exempt_embedding_norm_and_controller_params():
    from scripts.train_tiny_stories import adamw_parameter_groups

    model = LoopedTransformerForCausalLM(_tiny_config("stable_hres"))
    groups, counts = adamw_parameter_groups(model, weight_decay=0.1)
    no_decay_ids = {
        id(parameter)
        for group in groups
        if group["weight_decay"] == 0.0
        for parameter in group["params"]
    }
    decay_ids = {
        id(parameter)
        for group in groups
        if group["weight_decay"] == 0.1
        for parameter in group["params"]
    }

    assert id(model.model.embed_tokens.weight) in no_decay_ids
    assert id(model.model.final_layernorm.weight) in no_decay_ids
    assert id(model.model.controller.loop_pos) in no_decay_ids
    assert id(model.model.controller.alpha_stable_pre) in no_decay_ids
    assert id(model.model.begin[0].self_attn.q_b_proj.weight) in decay_ids
    assert counts["adamw_decay_parameters"] > 0
    assert counts["adamw_no_decay_parameters"] > 0


def test_muon_optimizer_setup_runs_one_step_when_available():
    import pytest
    import torch

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("torch.optim.Muon is not available")

    from scripts.train_tiny_stories import build_optimizer_setup

    torch.manual_seed(0)
    model = LoopedTransformerForCausalLM(_tiny_config("hyperloop"))
    args = _optimizer_args(optimizer="muon")
    setup = build_optimizer_setup(
        model,
        args,
        scheduler_type="constant",
        warmup_steps=0,
        max_steps=2,
    )

    input_ids = torch.randint(3, model.config.vocab_size, (2, 16))
    loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    for optimizer in setup.optimizers:
        optimizer.step()
    for scheduler in setup.schedulers:
        scheduler.step()
    for optimizer in setup.optimizers:
        optimizer.zero_grad(set_to_none=True)

    assert setup.names == ["muon", "adamw"]
    assert setup.parameter_counts["muon_parameters"] > 0
    assert setup.parameter_counts["adamw_parameters"] > 0


def test_resume_optimizer_compatibility_rejects_mismatch(tmp_path):
    import json

    import pytest

    from scripts.train_tiny_stories import (
        TRAINING_ARGS_NAME,
        validate_resume_optimizer_compatibility,
    )

    (tmp_path / TRAINING_ARGS_NAME).write_text(
        json.dumps(
            {
                "optimizer": "muon",
                "learning_rate": 3e-4,
                "weight_decay": 0.1,
                "lr_scheduler_type": "constant",
                "warmup_steps": 0,
                "muon_learning_rate": None,
                "muon_weight_decay": None,
                "muon_momentum": 0.95,
                "muon_nesterov": True,
                "muon_ns_steps": 5,
                "muon_eps": 1e-7,
                "muon_adjust_lr_fn": "match_rms_adamw",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="optimizer configuration mismatch"):
        validate_resume_optimizer_compatibility(tmp_path, _optimizer_args())


def test_apply_resume_optimizer_defaults_adopts_checkpoint_values(tmp_path):
    import json

    from scripts.train_tiny_stories import (
        TRAINING_ARGS_NAME,
        apply_resume_optimizer_defaults,
        validate_resume_optimizer_compatibility,
    )

    (tmp_path / TRAINING_ARGS_NAME).write_text(
        json.dumps(
            {
                "optimizer": "muon",
                "learning_rate": 1e-3,
                "weight_decay": 0.1,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 100,
                "muon_learning_rate": None,
                "muon_weight_decay": None,
                "muon_momentum": 0.95,
                "muon_nesterov": True,
                "muon_ns_steps": 5,
                "muon_eps": 1e-7,
                "muon_adjust_lr_fn": "match_rms_adamw",
            }
        ),
        encoding="utf-8",
    )
    args = _optimizer_args(_provided_cli_options=set())

    apply_resume_optimizer_defaults(tmp_path, args)

    assert args.optimizer == "muon"
    assert args.learning_rate == 1e-3
    assert args.lr_scheduler_type == "cosine"
    assert args.warmup_steps == 100
    assert args.muon_learning_rate is None
    validate_resume_optimizer_compatibility(tmp_path, args)


def test_apply_resume_optimizer_defaults_keeps_explicit_cli_values(tmp_path):
    import json

    import pytest

    from scripts.train_tiny_stories import (
        TRAINING_ARGS_NAME,
        apply_resume_optimizer_defaults,
        validate_resume_optimizer_compatibility,
    )

    (tmp_path / TRAINING_ARGS_NAME).write_text(
        json.dumps(
            {
                "optimizer": "muon",
                "learning_rate": 1e-3,
                "weight_decay": 0.1,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 100,
                "muon_learning_rate": None,
                "muon_weight_decay": None,
                "muon_momentum": 0.95,
                "muon_nesterov": True,
                "muon_ns_steps": 5,
                "muon_eps": 1e-7,
                "muon_adjust_lr_fn": "match_rms_adamw",
            }
        ),
        encoding="utf-8",
    )
    args = _optimizer_args(
        optimizer="adamw",
        _provided_cli_options={"--optimizer"},
    )

    apply_resume_optimizer_defaults(tmp_path, args)

    assert args.optimizer == "adamw"
    with pytest.raises(ValueError, match="optimizer configuration mismatch"):
        validate_resume_optimizer_compatibility(tmp_path, args)


def test_resume_compatibility_rejects_architecture_mismatch(tmp_path):
    import pytest
    from datasets import Dataset

    from scripts.train_tiny_stories import (
        sync_config_with_tokenizer,
        train_byte_level_bpe_tokenizer,
        validate_resume_compatibility,
    )

    dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    tokenizer = train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    checkpoint_config = _tiny_config("vanilla")
    _write_resume_checkpoint(tmp_path / "checkpoint", checkpoint_config, tokenizer)

    current_config = _tiny_config("hyperloop")
    sync_config_with_tokenizer(current_config, tokenizer)
    with pytest.raises(ValueError, match="architecture"):
        validate_resume_compatibility(
            tmp_path / "checkpoint",
            _resume_args(),
            current_config,
            tokenizer,
            "text",
        )


def test_resume_compatibility_rejects_seq_len_mismatch(tmp_path):
    import pytest
    from datasets import Dataset

    from scripts.train_tiny_stories import (
        sync_config_with_tokenizer,
        train_byte_level_bpe_tokenizer,
        validate_resume_compatibility,
    )

    dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    tokenizer = train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    config = _tiny_config("vanilla")
    _write_resume_checkpoint(tmp_path / "checkpoint", config, tokenizer)

    sync_config_with_tokenizer(config, tokenizer)
    with pytest.raises(ValueError, match="seq_len"):
        validate_resume_compatibility(
            tmp_path / "checkpoint",
            _resume_args(seq_len=32),
            config,
            tokenizer,
            "text",
        )


def test_resume_compatibility_rejects_tokenizer_mismatch(tmp_path):
    import pytest
    from datasets import Dataset

    from scripts.train_tiny_stories import (
        sync_config_with_tokenizer,
        train_byte_level_bpe_tokenizer,
        validate_resume_compatibility,
    )

    first_dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    second_dataset = Dataset.from_dict({"text": ["Different tokens appear."] * 8})
    checkpoint_tokenizer = train_byte_level_bpe_tokenizer(
        first_dataset,
        "text",
        tmp_path / "tokenizer_a",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    current_tokenizer = train_byte_level_bpe_tokenizer(
        second_dataset,
        "text",
        tmp_path / "tokenizer_b",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    checkpoint_config = _tiny_config("vanilla")
    _write_resume_checkpoint(
        tmp_path / "checkpoint",
        checkpoint_config,
        checkpoint_tokenizer,
    )

    current_config = _tiny_config("vanilla")
    sync_config_with_tokenizer(current_config, current_tokenizer)
    with pytest.raises(ValueError, match="tokenizer"):
        validate_resume_compatibility(
            tmp_path / "checkpoint",
            _resume_args(),
            current_config,
            current_tokenizer,
            "text",
        )


def test_resume_compatibility_allows_explicit_incompatible_resume(tmp_path):
    from datasets import Dataset

    from scripts.train_tiny_stories import (
        sync_config_with_tokenizer,
        train_byte_level_bpe_tokenizer,
        validate_resume_compatibility,
    )

    dataset = Dataset.from_dict({"text": ["A small story."] * 8})
    tokenizer = train_byte_level_bpe_tokenizer(
        dataset,
        "text",
        tmp_path / "tokenizer",
        vocab_size=300,
        batch_size=4,
        max_examples=None,
    )
    checkpoint_config = _tiny_config("vanilla")
    _write_resume_checkpoint(tmp_path / "checkpoint", checkpoint_config, tokenizer)

    current_config = _tiny_config("hyperloop")
    sync_config_with_tokenizer(current_config, tokenizer)
    validate_resume_compatibility(
        tmp_path / "checkpoint",
        _resume_args(allow_incompatible_resume=True),
        current_config,
        tokenizer,
        "text",
    )


def test_compute_effective_max_steps_respects_epoch_budget():
    from scripts.train_tiny_stories import compute_effective_max_steps

    assert compute_effective_max_steps(
        max_steps=100,
        epochs=None,
        optimizer_steps_per_epoch=10,
    ) == 100
    assert compute_effective_max_steps(
        max_steps=100,
        epochs=3,
        optimizer_steps_per_epoch=10,
    ) == 30
    assert compute_effective_max_steps(
        max_steps=None,
        epochs=3,
        optimizer_steps_per_epoch=10,
    ) == 30
    assert compute_effective_max_steps(
        max_steps=25,
        epochs=3,
        optimizer_steps_per_epoch=10,
    ) == 25


def test_parse_args_does_not_cap_epoch_only_runs(monkeypatch):
    import scripts.train_tiny_stories as train_script

    monkeypatch.setattr(
        train_script.sys,
        "argv",
        ["train_tiny_stories.py", "--epochs", "1"],
    )

    args = train_script.parse_args()

    assert args.epochs == 1
    assert args.max_steps is None


def test_parse_args_keeps_default_max_steps_without_epochs(monkeypatch):
    import scripts.train_tiny_stories as train_script

    monkeypatch.setattr(train_script.sys, "argv", ["train_tiny_stories.py"])

    args = train_script.parse_args()

    assert args.epochs is None
    assert args.max_steps == train_script.DEFAULT_MAX_STEPS


def test_should_stop_training_allows_uncapped_epoch_to_finish():
    from scripts.train_tiny_stories import TrainingProgress, should_stop_training

    progress = TrainingProgress(global_step=100, epoch=0)

    assert not should_stop_training(progress, max_steps=None, epochs=1)
    progress.epoch = 1
    assert should_stop_training(progress, max_steps=None, epochs=1)


def test_validate_training_args_rejects_invalid_epochs():
    from argparse import Namespace

    import pytest

    from scripts.train_tiny_stories import validate_training_args

    args = Namespace(
        max_steps=100,
        epochs=0,
    )

    with pytest.raises(ValueError, match="--epochs"):
        validate_training_args(args)


def test_validate_training_args_rejects_invalid_checkpoint_retention():
    from argparse import Namespace

    import pytest

    from scripts.train_tiny_stories import validate_training_args

    args = Namespace(
        max_steps=100,
        epochs=None,
        batch_size=1,
        seq_len=16,
        learning_rate=3e-4,
        weight_decay=0.1,
        grad_clip=1.0,
        gradient_accumulation_steps=1,
        loss_chunk_size=1024,
        warmup_steps=0,
        log_every=10,
        eval_every=50,
        eval_steps=5,
        save_every=50,
        keep_last_checkpoints=-1,
        max_train_examples=None,
        max_val_examples=None,
        preprocessing_num_workers=4,
        preprocessing_batch_size=1000,
        dataloader_num_workers=0,
        dataloader_prefetch_factor=2,
        trackio_gpu_log_interval=10.0,
        trackio_space_id=None,
        trackio_server_url=None,
        trackio_bucket_id=None,
    )

    with pytest.raises(ValueError, match="--keep-last-checkpoints"):
        validate_training_args(args)


def test_validate_training_args_rejects_bad_runtime_controls():
    from argparse import Namespace

    import pytest

    from scripts.train_tiny_stories import validate_training_args

    base = {
        "max_steps": 100,
        "epochs": None,
        "batch_size": 1,
        "seq_len": 16,
        "learning_rate": 3e-4,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "gradient_accumulation_steps": 1,
        "loss_label_validation": "startup",
        "loss_chunk_size": 1024,
        "warmup_steps": 0,
        "log_every": 10,
        "eval_every": 50,
        "eval_steps": 5,
        "save_every": 50,
        "keep_last_checkpoints": 3,
        "max_train_examples": None,
        "max_val_examples": None,
        "preprocessing_num_workers": 4,
        "preprocessing_batch_size": 1000,
        "dataloader_num_workers": 0,
        "dataloader_prefetch_factor": 2,
        "trackio_gpu_log_interval": 10.0,
        "trackio_space_id": None,
        "trackio_server_url": None,
        "trackio_bucket_id": None,
    }
    bad_values = [
        ("batch_size", 0, "--batch-size"),
        ("seq_len", 1, "--seq-len"),
        ("log_every", 0, "--log-every"),
        ("eval_steps", 0, "--eval-steps"),
        ("preprocessing_batch_size", 0, "--preprocessing-batch-size"),
        ("loss_label_validation", "bad", "--loss-label-validation"),
    ]

    for key, value, match in bad_values:
        args = Namespace(**{**base, key: value})
        with pytest.raises(ValueError, match=match):
            validate_training_args(args)


def test_compile_training_model_uses_requested_options():
    from argparse import Namespace

    from scripts.train_tiny_stories import compile_training_model

    class CompileRecorder:
        def __init__(self):
            self.calls = []

        def compile(self, **kwargs):
            self.calls.append(kwargs)

    model = CompileRecorder()
    disabled_args = Namespace(torch_compile=False)
    enabled_args = Namespace(
        torch_compile=True,
        torch_compile_mode="default",
        torch_compile_dynamic=False,
        torch_compile_fullgraph=True,
    )

    assert compile_training_model(model, disabled_args) is model
    assert model.calls == []

    assert compile_training_model(model, enabled_args) is model
    assert model.calls == [
        {
            "mode": "default",
            "dynamic": False,
            "fullgraph": True,
        }
    ]


def test_resolve_latest_checkpoint(tmp_path):
    from pathlib import Path

    from scripts.train_tiny_stories import (
        LATEST_CHECKPOINT_NAME,
        resolve_resume_checkpoint,
    )

    checkpoint_dir = tmp_path / "step_000500"
    checkpoint_dir.mkdir()
    (tmp_path / LATEST_CHECKPOINT_NAME).write_text(
        checkpoint_dir.name,
        encoding="utf-8",
    )

    assert resolve_resume_checkpoint(Path("latest"), tmp_path) == checkpoint_dir
    explicit = tmp_path / "step_000100"
    assert resolve_resume_checkpoint(explicit, tmp_path) == explicit


def test_resolve_latest_checkpoint_requires_marker(tmp_path):
    from pathlib import Path

    import pytest

    from scripts.train_tiny_stories import resolve_resume_checkpoint

    with pytest.raises(FileNotFoundError, match="latest_checkpoint"):
        resolve_resume_checkpoint(Path("latest"), tmp_path)


def test_resolve_latest_checkpoint_requires_existing_directory(tmp_path):
    from pathlib import Path

    import pytest

    from scripts.train_tiny_stories import (
        LATEST_CHECKPOINT_NAME,
        resolve_resume_checkpoint,
    )

    (tmp_path / LATEST_CHECKPOINT_NAME).write_text(
        "step_000500",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="missing checkpoint"):
        resolve_resume_checkpoint(Path("latest"), tmp_path)


def test_prune_old_checkpoints_keeps_newest_steps_only(tmp_path):
    from scripts.train_tiny_stories import LATEST_CHECKPOINT_NAME, prune_old_checkpoints

    for name in [
        "step_000100",
        "step_000300",
        "step_000200",
        "final",
        "step_000400.tmp",
    ]:
        (tmp_path / name).mkdir()
    (tmp_path / LATEST_CHECKPOINT_NAME).write_text(
        "step_000300",
        encoding="utf-8",
    )

    removed = prune_old_checkpoints(tmp_path, keep_last_checkpoints=2)

    assert [path.name for path in removed] == ["step_000100"]
    assert not (tmp_path / "step_000100").exists()
    assert (tmp_path / "step_000200").exists()
    assert (tmp_path / "step_000300").exists()
    assert (tmp_path / "final").exists()
    assert (tmp_path / "step_000400.tmp").exists()
    assert (tmp_path / LATEST_CHECKPOINT_NAME).exists()


def test_prune_old_checkpoints_can_be_disabled(tmp_path):
    from scripts.train_tiny_stories import prune_old_checkpoints

    for name in ["step_000100", "step_000200"]:
        (tmp_path / name).mkdir()

    assert prune_old_checkpoints(tmp_path, keep_last_checkpoints=0) == []
    assert (tmp_path / "step_000100").exists()
    assert (tmp_path / "step_000200").exists()


def test_trackio_config_omits_logging_options():
    from argparse import Namespace
    from pathlib import Path

    import torch

    from scripts.train_tiny_stories import build_trackio_config

    args = Namespace(
        data_dir=Path("data/tiny_stories"),
        learning_rate=3e-4,
        trackio_project="looped-transformers-10m",
        trackio_server_url="http://localhost:7860?write_token=secret",
        trackio_space_id="user/space",
    )

    config = build_trackio_config(
        args,
        parameters=123,
        device=torch.device("cpu"),
        tokenizer_vocab_size=256,
        train_blocks=7,
        validation_blocks=3,
    )

    assert Path(config["data_dir"]) == Path("data/tiny_stories")
    assert config["parameters"] == 123
    assert "trackio_server_url" not in config
    assert "trackio_space_id" not in config


def test_loss_to_perplexity_handles_large_loss():
    from math import isinf, isclose

    import torch

    from scripts.train_tiny_stories import loss_to_metric_values, loss_to_perplexity

    assert isclose(loss_to_perplexity(0.0), 1.0)
    assert isinf(loss_to_perplexity(1000.0))

    loss, perplexity = loss_to_metric_values(torch.tensor(0.0))
    assert isclose(loss, 0.0)
    assert isclose(perplexity, 1.0)


def test_trackio_init_kwargs_follow_remote_precedence():
    from argparse import Namespace

    from scripts.train_tiny_stories import (
        build_trackio_init_kwargs,
        make_trackio_phase_run_name,
    )

    args = Namespace(
        architecture="stable_hres",
        trackio_project="looped-transformers-10m",
        trackio_run_name="docs-aligned",
        trackio_group=None,
        trackio_space_id="user/space",
        trackio_server_url="http://localhost:7860?write_token=secret",
        trackio_bucket_id="user/bucket",
        trackio_private=True,
        trackio_resume="allow",
        trackio_auto_log_gpu=False,
        trackio_gpu_log_interval=5.0,
        trackio_webhook_url="https://example.test/hook",
        trackio_webhook_min_level="WARN",
    )

    kwargs = build_trackio_init_kwargs(
        args,
        {"learning_rate": 3e-4},
        name=make_trackio_phase_run_name(args, "eval"),
        auto_log_gpu=False,
    )

    assert kwargs["project"] == "looped-transformers-10m"
    assert kwargs["name"] == "docs-aligned/eval"
    assert kwargs["group"] == "stable_hres"
    assert kwargs["space_id"] == "user/space"
    assert kwargs["server_url"] is None
    assert kwargs["bucket_id"] == "user/bucket"
    assert kwargs["private"] is True
    assert kwargs["resume"] == "allow"
    assert kwargs["auto_log_gpu"] is False
    assert kwargs["gpu_log_interval"] == 5.0
    assert kwargs["webhook_min_level"] == "WARN"


def test_trackio_env_space_id_is_used_and_overrides_server_url(monkeypatch):
    from argparse import Namespace

    from scripts.train_tiny_stories import build_trackio_init_kwargs

    monkeypatch.setenv("TRACKIO_SPACE_ID", "env/space")
    args = Namespace(
        architecture="vanilla",
        trackio_project="looped-transformers-10m",
        trackio_run_name=None,
        trackio_group=None,
        trackio_space_id=None,
        trackio_server_url="http://localhost:7860",
        trackio_bucket_id=None,
        trackio_private=None,
        trackio_resume="never",
        trackio_auto_log_gpu=None,
        trackio_gpu_log_interval=10.0,
        trackio_webhook_url=None,
        trackio_webhook_min_level=None,
    )

    kwargs = build_trackio_init_kwargs(args, {})

    assert kwargs["space_id"] == "env/space"
    assert kwargs["server_url"] is None


def test_trackio_bucket_id_is_rejected_for_server_url():
    from argparse import Namespace

    import pytest

    from scripts.train_tiny_stories import build_trackio_init_kwargs

    args = Namespace(
        architecture="vanilla",
        trackio_project="looped-transformers-10m",
        trackio_run_name=None,
        trackio_group=None,
        trackio_space_id=None,
        trackio_server_url="http://localhost:7860",
        trackio_bucket_id="user/bucket",
        trackio_private=None,
        trackio_resume="never",
        trackio_auto_log_gpu=None,
        trackio_gpu_log_interval=10.0,
        trackio_webhook_url=None,
        trackio_webhook_min_level=None,
    )

    with pytest.raises(ValueError, match="--trackio-bucket-id"):
        build_trackio_init_kwargs(args, {})


def test_resolve_preprocessing_num_proc_normalizes_disabled_workers():
    from scripts.train_tiny_stories import resolve_preprocessing_num_proc

    assert resolve_preprocessing_num_proc(4) == 4
    assert resolve_preprocessing_num_proc(0) is None
    assert resolve_preprocessing_num_proc(None) is None


def test_training_args_snapshot_redacts_trackio_secrets():
    from argparse import Namespace
    from pathlib import Path

    from scripts.train_tiny_stories import build_training_args_snapshot

    args = Namespace(
        data_dir=Path("data/tiny_stories"),
        trackio_server_url="http://localhost:7860?write_token=secret&project=x",
        trackio_webhook_url="https://hooks.slack.com/services/secret",
    )

    snapshot = build_training_args_snapshot(args)

    assert Path(snapshot["data_dir"]) == Path("data/tiny_stories")
    assert "secret" not in snapshot["trackio_server_url"]
    assert "write_token=REDACTED" in snapshot["trackio_server_url"]
    assert snapshot["trackio_webhook_url"] == "REDACTED"


def test_prepare_causal_lm_batch_keeps_mask_and_masks_pad_labels():
    import torch

    from scripts.train_tiny_stories import prepare_causal_lm_batch

    input_ids = torch.tensor([[1, 2, 3, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0]])
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    prepared = prepare_causal_lm_batch(batch)

    assert prepared["attention_mask"] is attention_mask
    assert prepared["input_ids"] is input_ids
    assert prepared["labels"].tolist() == [[1, 2, 3, -100]]


def test_prepare_causal_lm_batch_masks_targets_after_padding():
    import torch

    from scripts.train_tiny_stories import prepare_causal_lm_batch

    batch = {
        "input_ids": torch.tensor([[0, 5, 6]]),
        "attention_mask": torch.tensor([[0, 1, 1]]),
    }

    prepared = prepare_causal_lm_batch(batch)

    assert prepared["labels"].tolist() == [[-100, -100, 6]]


def test_prepare_causal_lm_batch_assume_full_mask_omits_attention_mask():
    import torch

    from scripts.train_tiny_stories import prepare_causal_lm_batch

    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }

    prepared = prepare_causal_lm_batch(
        batch,
        assume_full_attention_mask=True,
    )

    assert "attention_mask" not in prepared
    assert prepared["input_ids"] is input_ids
    assert prepared["labels"] is input_ids


def test_causal_lm_token_count_can_assume_all_valid():
    import torch

    from scripts.train_tiny_stories import causal_lm_token_count

    labels = torch.tensor([[1, -100, 3, 4], [5, 6, -100, 8]])

    assert causal_lm_token_count(labels).item() == 4
    assert causal_lm_token_count(labels, assume_all_valid=True).item() == 6


def test_startup_lm_dataset_label_validation_checks_sampled_blocks():
    import torch

    from scripts.train_tiny_stories import validate_lm_dataset_has_causal_targets

    valid_dataset = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([1, 2, 3]),
        }
    ]
    validate_lm_dataset_has_causal_targets(valid_dataset, split_label="train")


def test_startup_lm_dataset_label_validation_rejects_empty_targets():
    import pytest
    import torch

    from scripts.train_tiny_stories import validate_lm_dataset_has_causal_targets

    invalid_dataset = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.zeros(3, dtype=torch.long),
            "labels": torch.tensor([1, 2, 3]),
        }
    ]
    with pytest.raises(ValueError, match="no valid causal LM targets"):
        validate_lm_dataset_has_causal_targets(invalid_dataset, split_label="train")


def test_full_attention_mask_validation_rejects_padding():
    import pytest
    import torch

    from scripts.train_tiny_stories import validate_lm_dataset_has_full_attention_mask

    invalid_dataset = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 0]),
            "labels": torch.tensor([1, 2, 3]),
        }
    ]

    with pytest.raises(ValueError, match="contains padding"):
        validate_lm_dataset_has_full_attention_mask(
            invalid_dataset,
            split_label="train",
        )


def test_compute_total_grad_norm_does_not_modify_gradients():
    import torch

    from scripts.train_tiny_stories import compute_total_grad_norm

    linear = torch.nn.Linear(3, 1, bias=False)
    linear.weight.grad = torch.ones_like(linear.weight)

    norm = compute_total_grad_norm(linear.parameters())

    assert norm.item() > 0
    assert torch.equal(linear.weight.grad, torch.ones_like(linear.weight))


def test_token_normalized_accumulation_matches_full_batch_gradient():
    import contextlib

    import torch
    from accelerate import Accelerator

    from scripts.train_tiny_stories import (
        causal_lm_token_count,
        global_token_count,
        token_normalized_loss_scale,
    )

    torch.manual_seed(42)
    config = _tiny_config("vanilla")
    config.loss_implementation = "standard"
    full_model = LoopedTransformerForCausalLM(config)
    accum_model = LoopedTransformerForCausalLM(config)
    accum_model.load_state_dict(full_model.state_dict())

    labels = torch.randint(3, config.vocab_size, (4, 6))
    labels[0, -1] = -100
    labels[3, -2:] = -100
    input_ids = labels.masked_fill(labels.eq(-100), 3)

    full_loss_sum = full_model(
        input_ids=input_ids,
        labels=labels,
        loss_reduction="sum",
    ).loss
    full_tokens = causal_lm_token_count(labels)
    (full_loss_sum / full_tokens).backward()

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
    accum_model = accelerator.prepare(accum_model)
    batches = [
        {"input_ids": input_ids[:2], "labels": labels[:2]},
        {"input_ids": input_ids[2:], "labels": labels[2:]},
    ]
    local_tokens = sum(causal_lm_token_count(batch["labels"]) for batch in batches)
    global_tokens = global_token_count(local_tokens, accelerator)
    scale = token_normalized_loss_scale(global_tokens, accelerator, 2)
    for index, batch in enumerate(batches):
        sync_context = (
            contextlib.nullcontext()
            if index + 1 == len(batches)
            else accelerator.no_sync(accum_model)
        )
        with sync_context:
            loss_sum = accum_model(
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                loss_reduction="sum",
            ).loss
            accelerator.backward(loss_sum * scale)

    for full_param, accum_param in zip(full_model.parameters(), accum_model.parameters()):
        if full_param.grad is not None:
            assert accum_param.grad is not None
            assert torch.allclose(full_param.grad, accum_param.grad, atol=1e-6)


def test_evaluate_uses_token_weighted_loss():
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    from scripts.train_tiny_stories import evaluate

    class FixedLossModel(nn.Module):
        def forward(
            self,
            input_ids,
            labels=None,
            attention_mask=None,
            num_loops=None,
            return_logits=None,
        ):
            del num_loops
            assert labels is not None
            assert attention_mask is not None
            assert return_logits is False
            batch_size, seq_len = input_ids.shape
            logits = torch.zeros(batch_size, seq_len, 2)
            scores = torch.where(
                input_ids[:, 0].eq(0),
                torch.full((batch_size,), 4.0),
                torch.zeros(batch_size),
            )
            for batch_index in range(batch_size):
                for token_index in range(seq_len - 1):
                    target = int(input_ids[batch_index, token_index + 1])
                    logits[batch_index, token_index, target] = scores[batch_index]
            loss = F.cross_entropy(
                logits[..., :-1, :].reshape(-1, 2),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )
            return type("Output", (), {"loss": loss})

    dataset = [
        {
            "input_ids": torch.tensor([0, 1, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([0, 1, 1]),
        },
        {
            "input_ids": torch.tensor([0, 1, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([0, 1, 1]),
        },
        {
            "input_ids": torch.tensor([1, 0, 0]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([1, 0, -100]),
        },
    ]
    dataloader = DataLoader(dataset, batch_size=2)
    low_loss = F.cross_entropy(
        torch.tensor([[0.0, 4.0]]),
        torch.tensor([1]),
    ).item()
    high_loss = F.cross_entropy(
        torch.tensor([[0.0, 0.0]]),
        torch.tensor([0]),
    ).item()
    expected = ((4 * low_loss) + high_loss) / 5

    loss, perplexity = evaluate(
        FixedLossModel(),
        dataloader,
        steps=2,
        train_loops=None,
        accelerator=Accelerator(cpu=True),
    )

    assert math.isclose(loss, expected, rel_tol=1e-6)
    assert math.isclose(perplexity, math.exp(expected), rel_tol=1e-6)


def test_evaluate_disables_kv_cache_when_model_supports_it():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    from scripts.train_tiny_stories import evaluate

    class CacheAwareModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_cache_values = []
            self.return_logits_values = []
            self.grad_enabled_values = []

        def forward(
            self,
            input_ids,
            labels=None,
            attention_mask=None,
            num_loops=None,
            use_cache=None,
            return_logits=None,
        ):
            del attention_mask, num_loops
            assert labels is not None
            self.use_cache_values.append(use_cache)
            self.return_logits_values.append(return_logits)
            self.grad_enabled_values.append(torch.is_grad_enabled())
            batch_size, seq_len = input_ids.shape
            logits = torch.zeros(batch_size, seq_len, 3)
            logits[..., 1] = 1.0
            loss = F.cross_entropy(
                logits[..., :-1, :].reshape(-1, 3),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )
            return type("Output", (), {"loss": loss})

    dataset = [
        {
            "input_ids": torch.tensor([0, 1, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([0, 1, 1]),
        }
    ]
    model = CacheAwareModel()

    evaluate(
        model,
        DataLoader(dataset, batch_size=1),
        steps=1,
        train_loops=None,
        accelerator=Accelerator(cpu=True),
    )

    assert model.use_cache_values == [False]
    assert model.return_logits_values == [False]
    assert model.grad_enabled_values == [False]


def test_evaluate_disables_kv_cache_through_kwargs_wrapper():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    from scripts.train_tiny_stories import evaluate

    class WrappedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_cache_values = []
            self.return_logits_values = []
            self.attention_mask_values = []

        def forward(self, *args, **kwargs):
            del args
            self.use_cache_values.append(kwargs.get("use_cache"))
            self.return_logits_values.append(kwargs.get("return_logits"))
            self.attention_mask_values.append("attention_mask" in kwargs)
            input_ids = kwargs["input_ids"]
            labels = kwargs["labels"]
            batch_size, seq_len = input_ids.shape
            logits = torch.zeros(batch_size, seq_len, 3)
            logits[..., 1] = 1.0
            loss = F.cross_entropy(
                logits[..., :-1, :].reshape(-1, 3),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )
            return type("Output", (), {"loss": loss})

    dataset = [
        {
            "input_ids": torch.tensor([0, 1, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([0, 1, 1]),
        }
    ]
    model = WrappedModel()

    evaluate(
        model,
        DataLoader(dataset, batch_size=1),
        steps=1,
        train_loops=None,
        accelerator=Accelerator(cpu=True),
    )

    assert model.use_cache_values == [False]
    assert model.return_logits_values == [False]
    assert model.attention_mask_values == [True]


def test_evaluate_can_omit_full_attention_mask():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from accelerate import Accelerator
    from torch.utils.data import DataLoader

    from scripts.train_tiny_stories import evaluate

    class WrappedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attention_mask_values = []

        def forward(self, *args, **kwargs):
            del args
            self.attention_mask_values.append("attention_mask" in kwargs)
            input_ids = kwargs["input_ids"]
            labels = kwargs["labels"]
            batch_size, seq_len = input_ids.shape
            logits = torch.zeros(batch_size, seq_len, 3)
            logits[..., 1] = 1.0
            loss = F.cross_entropy(
                logits[..., :-1, :].reshape(-1, 3),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            return type("Output", (), {"loss": loss})

    dataset = [
        {
            "input_ids": torch.tensor([0, 1, 1]),
            "attention_mask": torch.ones(3, dtype=torch.long),
            "labels": torch.tensor([0, 1, 1]),
        }
    ]
    model = WrappedModel()

    evaluate(
        model,
        DataLoader(dataset, batch_size=1),
        steps=1,
        train_loops=None,
        accelerator=Accelerator(cpu=True),
        loss_assume_all_valid=True,
        assume_full_attention_mask=True,
    )

    assert model.attention_mask_values == [False]

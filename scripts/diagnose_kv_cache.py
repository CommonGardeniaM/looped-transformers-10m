from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM


def tiny_config(architecture: str, attention_type: str = "mla") -> LoopedTransformerConfig:
    return LoopedTransformerConfig(
        architecture=architecture,
        attention_type=attention_type,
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


def cache_length(layer_cache: tuple[torch.Tensor, torch.Tensor]) -> int:
    first = layer_cache[0]
    if first.dim() == 4:
        return int(first.size(-2))
    return int(first.size(1))


def cache_numel(past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> int:
    return sum(tensor.numel() for layer_cache in past_key_values for tensor in layer_cache)


def max_cache_diff(
    left: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    right: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> float:
    max_diff = 0.0
    for left_layer, right_layer in zip(left, right):
        for left_tensor, right_tensor in zip(left_layer, right_layer):
            diff = (left_tensor - right_tensor).abs().max().item()
            max_diff = max(max_diff, float(diff))
    return max_diff


def run_case(
    architecture: str,
    attention_type: str,
    padded: bool,
) -> dict[str, Any]:
    config = tiny_config(architecture, attention_type)
    model = LoopedTransformerForCausalLM(config).eval()

    if padded:
        input_ids = torch.tensor(
            [
                [0, 0, 5, 6, 7, 8, 9],
                [0, 4, 5, 0, 7, 8, 9],
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [0, 0, 1, 1, 1, 1, 1],
                [0, 1, 1, 0, 1, 1, 1],
            ],
            dtype=torch.long,
        )
    else:
        input_ids = torch.randint(3, config.vocab_size, (2, 7), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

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

        prefix_past = None
        for index in range(4):
            prefix_step = model(
                input_ids=input_ids[:, index : index + 1],
                attention_mask=attention_mask[:, : index + 1],
                past_key_values=prefix_past,
                use_cache=True,
            )
            prefix_past = prefix_step.past_key_values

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
    dims_per_token_layer = cache_numel(past_key_values) // (
        input_ids.size(0) * input_ids.size(1) * config.num_hidden_layers
    )

    return {
        "architecture": architecture,
        "attention_type": attention_type,
        "padded": padded,
        "max_full_vs_cached": float((full - cached).abs().max().item()),
        "max_prefill_next_vs_full": float((full[:, 4:5] - next_from_prefill.logits).abs().max().item()),
        "max_prefill_cache_vs_step_cache": max_cache_diff(prefill.past_key_values, prefix_past),
        "cache_layers": len(past_key_values),
        "cache_lengths": [cache_length(layer_cache) for layer_cache in past_key_values],
        "cache_dims_per_token_layer": dims_per_token_layer,
    }


def run_bfloat16_case() -> dict[str, Any]:
    config = tiny_config("vanilla", "mla")
    model = LoopedTransformerForCausalLM(config).eval().to(torch.bfloat16)
    input_ids = torch.randint(3, config.vocab_size, (1, 6), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        full = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits.float()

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
            cached_logits.append(out.logits.float())

    cached = torch.cat(cached_logits, dim=1)
    return {
        "architecture": "vanilla",
        "attention_type": "mla",
        "dtype": "bfloat16",
        "full_logits_finite": bool(torch.isfinite(full).all().item()),
        "cached_logits_finite": bool(torch.isfinite(cached).all().item()),
        "max_full_vs_cached": float((full - cached).abs().max().item()),
    }


def main() -> None:
    torch.manual_seed(123)
    torch.set_num_threads(1)

    results: list[dict[str, Any]] = []
    for architecture in ("vanilla", "hyperloop", "stable_hres"):
        results.append(run_case(architecture, "mla", padded=False))
        results.append(run_case(architecture, "mla", padded=True))
    results.append(run_case("vanilla", "mha", padded=False))
    results.append(run_bfloat16_case())

    default_mla = LoopedTransformerConfig(architecture="vanilla")
    default_mha = LoopedTransformerConfig(architecture="vanilla", attention_type="mha")
    results.append(
        {
            "default_cache_dims": {
                "mla_per_token_layer": default_mla.kv_lora_rank + default_mla.qk_rope_head_dim,
                "mha_per_token_layer": 2 * default_mha.hidden_size,
                "mla_fraction_of_mha": (
                    (default_mla.kv_lora_rank + default_mla.qk_rope_head_dim)
                    / (2 * default_mha.hidden_size)
                ),
            }
        }
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

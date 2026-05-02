from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def smoke_10m(architecture: str) -> dict[str, Any]:
    """Fast but real 10M-class forward/backward smoke test."""
    cfg = LoopedTransformerConfig(architecture=architecture)
    model = LoopedTransformerForCausalLM(cfg)
    model.train()

    input_ids = torch.randint(3, cfg.vocab_size, (1, 6), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    assert out.logits is None
    assert out.loss is not None
    assert torch.isfinite(out.loss).item(), f"non-finite loss for {architecture}"

    out.loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
    assert torch.isfinite(grad_norm).item(), f"non-finite grad norm for {architecture}"

    # Test cache output without overriding Hyperloop-style loop counts.
    # Those architectures have loop-specific controller parameters, so the
    # executed loop count must match config.num_loops.
    model.eval()
    with torch.no_grad():
        out_deep = model(
            input_ids=input_ids[:, :4],
            attention_mask=attention_mask[:, :4],
        )
    assert torch.isfinite(out_deep.logits).all().item()
    assert out_deep.past_key_values is not None
    assert len(out_deep.past_key_values) == cfg.num_hidden_layers

    return {
        "architecture": architecture,
        "parameters": count_parameters(model),
        "loss": float(out.loss.detach().cpu()),
        "grad_norm": float(grad_norm.detach().cpu()),
        "cache_layers": len(out_deep.past_key_values),
    }


def smoke_transformers_auto_and_generate() -> dict[str, Any]:
    """Small config used only to verify transformers AutoModel and generate mechanics."""
    cfg = LoopedTransformerConfig(
        architecture="stable_hres",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        num_begin_layers=1,
        num_middle_layers=1,
        num_end_layers=1,
        num_loops=2,
        num_streams=2,
        max_position_embeddings=64,
    )
    model = LoopedTransformerForCausalLM(cfg)
    input_ids = torch.randint(3, cfg.vocab_size, (1, 5), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)

        loaded = LoopedTransformerForCausalLM.from_pretrained(tmp)
        loaded.eval()
        with torch.no_grad():
            loaded_out = loaded(input_ids=input_ids)
        assert loaded_out.logits.shape == (1, 5, cfg.vocab_size)

        auto_cfg = AutoConfig.from_pretrained(tmp)
        assert isinstance(auto_cfg, LoopedTransformerConfig)

        auto_model = AutoModelForCausalLM.from_pretrained(tmp)
        auto_model.eval()
        with torch.no_grad():
            auto_out = auto_model(input_ids=input_ids)
        assert auto_out.logits.shape == (1, 5, cfg.vocab_size)

        with torch.no_grad():
            generated = auto_model.generate(
                input_ids=input_ids[:, :3],
                attention_mask=attention_mask[:, :3],
                max_new_tokens=2,
                do_sample=False,
                pad_token_id=cfg.pad_token_id,
                eos_token_id=cfg.eos_token_id,
            )
        assert generated.shape == (1, 5)

    return {
        "architecture": "stable_hres_tiny",
        "parameters": count_parameters(model),
        "auto_config": True,
        "auto_model": True,
        "generate_shape": list(generated.shape),
    }


def main() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    results = [smoke_10m(a) for a in ["vanilla", "hyperloop", "stable_hres"]]
    results.append(smoke_transformers_auto_and_generate())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

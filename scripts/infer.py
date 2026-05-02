from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from looped_transformers_10m import LoopedTransformerForCausalLM


MAX_USABLE_CONTEXT_TOKENS = 1_000_000_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate text from a saved LoopedTransformer checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Folder containing config.json, model weights, and tokenizer files.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt text. Use --prompt-file for longer prompts.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="UTF-8 text file to use as the prompt.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Use 0 for greedy decoding.",
    )
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help=(
            "Maximum prompt + generated token budget. Defaults to the smaller "
            "usable value from the tokenizer model_max_length and model config."
        ),
    )
    parser.add_argument(
        "--truncate-prompt",
        choices=("error", "left", "right"),
        default="error",
        help=(
            "How to handle prompts that exceed the context budget after "
            "reserving --max-new-tokens. 'left' drops oldest prompt tokens; "
            "'right' drops newest prompt tokens."
        ),
    )
    pad_group = parser.add_mutually_exclusive_group()
    pad_group.add_argument(
        "--suppress-pad",
        dest="suppress_pad",
        action="store_const",
        const=True,
        default=argparse.SUPPRESS,
        help="Suppress PAD during generation when PAD is distinct from EOS.",
    )
    pad_group.add_argument(
        "--allow-pad",
        dest="suppress_pad",
        action="store_const",
        const=False,
        default=argparse.SUPPRESS,
        help="Allow PAD to be generated.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=None,
        help="Override loop count. Intended mainly for vanilla checkpoints.",
    )
    parser.add_argument(
        "--new-text-only",
        action="store_true",
        help="Print only generated continuation instead of prompt + continuation.",
    )
    args = parser.parse_args()
    if not hasattr(args, "suppress_pad"):
        args.suppress_pad = True
    return args


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(name)


def resolve_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "auto":
        return None
    if name == "float16" and device.type == "cpu":
        raise RuntimeError("--dtype float16 is not supported for CPU inference.")
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def read_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None and args.prompt_file is not None:
        raise ValueError("Use either --prompt or --prompt-file, not both.")
    if args.prompt_file is not None:
        return args.prompt_file.read_text(encoding="utf-8")
    return args.prompt or ""


def load_tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    try:
        return AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    except ValueError:
        tokenizer_json = model_dir / "tokenizer.json"
        if not tokenizer_json.exists():
            raise

        tokenizer_config_path = model_dir / "tokenizer_config.json"
        tokenizer_kwargs: dict[str, Any] = {}
        if tokenizer_config_path.exists():
            tokenizer_config = json.loads(
                tokenizer_config_path.read_text(encoding="utf-8")
            )
            for key in ("pad_token", "bos_token", "eos_token", "unk_token"):
                if key in tokenizer_config:
                    tokenizer_kwargs[key] = tokenizer_config[key]
            if "model_max_length" in tokenizer_config:
                tokenizer_kwargs["model_max_length"] = tokenizer_config[
                    "model_max_length"
                ]

        return PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_json),
            **tokenizer_kwargs,
        )


def is_usable_context_limit(value: Any) -> bool:
    return isinstance(value, int) and 0 < value < MAX_USABLE_CONTEXT_TOKENS


def resolve_max_context_tokens(
    requested_max_context_tokens: int | None,
    tokenizer: PreTrainedTokenizerBase,
    model_config: Any,
) -> int:
    if requested_max_context_tokens is not None:
        if requested_max_context_tokens < 1:
            raise ValueError("--max-context-tokens must be at least 1.")
        return requested_max_context_tokens

    limits = []
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if is_usable_context_limit(tokenizer_limit):
        limits.append(int(tokenizer_limit))

    config_limit = getattr(model_config, "max_position_embeddings", None)
    if is_usable_context_limit(config_limit):
        limits.append(int(config_limit))

    if not limits:
        raise ValueError(
            "Could not infer a usable context limit; pass --max-context-tokens."
        )
    return min(limits)


def maybe_prepend_bos(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    bos_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if bos_token_id is None:
        return input_ids, attention_mask
    if input_ids.shape[1] > 0 and int(input_ids[0, 0].item()) == bos_token_id:
        return input_ids, attention_mask

    bos = torch.tensor([[bos_token_id]], dtype=input_ids.dtype)
    bos_mask = torch.ones_like(bos)
    return (
        torch.cat([bos, input_ids], dim=1),
        torch.cat([bos_mask, attention_mask], dim=1),
    )


def apply_context_budget(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    max_context_tokens: int,
    truncate_prompt: str,
    bos_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_prompt_tokens = max_context_tokens - max_new_tokens
    if max_prompt_tokens < 1:
        raise ValueError(
            "--max-context-tokens must leave room for at least one prompt token "
            "after reserving --max-new-tokens."
        )

    prompt_tokens = input_ids.shape[1]
    if prompt_tokens <= max_prompt_tokens:
        return input_ids, attention_mask
    if truncate_prompt == "error":
        raise ValueError(
            "Prompt plus --max-new-tokens exceeds the context budget "
            f"({prompt_tokens} + {max_new_tokens} > {max_context_tokens}). "
            "Use --truncate-prompt left/right or increase --max-context-tokens."
        )

    if truncate_prompt == "right":
        return (
            input_ids[:, :max_prompt_tokens],
            attention_mask[:, :max_prompt_tokens],
        )
    if truncate_prompt != "left":
        raise ValueError("--truncate-prompt must be 'error', 'left', or 'right'.")

    has_leading_bos = (
        bos_token_id is not None
        and input_ids.shape[1] > 0
        and int(input_ids[0, 0].item()) == bos_token_id
    )
    if has_leading_bos:
        if max_prompt_tokens == 1:
            return input_ids[:, :1], attention_mask[:, :1]
        return (
            torch.cat([input_ids[:, :1], input_ids[:, -(max_prompt_tokens - 1) :]], dim=1),
            torch.cat(
                [
                    attention_mask[:, :1],
                    attention_mask[:, -(max_prompt_tokens - 1) :],
                ],
                dim=1,
            ),
        )

    return (
        input_ids[:, -max_prompt_tokens:],
        attention_mask[:, -max_prompt_tokens:],
    )


def encode_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
    max_context_tokens: int,
    truncate_prompt: str,
) -> dict[str, torch.Tensor]:
    tokenized = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]

    bos_token_id = tokenizer.bos_token_id
    input_ids, attention_mask = maybe_prepend_bos(
        input_ids,
        attention_mask,
        bos_token_id,
    )
    input_ids, attention_mask = apply_context_budget(
        input_ids,
        attention_mask,
        max_new_tokens=max_new_tokens,
        max_context_tokens=max_context_tokens,
        truncate_prompt=truncate_prompt,
        bos_token_id=bos_token_id,
    )

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }


def pad_suppress_tokens(
    tokenizer: PreTrainedTokenizerBase,
    suppress_pad: bool,
) -> list[int] | None:
    if not suppress_pad:
        return None

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None or pad_token_id == tokenizer.eos_token_id:
        return None
    return [pad_token_id]


def apply_pad_suppression(
    generate_kwargs: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    suppress_pad: bool,
) -> None:
    suppress_tokens = pad_suppress_tokens(tokenizer, suppress_pad)
    if suppress_tokens is not None or not suppress_pad:
        generate_kwargs["suppress_tokens"] = suppress_tokens


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1.")
    if args.temperature < 0:
        raise ValueError("--temperature must be non-negative.")
    if not 0 < args.top_p <= 1:
        raise ValueError("--top-p must be in (0, 1].")
    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative.")
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    tokenizer = load_tokenizer(args.model_dir)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = LoopedTransformerForCausalLM.from_pretrained(str(args.model_dir))
    if dtype is not None:
        model = model.to(dtype=dtype)
    model = model.to(device)
    model.eval()

    prompt = read_prompt(args)
    max_context_tokens = resolve_max_context_tokens(
        args.max_context_tokens,
        tokenizer,
        model.config,
    )
    inputs = encode_prompt(
        tokenizer,
        prompt,
        device,
        max_new_tokens=args.max_new_tokens,
        max_context_tokens=max_context_tokens,
        truncate_prompt=args.truncate_prompt,
    )

    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": args.repetition_penalty,
        "num_loops": args.num_loops,
    }
    apply_pad_suppression(generate_kwargs, tokenizer, args.suppress_pad)
    if args.temperature == 0:
        generate_kwargs["do_sample"] = False
    else:
        generate_kwargs.update(
            {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
            }
        )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)

    if args.new_text_only:
        output_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(text)


if __name__ == "__main__":
    main()

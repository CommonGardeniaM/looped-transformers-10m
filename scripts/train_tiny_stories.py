from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import inspect
from itertools import chain
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import trackio
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset, load_from_disk
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    default_data_collator,
    get_scheduler,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM


DATASET_ID = "roneneldan/TinyStories"
TEXT_COLUMN_CANDIDATES = ("text", "story")
REDACTED_VALUE = "REDACTED"
TRAINER_STATE_NAME = "trainer_state.json"
TRAINING_ARGS_NAME = "training_args.json"
LATEST_CHECKPOINT_NAME = "latest_checkpoint.txt"
STEP_CHECKPOINT_PREFIX = "step_"
PROCESSED_DATASET_METADATA_NAME = "processed_dataset_metadata.json"
PROCESSED_DATASET_CACHE_VERSION = 2
LM_DATASET_COLUMNS = ["input_ids", "attention_mask", "labels"]
CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_OPTIMIZER = "adamw"
DEFAULT_MAX_STEPS = 100
DEFAULT_MUON_ADJUST_LR_FN = "match_rms_adamw"
DEFAULT_MUON_MOMENTUM = 0.95
DEFAULT_MUON_NESTEROV = True
DEFAULT_MUON_NS_STEPS = 5
DEFAULT_MUON_EPS = 1e-7
LOSS_LABEL_VALIDATION_MODES = {"every_step", "startup", "none"}
TORCH_COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)
SPECIAL_TOKENS = {
    "pad_token": "[PAD]",
    "bos_token": "[BOS]",
    "eos_token": "[EOS]",
    "unk_token": "[UNK]",
}


@dataclass
class TrainingProgress:
    global_step: int = 0
    epoch: int = 0

    def state_dict(self) -> dict[str, int]:
        return {"global_step": self.global_step, "epoch": self.epoch}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.global_step = int(state_dict.get("global_step", 0))
        self.epoch = int(state_dict.get("epoch", 0))


@dataclass
class OptimizerSetup:
    names: list[str]
    optimizers: list[torch.optim.Optimizer]
    schedulers: list[Any]
    parameter_counts: dict[str, int]


def _disable_unusable_datasets_torchvision_formatter() -> None:
    try:
        from datasets import config as datasets_config
    except Exception:
        return

    if not getattr(datasets_config, "TORCHVISION_AVAILABLE", False):
        return

    try:
        from torchvision.io import VideoReader  # noqa: F401
    except Exception:
        datasets_config.TORCHVISION_AVAILABLE = False


def with_lm_dataset_torch_format(dataset: Any) -> Any:
    _disable_unusable_datasets_torchvision_formatter()
    return dataset.with_format("torch", columns=LM_DATASET_COLUMNS)


def load_or_download_tiny_stories(data_dir: Path) -> Any:
    if is_saved_dataset_path(data_dir):
        return load_from_disk(str(data_dir))

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_ID)
    dataset.save_to_disk(str(data_dir))
    return dataset


def select_split(dataset: Any, split_name: str) -> Any:
    if hasattr(dataset, "keys"):
        if split_name in dataset:
            return dataset[split_name]
        available = ", ".join(dataset.keys())
        raise ValueError(f"Split '{split_name}' not found. Available splits: {available}")
    return dataset


def find_text_column(dataset: Any) -> str:
    for column_name in TEXT_COLUMN_CANDIDATES:
        if column_name in dataset.column_names:
            return column_name
    columns = ", ".join(dataset.column_names)
    raise ValueError(f"No text column found. Available columns: {columns}")


def select_max_examples(dataset: Any, max_examples: int | None) -> Any:
    if max_examples is None:
        return dataset
    return dataset.select(range(min(max_examples, len(dataset))))


def iter_text_batches(
    dataset: Any,
    text_column: str,
    batch_size: int,
    max_examples: int | None,
) -> Iterator[list[str]]:
    row_count = len(dataset)
    if max_examples is not None:
        row_count = min(row_count, max_examples)

    for start in range(0, row_count, batch_size):
        stop = min(start + batch_size, row_count)
        rows = dataset[start:stop]
        yield ["" if text is None else str(text) for text in rows[text_column]]


def train_byte_level_bpe_tokenizer(
    dataset: Any,
    text_column: str,
    tokenizer_dir: Path,
    vocab_size: int,
    batch_size: int,
    max_examples: int | None,
) -> Any:
    raw_tokenizer = Tokenizer(models.BPE(unk_token=SPECIAL_TOKENS["unk_token"]))
    raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    special_token_values = list(SPECIAL_TOKENS.values())
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_token_values,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    raw_tokenizer.train_from_iterator(
        iter_text_batches(dataset, text_column, batch_size, max_examples),
        trainer=trainer,
        length=min(len(dataset), max_examples) if max_examples is not None else len(dataset),
    )

    raw_tokenizer.decoder = decoders.ByteLevel()
    bos_token = SPECIAL_TOKENS["bos_token"]
    eos_token = SPECIAL_TOKENS["eos_token"]
    raw_tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{bos_token} $A {eos_token}",
        special_tokens=[
            (bos_token, raw_tokenizer.token_to_id(bos_token)),
            (eos_token, raw_tokenizer.token_to_id(eos_token)),
        ],
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        model_max_length=1024,
        **SPECIAL_TOKENS,
    )
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tokenizer_dir))
    return tokenizer


def load_or_train_tokenizer(
    train_dataset: Any,
    text_column: str,
    args: argparse.Namespace,
    config: LoopedTransformerConfig,
) -> Any:
    if args.tokenizer_name_or_path is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path, use_fast=True)
    elif (args.tokenizer_dir / "tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), use_fast=True)
    else:
        tokenizer_vocab_size = args.tokenizer_vocab_size or config.vocab_size
        tokenizer = train_byte_level_bpe_tokenizer(
            train_dataset,
            text_column,
            args.tokenizer_dir,
            tokenizer_vocab_size,
            args.preprocessing_batch_size,
            args.tokenizer_train_examples,
        )

    if not tokenizer.is_fast:
        raise ValueError("Use a fast tokenizer so batched dataset.map stays efficient.")
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": SPECIAL_TOKENS["pad_token"]})
    if tokenizer.bos_token_id is None:
        raise ValueError("Tokenizer must define bos_token_id.")
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id.")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id.")
    if tokenizer.pad_token_id in {tokenizer.bos_token_id, tokenizer.eos_token_id}:
        raise ValueError("Tokenizer pad_token_id must be distinct from bos/eos token IDs.")
    tokenizer.model_max_length = args.seq_len

    if (
        getattr(args, "strict_tokenizer_vocab_size", False)
        and len(tokenizer) != config.vocab_size
    ):
        raise ValueError(
            f"Tokenizer vocab size {len(tokenizer)} must equal config.vocab_size="
            f"{config.vocab_size} when --strict-tokenizer-vocab-size is set."
        )
    return tokenizer


def sync_config_with_tokenizer(
    config: LoopedTransformerConfig,
    tokenizer: Any,
) -> None:
    config.vocab_size = len(tokenizer)
    config.pad_token_id = int(tokenizer.pad_token_id)
    config.bos_token_id = int(tokenizer.bos_token_id)
    config.eos_token_id = int(tokenizer.eos_token_id)


def is_saved_dataset_path(dataset_path: Path) -> bool:
    return (
        (dataset_path / "dataset_dict.json").exists()
        or (dataset_path / "state.json").exists()
    )


def stable_json_hash(value: Any, length: int = 16) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


MODEL_CONFIG_FINGERPRINT_METADATA_FIELDS = frozenset(
    {
        "architectures",
        "dtype",
    }
)
MODEL_CONFIG_FINGERPRINT_IGNORED_FIELDS = frozenset({"torch_dtype"})


def collect_provided_cli_options(argv: list[str]) -> set[str]:
    options: set[str] = set()
    for value in argv:
        if not value.startswith("--"):
            continue
        option = value.split("=", 1)[0]
        options.add(option)
    return options


def cli_option_was_provided(args: argparse.Namespace, option: str) -> bool:
    return option in getattr(args, "_provided_cli_options", set())


def resolve_config_path(config_name_or_path: str) -> Path:
    candidate = Path(config_name_or_path)
    if candidate.exists():
        return candidate
    name = config_name_or_path
    if not name.endswith(".json"):
        name = f"{name}.json"
    candidate = CONFIGS_DIR / name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Config not found: {config_name_or_path}")


def load_training_config(args: argparse.Namespace) -> LoopedTransformerConfig:
    config_path_value = getattr(args, "config_name_or_path", None)
    if config_path_value is None:
        config = LoopedTransformerConfig(
            architecture=args.architecture,
            loss_implementation=args.loss_implementation,
            loss_chunk_size=args.loss_chunk_size,
        )
        args.resolved_config_path = None
        args.config_hash = None
    else:
        config_path = resolve_config_path(str(config_path_value))
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        config = LoopedTransformerConfig(**config_data)
        args.resolved_config_path = str(config_path)
        args.config_hash = stable_json_hash(config_data)

        if cli_option_was_provided(args, "--architecture"):
            config.architecture = args.architecture
        if cli_option_was_provided(args, "--loss-implementation"):
            config.loss_implementation = args.loss_implementation
        if cli_option_was_provided(args, "--loss-chunk-size"):
            config.loss_chunk_size = args.loss_chunk_size

    args.architecture = config.architecture
    args.loss_implementation = config.loss_implementation
    args.loss_chunk_size = config.loss_chunk_size
    return config


def tokenizer_cache_fingerprint(tokenizer: Any) -> str:
    hasher = hashlib.sha256()
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is not None:
        hasher.update(backend_tokenizer.to_str().encode("utf-8"))
    else:
        vocab = tokenizer.get_vocab()
        hasher.update(
            json.dumps(
                vocab,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    hasher.update(
        json.dumps(
            getattr(tokenizer, "special_tokens_map", {}),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    )
    hasher.update(str(len(tokenizer)).encode("ascii"))
    return hasher.hexdigest()[:16]


def model_config_fingerprint(config: LoopedTransformerConfig) -> str:
    payload = config.to_dict()
    for key in MODEL_CONFIG_FINGERPRINT_METADATA_FIELDS:
        if key in payload:
            payload[key] = None
    for key in MODEL_CONFIG_FINGERPRINT_IGNORED_FIELDS:
        payload.pop(key, None)
    return stable_json_hash(payload)


def tokenizer_resume_metadata(tokenizer: Any) -> dict[str, Any]:
    return {
        "tokenizer_fingerprint": tokenizer_cache_fingerprint(tokenizer),
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_pad_token_id": int(tokenizer.pad_token_id),
        "tokenizer_bos_token_id": int(tokenizer.bos_token_id),
        "tokenizer_eos_token_id": int(tokenizer.eos_token_id),
    }


def safe_path_component(value: str) -> str:
    cleaned = "".join(
        character
        if (
            "a" <= character.lower() <= "z"
            or character.isdigit()
            or character in "-_."
        )
        else "_"
        for character in value
    )
    return cleaned.strip("._")[:80] or "dataset"


def build_lm_dataset_cache_metadata(
    dataset: Any,
    tokenizer: Any,
    text_column: str,
    seq_len: int,
    preprocessing_num_workers: int | None,
    preprocessing_batch_size: int,
    split_label: str,
    max_examples: int | None,
) -> dict[str, Any]:
    return {
        "cache_version": PROCESSED_DATASET_CACHE_VERSION,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "grouping_strategy": "global_carry_v2",
        "max_examples": max_examples,
        "preprocessing_batch_size": preprocessing_batch_size,
        "preprocessing_num_workers": preprocessing_num_workers,
        "resolved_num_proc": resolve_preprocessing_num_proc(preprocessing_num_workers),
        "seq_len": seq_len,
        "split_label": split_label,
        "text_column": text_column,
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_fingerprint": tokenizer_cache_fingerprint(tokenizer),
        "tokenizer_length": len(tokenizer),
    }


def resolve_lm_dataset_cache_path(
    processed_data_dir: Path,
    metadata: dict[str, Any],
) -> Path:
    split_dir = processed_data_dir / safe_path_component(str(metadata["split_label"]))
    name = (
        f"seq{metadata['seq_len']}_"
        f"tok{metadata['tokenizer_fingerprint']}_"
        f"{stable_json_hash(metadata)}"
    )
    return split_dir / name


def build_lm_dataset(
    dataset: Any,
    tokenizer: Any,
    text_column: str,
    seq_len: int,
    preprocessing_num_workers: int | None,
    preprocessing_batch_size: int,
    split_label: str,
) -> Any:
    num_proc = resolve_preprocessing_num_proc(preprocessing_num_workers)

    def tokenize_texts(texts: list[Any]) -> dict[str, list[list[int]]]:
        texts = ["" if text is None else str(text) for text in texts]
        return tokenizer(
            texts,
            add_special_tokens=True,
            return_attention_mask=True,
            truncation=False,
        )

    tokenized_dataset = dataset.map(
        tokenize_texts,
        input_columns=text_column,
        batched=True,
        batch_size=preprocessing_batch_size,
        num_proc=num_proc,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing dataset ({split_label})",
    )

    carry_input_ids: list[int] = []
    carry_attention_mask: list[int] = []

    def group_tokenized(examples: dict[str, list[list[int]]]) -> dict[str, list[list[int]]]:
        nonlocal carry_input_ids, carry_attention_mask

        input_ids = carry_input_ids + list(chain.from_iterable(examples["input_ids"]))
        attention_mask = carry_attention_mask + list(
            chain.from_iterable(examples["attention_mask"])
        )

        total_length = (len(input_ids) // seq_len) * seq_len
        input_id_blocks = [
            input_ids[index : index + seq_len]
            for index in range(0, total_length, seq_len)
        ]
        attention_mask_blocks = [
            attention_mask[index : index + seq_len]
            for index in range(0, total_length, seq_len)
        ]
        carry_input_ids = input_ids[total_length:]
        carry_attention_mask = attention_mask[total_length:]
        return {
            "input_ids": input_id_blocks,
            "attention_mask": attention_mask_blocks,
            "labels": [block.copy() for block in input_id_blocks],
        }

    lm_dataset = tokenized_dataset.map(
        group_tokenized,
        batched=True,
        batch_size=preprocessing_batch_size,
        num_proc=None,
        remove_columns=tokenized_dataset.column_names,
        desc=f"Grouping tokenized dataset ({split_label})",
        load_from_cache_file=False,
    )
    if len(lm_dataset) == 0:
        raise ValueError(
            f"{split_label} produced zero {seq_len}-token blocks. "
            "Lower --seq-len or provide more examples."
        )

    return with_lm_dataset_torch_format(lm_dataset)


def load_or_build_lm_dataset(
    dataset: Any,
    tokenizer: Any,
    text_column: str,
    seq_len: int,
    preprocessing_num_workers: int | None,
    preprocessing_batch_size: int,
    split_label: str,
    processed_data_dir: Path | None,
    use_processed_cache: bool,
    max_examples: int | None,
) -> Any:
    if processed_data_dir is None or not use_processed_cache:
        return build_lm_dataset(
            dataset,
            tokenizer,
            text_column,
            seq_len,
            preprocessing_num_workers,
            preprocessing_batch_size,
            split_label,
        )

    metadata = build_lm_dataset_cache_metadata(
        dataset,
        tokenizer,
        text_column,
        seq_len,
        preprocessing_num_workers,
        preprocessing_batch_size,
        split_label,
        max_examples,
    )
    cache_path = resolve_lm_dataset_cache_path(processed_data_dir, metadata)

    if is_saved_dataset_path(cache_path):
        print(f"Loading processed {split_label} dataset from {cache_path}")
        return with_lm_dataset_torch_format(load_from_disk(str(cache_path)))

    lm_dataset = build_lm_dataset(
        dataset,
        tokenizer,
        text_column,
        seq_len,
        preprocessing_num_workers,
        preprocessing_batch_size,
        split_label,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f"{cache_path.name}.tmp")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)

    print(f"Saving processed {split_label} dataset to {cache_path}")
    lm_dataset.save_to_disk(str(tmp_path))
    (tmp_path / PROCESSED_DATASET_METADATA_NAME).write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    if cache_path.exists():
        shutil.rmtree(cache_path)
    tmp_path.rename(cache_path)
    return lm_dataset


def make_dataloader(
    dataset: Any,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    prefetch_factor: int | None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "collate_fn": default_data_collator,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "drop_last": drop_last,
        "generator": generator if shuffle else None,
    }
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(**dataloader_kwargs)


def resolve_preprocessing_num_proc(
    preprocessing_num_workers: int | None,
) -> int | None:
    if preprocessing_num_workers is None or preprocessing_num_workers == 0:
        return None
    return preprocessing_num_workers


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    warmup_steps: int,
    max_steps: int,
):
    return get_scheduler(
        scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )


def resolve_muon_learning_rate(args: argparse.Namespace) -> float:
    muon_lr = getattr(args, "muon_learning_rate", None)
    return float(args.learning_rate if muon_lr is None else muon_lr)


def resolve_muon_weight_decay(args: argparse.Namespace) -> float:
    muon_weight_decay = getattr(args, "muon_weight_decay", None)
    return float(args.weight_decay if muon_weight_decay is None else muon_weight_decay)


def split_muon_parameters(
    model: LoopedTransformerForCausalLM,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], dict[str, int]]:
    linear_weight_names = {
        f"{name}.weight"
        for name, module in model.named_modules()
        if name and isinstance(module, torch.nn.Linear)
    }
    output_embeddings = model.get_output_embeddings()
    output_weight = getattr(output_embeddings, "weight", None)

    muon_parameters: list[torch.nn.Parameter] = []
    adamw_parameters: list[torch.nn.Parameter] = []
    muon_count = 0
    adamw_count = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_output_weight = output_weight is not None and parameter is output_weight
        use_muon = (
            name in linear_weight_names
            and parameter.ndim == 2
            and not is_output_weight
        )
        if use_muon:
            muon_parameters.append(parameter)
            muon_count += parameter.numel()
        else:
            adamw_parameters.append(parameter)
            adamw_count += parameter.numel()

    return (
        muon_parameters,
        adamw_parameters,
        {
            "muon_parameters": muon_count,
            "adamw_parameters": adamw_count,
        },
    )


def adamw_parameter_groups(
    model: LoopedTransformerForCausalLM,
    weight_decay: float,
    parameters: list[torch.nn.Parameter] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    allowed_ids = None if parameters is None else {id(parameter) for parameter in parameters}
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    input_weight = getattr(input_embeddings, "weight", None)
    output_weight = getattr(output_embeddings, "weight", None)

    decay_parameters: list[torch.nn.Parameter] = []
    no_decay_parameters: list[torch.nn.Parameter] = []
    decay_count = 0
    no_decay_count = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if allowed_ids is not None and id(parameter) not in allowed_ids:
            continue

        lowered_name = name.lower()
        is_embedding = parameter is input_weight or parameter is output_weight
        no_decay = (
            parameter.ndim < 2
            or name.endswith(".bias")
            or "norm" in lowered_name
            or is_embedding
            or ".alpha" in name
            or name.endswith(".loop_pos")
        )
        if no_decay:
            no_decay_parameters.append(parameter)
            no_decay_count += parameter.numel()
        else:
            decay_parameters.append(parameter)
            decay_count += parameter.numel()

    groups: list[dict[str, Any]] = []
    if decay_parameters:
        groups.append({"params": decay_parameters, "weight_decay": weight_decay})
    if no_decay_parameters:
        groups.append({"params": no_decay_parameters, "weight_decay": 0.0})
    return (
        groups,
        {
            "adamw_decay_parameters": decay_count,
            "adamw_no_decay_parameters": no_decay_count,
        },
    )


def build_optimizer_setup(
    model: LoopedTransformerForCausalLM,
    args: argparse.Namespace,
    scheduler_type: str,
    warmup_steps: int,
    max_steps: int,
) -> OptimizerSetup:
    if args.optimizer == "adamw":
        parameter_groups, adamw_group_counts = adamw_parameter_groups(
            model,
            args.weight_decay,
        )
        optimizer = AdamW(
            parameter_groups,
            lr=args.learning_rate,
        )
        return OptimizerSetup(
            names=["adamw"],
            optimizers=[optimizer],
            schedulers=[
                build_lr_scheduler(
                    optimizer,
                    scheduler_type,
                    warmup_steps,
                    max_steps,
                )
            ],
            parameter_counts={
                "adamw_parameters": count_parameters(model),
                **adamw_group_counts,
                "muon_parameters": 0,
            },
        )

    if args.optimizer != "muon":
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    if not hasattr(torch.optim, "Muon"):
        raise ValueError(
            "--optimizer muon requires torch.optim.Muon. "
            "Upgrade PyTorch or use --optimizer adamw."
        )

    muon_parameters, adamw_parameters, parameter_counts = split_muon_parameters(model)
    if not muon_parameters:
        raise ValueError("--optimizer muon found no eligible hidden linear weights.")
    if not adamw_parameters:
        raise ValueError("--optimizer muon requires AdamW fallback parameters.")

    muon_optimizer = torch.optim.Muon(
        muon_parameters,
        lr=resolve_muon_learning_rate(args),
        weight_decay=resolve_muon_weight_decay(args),
        momentum=args.muon_momentum,
        nesterov=args.muon_nesterov,
        ns_steps=args.muon_ns_steps,
        eps=args.muon_eps,
        adjust_lr_fn=args.muon_adjust_lr_fn,
    )
    adamw_groups, adamw_group_counts = adamw_parameter_groups(
        model,
        args.weight_decay,
        adamw_parameters,
    )
    adamw_optimizer = AdamW(
        adamw_groups,
        lr=args.learning_rate,
    )
    optimizers = [muon_optimizer, adamw_optimizer]
    return OptimizerSetup(
        names=["muon", "adamw"],
        optimizers=optimizers,
        schedulers=[
            build_lr_scheduler(optimizer, scheduler_type, warmup_steps, max_steps)
            for optimizer in optimizers
        ],
        parameter_counts={**parameter_counts, **adamw_group_counts},
    )


def collect_learning_rates(setup: OptimizerSetup) -> dict[str, float]:
    values = {
        f"{name}_learning_rate": scheduler.get_last_lr()[0]
        for name, scheduler in zip(setup.names, setup.schedulers)
    }
    if "learning_rate" not in values:
        values["learning_rate"] = values[f"{setup.names[-1]}_learning_rate"]
    return values


def compile_training_model(
    model: Any,
    args: argparse.Namespace,
) -> Any:
    if not getattr(args, "torch_compile", False):
        return model

    compile_kwargs: dict[str, Any] = {
        "mode": args.torch_compile_mode,
        "dynamic": args.torch_compile_dynamic,
    }
    if getattr(args, "torch_compile_fullgraph", False):
        compile_kwargs["fullgraph"] = True

    model.compile(**compile_kwargs)
    return model


def zero_model_pad_token_embedding(
    model: torch.nn.Module,
    accelerator: Accelerator | None = None,
) -> None:
    if accelerator is None:
        unwrapped_model = model
    else:
        unwrapped_model = accelerator.unwrap_model(model)
    zero_pad_token_embedding = getattr(
        unwrapped_model,
        "zero_pad_token_embedding",
        None,
    )
    if callable(zero_pad_token_embedding):
        zero_pad_token_embedding()


def optimizer_signature_from_args(args: argparse.Namespace) -> dict[str, Any]:
    optimizer_name = getattr(args, "optimizer", DEFAULT_OPTIMIZER)
    signature: dict[str, Any] = {
        "optimizer": optimizer_name,
        "learning_rate": float(args.learning_rate),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": int(args.warmup_steps),
    }
    if optimizer_name == "muon":
        signature.update(
            {
                "muon_learning_rate": resolve_muon_learning_rate(args),
                "muon_weight_decay": resolve_muon_weight_decay(args),
                "muon_momentum": float(args.muon_momentum),
                "muon_nesterov": bool(args.muon_nesterov),
                "muon_ns_steps": int(args.muon_ns_steps),
                "muon_eps": float(args.muon_eps),
                "muon_adjust_lr_fn": args.muon_adjust_lr_fn,
            }
        )
    return signature


def optimizer_signature_from_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    optimizer_name = str(snapshot["optimizer"])
    learning_rate = float(snapshot["learning_rate"])
    weight_decay = float(snapshot["weight_decay"])
    signature: dict[str, Any] = {
        "optimizer": optimizer_name,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "lr_scheduler_type": snapshot["lr_scheduler_type"],
        "warmup_steps": int(snapshot["warmup_steps"]),
    }
    if optimizer_name == "muon":
        raw_muon_lr = snapshot["muon_learning_rate"]
        raw_muon_weight_decay = snapshot["muon_weight_decay"]
        signature.update(
            {
                "muon_learning_rate": (
                    learning_rate if raw_muon_lr is None else float(raw_muon_lr)
                ),
                "muon_weight_decay": (
                    weight_decay
                    if raw_muon_weight_decay is None
                    else float(raw_muon_weight_decay)
                ),
                "muon_momentum": float(snapshot["muon_momentum"]),
                "muon_nesterov": bool(snapshot["muon_nesterov"]),
                "muon_ns_steps": int(snapshot["muon_ns_steps"]),
                "muon_eps": float(snapshot["muon_eps"]),
                "muon_adjust_lr_fn": snapshot["muon_adjust_lr_fn"],
            }
        )
    return signature


RESUME_OPTIMIZER_CLI_OPTIONS: dict[str, tuple[str, ...]] = {
    "optimizer": ("--optimizer",),
    "learning_rate": ("--learning-rate",),
    "weight_decay": ("--weight-decay",),
    "lr_scheduler_type": ("--lr-scheduler-type",),
    "warmup_steps": ("--warmup-steps",),
    "muon_learning_rate": ("--muon-learning-rate",),
    "muon_weight_decay": ("--muon-weight-decay",),
    "muon_momentum": ("--muon-momentum",),
    "muon_nesterov": ("--muon-nesterov", "--no-muon-nesterov"),
    "muon_ns_steps": ("--muon-ns-steps",),
    "muon_eps": ("--muon-eps",),
    "muon_adjust_lr_fn": ("--muon-adjust-lr-fn",),
}


def cli_any_option_was_provided(
    args: argparse.Namespace,
    options: tuple[str, ...],
) -> bool:
    return any(cli_option_was_provided(args, option) for option in options)


def optimizer_resume_defaults_from_snapshot(
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    optimizer_name = str(snapshot["optimizer"])
    defaults: dict[str, Any] = {
        "optimizer": optimizer_name,
        "learning_rate": float(snapshot["learning_rate"]),
        "weight_decay": float(snapshot["weight_decay"]),
        "lr_scheduler_type": snapshot["lr_scheduler_type"],
        "warmup_steps": int(snapshot["warmup_steps"]),
    }
    if optimizer_name == "muon":
        defaults.update(
            {
                "muon_learning_rate": (
                    None
                    if snapshot["muon_learning_rate"] is None
                    else float(snapshot["muon_learning_rate"])
                ),
                "muon_weight_decay": (
                    None
                    if snapshot["muon_weight_decay"] is None
                    else float(snapshot["muon_weight_decay"])
                ),
                "muon_momentum": float(snapshot["muon_momentum"]),
                "muon_nesterov": bool(snapshot["muon_nesterov"]),
                "muon_ns_steps": int(snapshot["muon_ns_steps"]),
                "muon_eps": float(snapshot["muon_eps"]),
                "muon_adjust_lr_fn": snapshot["muon_adjust_lr_fn"],
            }
        )
    return defaults


def apply_resume_optimizer_defaults(
    checkpoint_path: Path,
    args: argparse.Namespace,
) -> None:
    training_args_path = checkpoint_path / TRAINING_ARGS_NAME
    if not training_args_path.exists():
        return

    snapshot = json.loads(training_args_path.read_text(encoding="utf-8"))
    defaults = optimizer_resume_defaults_from_snapshot(snapshot)
    for key, value in defaults.items():
        cli_options = RESUME_OPTIMIZER_CLI_OPTIONS[key]
        if not cli_any_option_was_provided(args, cli_options):
            setattr(args, key, value)


def validate_resume_optimizer_compatibility(
    checkpoint_path: Path,
    args: argparse.Namespace,
) -> None:
    training_args_path = checkpoint_path / TRAINING_ARGS_NAME
    if not training_args_path.exists():
        if getattr(args, "optimizer", DEFAULT_OPTIMIZER) != DEFAULT_OPTIMIZER:
            raise ValueError(
                f"{checkpoint_path} has no {TRAINING_ARGS_NAME}; cannot verify "
                "Muon optimizer compatibility. Resume with --optimizer adamw "
                "or start a new output directory."
            )
        return

    snapshot = json.loads(training_args_path.read_text(encoding="utf-8"))
    checkpoint_signature = optimizer_signature_from_snapshot(snapshot)
    current_signature = optimizer_signature_from_args(args)
    mismatches = {
        key: (checkpoint_signature.get(key), current_signature.get(key))
        for key in sorted(set(checkpoint_signature) | set(current_signature))
        if checkpoint_signature.get(key) != current_signature.get(key)
    }
    if mismatches:
        details = ", ".join(
            f"{key}: checkpoint={old!r}, current={new!r}"
            for key, (old, new) in mismatches.items()
        )
        raise ValueError(
            "Checkpoint optimizer configuration mismatch. "
            f"{details}. Use matching optimizer options or a new --output-dir."
        )


RESUME_COMPATIBILITY_FIELDS = (
    "architecture",
    "model_config_hash",
    "tokenizer_fingerprint",
    "tokenizer_vocab_size",
    "tokenizer_pad_token_id",
    "tokenizer_bos_token_id",
    "tokenizer_eos_token_id",
    "seq_len",
    "loss_implementation",
    "optimizer",
    "attention_type",
    "num_loops",
    "num_streams",
    "effective_train_loops",
    "dataset",
    "train_split",
    "val_split",
    "max_train_examples",
    "max_val_examples",
    "text_column",
)


def update_resume_metadata_args(
    args: argparse.Namespace,
    config: LoopedTransformerConfig,
    tokenizer: Any,
    text_column: str,
) -> None:
    args.dataset = DATASET_ID
    args.text_column = text_column
    args.architecture = config.architecture
    args.loss_implementation = config.loss_implementation
    args.model_config_hash = model_config_fingerprint(config)
    args.attention_type = config.attention_type
    args.num_loops = int(config.num_loops)
    args.num_streams = int(config.num_streams)
    args.effective_train_loops = int(args.train_loops or config.num_loops)
    for key, value in tokenizer_resume_metadata(tokenizer).items():
        setattr(args, key, value)


def resume_signature_from_args(
    args: argparse.Namespace,
    config: LoopedTransformerConfig,
    tokenizer: Any,
    text_column: str,
) -> dict[str, Any]:
    update_resume_metadata_args(args, config, tokenizer, text_column)
    signature = {
        key: getattr(args, key)
        for key in RESUME_COMPATIBILITY_FIELDS
        if hasattr(args, key)
    }
    signature.update(optimizer_signature_from_args(args))
    return signature


def checkpoint_config_resume_metadata(checkpoint_path: Path) -> dict[str, Any]:
    if not (checkpoint_path / "config.json").exists():
        return {}
    config = LoopedTransformerConfig.from_pretrained(str(checkpoint_path))
    return {
        "architecture": config.architecture,
        "model_config_hash": model_config_fingerprint(config),
        "loss_implementation": config.loss_implementation,
        "attention_type": config.attention_type,
        "num_loops": int(config.num_loops),
        "num_streams": int(config.num_streams),
    }


def checkpoint_tokenizer_resume_metadata(checkpoint_path: Path) -> dict[str, Any]:
    if not (checkpoint_path / "tokenizer.json").exists():
        return {}
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), use_fast=True)
    return tokenizer_resume_metadata(tokenizer)


def resume_signature_from_checkpoint(
    checkpoint_path: Path,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    signature = {
        key: snapshot[key]
        for key in RESUME_COMPATIBILITY_FIELDS
        if key in snapshot
    }
    signature.update(checkpoint_config_resume_metadata(checkpoint_path))
    signature.update(checkpoint_tokenizer_resume_metadata(checkpoint_path))
    signature.update(optimizer_signature_from_snapshot(snapshot))
    return signature


def validate_resume_compatibility(
    checkpoint_path: Path,
    args: argparse.Namespace,
    config: LoopedTransformerConfig,
    tokenizer: Any,
    text_column: str,
) -> None:
    if getattr(args, "allow_incompatible_resume", False):
        return

    training_args_path = checkpoint_path / TRAINING_ARGS_NAME
    if not training_args_path.exists():
        raise ValueError(
            f"{checkpoint_path} has no {TRAINING_ARGS_NAME}; cannot verify "
            "checkpoint resume compatibility. Use --allow-incompatible-resume "
            "to bypass this check."
        )

    snapshot = json.loads(training_args_path.read_text(encoding="utf-8"))
    checkpoint_signature = resume_signature_from_checkpoint(checkpoint_path, snapshot)
    current_signature = resume_signature_from_args(args, config, tokenizer, text_column)
    missing_fields = [
        key for key in RESUME_COMPATIBILITY_FIELDS if key not in checkpoint_signature
    ]
    mismatches = {
        key: (checkpoint_signature.get(key), current_signature.get(key))
        for key in sorted(set(checkpoint_signature) | set(current_signature))
        if checkpoint_signature.get(key) != current_signature.get(key)
    }
    if missing_fields or mismatches:
        details: list[str] = []
        if missing_fields:
            details.append("missing checkpoint fields: " + ", ".join(missing_fields))
        if mismatches:
            details.append(
                "mismatched fields: "
                + ", ".join(
                    f"{key}: checkpoint={old!r}, current={new!r}"
                    for key, (old, new) in mismatches.items()
                )
            )
        raise ValueError(
            "Checkpoint resume configuration mismatch. "
            + "; ".join(details)
            + ". Use matching resume options or --allow-incompatible-resume."
        )


def compute_effective_max_steps(
    max_steps: int | None,
    epochs: int | None,
    optimizer_steps_per_epoch: int,
) -> int:
    if epochs is None:
        if max_steps is None:
            raise ValueError("Either max_steps or epochs must be set.")
        return max_steps
    epoch_steps = epochs * optimizer_steps_per_epoch
    if max_steps is None:
        return epoch_steps
    return min(max_steps, epoch_steps)


def should_stop_training(
    progress: TrainingProgress,
    max_steps: int | None,
    epochs: int | None,
) -> bool:
    if max_steps is not None and progress.global_step >= max_steps:
        return True
    return epochs is not None and progress.epoch >= epochs


def json_safe_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def redact_url_query_values(url: str, sensitive_keys: set[str]) -> str:
    parsed_url = urlsplit(url)
    query_items = [
        (key, REDACTED_VALUE if key in sensitive_keys else value)
        for key, value in parse_qsl(parsed_url.query, keep_blank_values=True)
    ]
    return urlunsplit(parsed_url._replace(query=urlencode(query_items)))


def build_training_args_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    snapshot = {
        key: json_safe_value(value)
        for key, value in vars(args).items()
        if not key.startswith("_")
    }
    server_url = snapshot.get("trackio_server_url")
    if isinstance(server_url, str):
        snapshot["trackio_server_url"] = redact_url_query_values(
            server_url,
            {"write_token"},
        )
    if snapshot.get("trackio_webhook_url"):
        snapshot["trackio_webhook_url"] = REDACTED_VALUE
    return snapshot


def resolve_trackio_group(args: argparse.Namespace) -> str | None:
    return args.trackio_group or args.architecture


def make_trackio_phase_run_name(args: argparse.Namespace, phase: str) -> str:
    base_name = args.trackio_run_name or args.architecture
    return f"{base_name}/{phase}"


def resolve_trackio_endpoints(args: argparse.Namespace) -> tuple[str | None, str | None]:
    space_id = args.trackio_space_id or os.getenv("TRACKIO_SPACE_ID")
    server_url = (
        None
        if space_id
        else args.trackio_server_url or os.getenv("TRACKIO_SERVER_URL")
    )
    if server_url and args.trackio_bucket_id:
        raise ValueError(
            "--trackio-bucket-id requires --trackio-space-id or TRACKIO_SPACE_ID; "
            "it is not compatible with Trackio server_url logging."
        )
    return space_id, server_url


def build_trackio_config(
    args: argparse.Namespace,
    parameters: int,
    device: torch.device,
    tokenizer_vocab_size: int,
    train_blocks: int,
    validation_blocks: int,
) -> dict[str, Any]:
    config = {
        key: json_safe_value(value)
        for key, value in vars(args).items()
        if not key.startswith("trackio_") and not key.startswith("_")
    }
    config.update(
        {
            "dataset": DATASET_ID,
            "parameters": parameters,
            "device": str(device),
            "tokenizer_vocab_size": tokenizer_vocab_size,
            "train_blocks": train_blocks,
            "validation_blocks": validation_blocks,
        }
    )
    return config


def build_trackio_init_kwargs(
    args: argparse.Namespace,
    config: dict[str, Any],
    *,
    name: str | None = None,
    auto_log_gpu: bool | None = None,
) -> dict[str, Any]:
    space_id, server_url = resolve_trackio_endpoints(args)
    run_name = args.trackio_run_name if name is None else name
    log_gpu = (
        args.trackio_auto_log_gpu
        if auto_log_gpu is None
        else auto_log_gpu
    )
    return {
        "project": args.trackio_project,
        "name": run_name,
        "group": resolve_trackio_group(args),
        "space_id": space_id,
        "server_url": server_url,
        "bucket_id": args.trackio_bucket_id,
        "config": config,
        "resume": args.trackio_resume,
        "private": args.trackio_private,
        "auto_log_gpu": log_gpu,
        "gpu_log_interval": args.trackio_gpu_log_interval,
        "webhook_url": args.trackio_webhook_url,
        "webhook_min_level": args.trackio_webhook_min_level,
    }


def loss_to_metric_values(loss: float | torch.Tensor) -> tuple[float, float]:
    if torch.is_tensor(loss):
        loss_tensor = loss.detach().float().reshape(())
    else:
        loss_tensor = torch.tensor(float(loss), dtype=torch.float32)

    values = torch.stack((loss_tensor, loss_tensor.exp())).cpu()
    return float(values[0]), float(values[1])


def loss_to_perplexity(loss: float | torch.Tensor) -> float:
    return loss_to_metric_values(loss)[1]


def prepare_causal_lm_batch(
    batch: dict[str, torch.Tensor],
    *,
    assume_full_attention_mask: bool = False,
) -> dict[str, torch.Tensor]:
    model_batch = {
        key: value
        for key, value in batch.items()
        if key != "labels"
    }
    labels = batch.get("labels", batch["input_ids"])
    if assume_full_attention_mask:
        model_batch.pop("attention_mask", None)
        model_batch["labels"] = labels
        return model_batch

    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        labels = labels.clone()
        labels.masked_fill_(attention_mask.eq(0), -100)
        labels[..., 1:].masked_fill_(
            attention_mask[..., :-1].eq(0),
            -100,
        )
    model_batch["labels"] = labels
    return model_batch


def compute_total_grad_norm(
    parameters: Iterable[torch.nn.Parameter],
) -> torch.Tensor:
    norms: list[torch.Tensor] = []
    device: torch.device | None = None
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        if grad.is_sparse:
            grad = grad.coalesce().values()
        else:
            grad = grad.detach()
        device = grad.device if device is None else device
        norms.append(torch.linalg.vector_norm(grad.float(), ord=2).to(device))
    if not norms:
        return torch.zeros((), device=device or torch.device("cpu"))
    return torch.linalg.vector_norm(torch.stack(norms), ord=2)


def causal_lm_token_count(
    labels: torch.Tensor,
    *,
    assume_all_valid: bool = False,
) -> torch.Tensor:
    if assume_all_valid:
        return labels.new_full(
            (),
            labels[..., 1:].numel(),
            dtype=torch.float32,
        )
    return labels[..., 1:].ne(-100).sum(dtype=torch.float32)


def synchronize_for_timing(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def validate_lm_dataset_has_causal_targets(
    dataset: Any,
    *,
    split_label: str,
) -> None:
    if len(dataset) == 0:
        raise ValueError(f"{split_label} dataset contains no LM blocks.")

    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for index in indices:
        batch = default_data_collator([dataset[index]])
        prepared = prepare_causal_lm_batch(batch)
        token_count = causal_lm_token_count(prepared["labels"])
        if int(token_count.item()) == 0:
            raise ValueError(
                f"{split_label} dataset block {index} has no valid causal LM "
                "targets after shifting. Use --loss-label-validation every_step "
                "while debugging the data pipeline."
            )


def validate_lm_dataset_has_full_attention_mask(
    dataset: Any,
    *,
    split_label: str,
) -> None:
    if len(dataset) == 0:
        raise ValueError(f"{split_label} dataset contains no LM blocks.")

    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    for index in indices:
        batch = default_data_collator([dataset[index]])
        attention_mask = batch.get("attention_mask")
        if attention_mask is None:
            continue
        if not bool(attention_mask.eq(1).all().item()):
            raise ValueError(
                f"{split_label} dataset block {index} contains padding. "
                "Do not use --assume-full-attention-mask with padded or "
                "masked batches."
            )


def global_token_count(
    local_token_count: torch.Tensor,
    accelerator: Accelerator,
) -> torch.Tensor:
    metrics = local_token_count.detach().float().reshape(1)
    return accelerator.gather_for_metrics(metrics).sum().to(accelerator.device)


def token_normalized_loss_scale(
    global_tokens: torch.Tensor,
    accelerator: Accelerator,
    gradient_accumulation_steps: int,
) -> torch.Tensor:
    if float(global_tokens.detach().cpu()) <= 0.0:
        raise ValueError("Training accumulation window has zero valid causal-LM tokens.")
    scale = float(gradient_accumulation_steps * accelerator.num_processes)
    return global_tokens.reciprocal() * scale


@torch.inference_mode()
def evaluate(
    model: LoopedTransformerForCausalLM,
    dataloader: DataLoader,
    steps: int,
    train_loops: int | None,
    accelerator: Accelerator,
    validate_labels: bool = True,
    loss_assume_all_valid: bool = False,
    assume_full_attention_mask: bool = False,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    total_loss = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    total_tokens = torch.zeros((), device=accelerator.device, dtype=torch.float32)
    batch_iter = iter(dataloader)
    forward_parameters = inspect.signature(model.forward).parameters
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in forward_parameters.values()
    )
    static_forward_kwargs: dict[str, Any] = {"num_loops": train_loops}
    if accepts_kwargs or "use_cache" in forward_parameters:
        static_forward_kwargs["use_cache"] = False
    if accepts_kwargs or "return_logits" in forward_parameters:
        static_forward_kwargs["return_logits"] = False
    use_loss_sum = accepts_kwargs or "loss_reduction" in forward_parameters
    if use_loss_sum:
        static_forward_kwargs["loss_reduction"] = "sum"
    if accepts_kwargs or "validate_labels" in forward_parameters:
        static_forward_kwargs["validate_labels"] = validate_labels
    if accepts_kwargs or "loss_assume_all_valid" in forward_parameters:
        static_forward_kwargs["loss_assume_all_valid"] = loss_assume_all_valid

    for _ in range(steps):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(dataloader)
            batch = next(batch_iter)

        model_inputs = prepare_causal_lm_batch(
            batch,
            assume_full_attention_mask=assume_full_attention_mask,
        )
        labels = model_inputs["labels"]
        token_count = causal_lm_token_count(
            labels,
            assume_all_valid=loss_assume_all_valid,
        )
        output = model(**model_inputs, **static_forward_kwargs)
        if output.loss is None:
            raise ValueError("Evaluation model output did not include loss.")
        loss_sum = output.loss.detach().float()
        if not use_loss_sum:
            loss_sum = loss_sum * token_count
        metrics = torch.stack((loss_sum, token_count)).reshape(1, 2)
        gathered_metrics = accelerator.gather_for_metrics(metrics)
        total_loss += gathered_metrics[:, 0].sum()
        total_tokens += gathered_metrics[:, 1].sum()

    if was_training:
        model.train()
    if total_tokens.item() == 0:
        raise ValueError("Evaluation produced zero valid causal-LM tokens.")
    return loss_to_metric_values(total_loss / total_tokens)


def is_step_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not path.name.startswith(STEP_CHECKPOINT_PREFIX):
        return False
    step_part = path.name.removeprefix(STEP_CHECKPOINT_PREFIX)
    return len(step_part) == 6 and step_part.isdigit()


def checkpoint_step(path: Path) -> int:
    return int(path.name.removeprefix(STEP_CHECKPOINT_PREFIX))


def resolve_resume_checkpoint(
    resume_from_checkpoint: Path,
    output_dir: Path,
) -> Path:
    if str(resume_from_checkpoint) != "latest":
        return resume_from_checkpoint

    latest_path = output_dir / LATEST_CHECKPOINT_NAME
    if not latest_path.exists():
        raise FileNotFoundError(
            f"--resume-from-checkpoint latest requires {latest_path} to exist."
        )

    checkpoint_name = latest_path.read_text(encoding="utf-8").strip()
    if not checkpoint_name:
        raise ValueError(f"{latest_path} is empty.")

    checkpoint_path = output_dir / checkpoint_name
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"{latest_path} points to missing checkpoint directory: {checkpoint_path}"
        )
    return checkpoint_path


def update_latest_checkpoint(output_root: Path, checkpoint_dir: Path) -> None:
    relative_name = checkpoint_dir.relative_to(output_root)
    (output_root / LATEST_CHECKPOINT_NAME).write_text(
        relative_name.as_posix(),
        encoding="utf-8",
    )


def prune_old_checkpoints(output_root: Path, keep_last_checkpoints: int) -> list[Path]:
    if keep_last_checkpoints <= 0 or not output_root.exists():
        return []

    checkpoints = sorted(
        (
            path
            for path in output_root.iterdir()
            if is_step_checkpoint(path)
        ),
        key=checkpoint_step,
    )
    stale_checkpoints = checkpoints[:-keep_last_checkpoints]
    for checkpoint_path in stale_checkpoints:
        shutil.rmtree(checkpoint_path)
    return stale_checkpoints


def save_checkpoint(
    model: LoopedTransformerForCausalLM,
    tokenizer: Any,
    args: argparse.Namespace,
    output_dir: Path,
    accelerator: Accelerator,
    progress: TrainingProgress,
) -> None:
    output_root = output_dir.parent
    tmp_output_dir = output_dir.with_name(f"{output_dir.name}.tmp")

    if accelerator.is_main_process and tmp_output_dir.exists():
        shutil.rmtree(tmp_output_dir)
    accelerator.wait_for_everyone()

    tmp_output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.save_state(str(tmp_output_dir))

    if accelerator.is_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.zero_pad_token_embedding()
        unwrapped_model.save_pretrained(
            str(tmp_output_dir),
            save_function=accelerator.save,
        )
        tokenizer.save_pretrained(str(tmp_output_dir))
        (tmp_output_dir / TRAINING_ARGS_NAME).write_text(
            json.dumps(build_training_args_snapshot(args), indent=2, default=str),
            encoding="utf-8",
        )
        (tmp_output_dir / TRAINER_STATE_NAME).write_text(
            json.dumps(progress.state_dict(), indent=2),
            encoding="utf-8",
        )

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        tmp_output_dir.replace(output_dir)
        if is_step_checkpoint(output_dir):
            update_latest_checkpoint(output_root, output_dir)
            prune_old_checkpoints(output_root, args.keep_last_checkpoints)

    accelerator.wait_for_everyone()


def add_trackio_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Trackio logging")
    group.add_argument("--trackio-project", default="looped-transformers-10m")
    group.add_argument("--trackio-run-name", default=None)
    group.add_argument("--trackio-group", default=None)
    group.add_argument("--trackio-space-id", default=None)
    group.add_argument("--trackio-server-url", default=None)
    group.add_argument("--trackio-bucket-id", default=None)
    group.add_argument(
        "--trackio-private",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    group.add_argument(
        "--trackio-resume",
        choices=("never", "allow", "must"),
        default="never",
    )
    group.add_argument(
        "--trackio-auto-log-gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    group.add_argument("--trackio-gpu-log-interval", type=float, default=10.0)
    group.add_argument("--trackio-webhook-url", default=None)
    group.add_argument("--trackio-webhook-min-level", default=None)
    group.add_argument(
        "--trackio-split-train-eval-runs",
        action="store_true",
        help=(
            "Log train and eval loss to separate logical runs with the same "
            "`loss` metric so Trackio can overlay them in one plot."
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TinyStories training script for the 10M looped transformer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-name-or-path",
        default=None,
        help="Config JSON path, or a name under configs/ with optional .json.",
    )
    parser.add_argument(
        "--architecture",
        choices=("vanilla", "hyperloop", "stable_hres"),
        default="stable_hres",
    )
    parser.add_argument(
        "--loss-implementation",
        choices=("standard", "cut_cross_entropy", "chunked_linear"),
        default="cut_cross_entropy",
        help="Loss path for causal LM training.",
    )
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=1024,
        help="Token chunk size for --loss-implementation chunked_linear.",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "tiny_stories")
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "tiny_stories_lm",
        help="Directory for tokenized and fixed-length grouped LM datasets.",
    )
    parser.add_argument(
        "--processed-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse tokenized/grouped datasets saved under --processed-data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "tiny_stories_10m",
    )
    parser.add_argument("--tokenizer-name-or-path", default=None)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=REPO_ROOT / "data" / "tiny_stories_tokenizer",
    )
    parser.add_argument("--tokenizer-vocab-size", type=int, default=None)
    parser.add_argument(
        "--strict-tokenizer-vocab-size",
        action="store_true",
        help="Require tokenizer vocab size to match the loaded model config exactly.",
    )
    parser.add_argument("--tokenizer-train-examples", type=int, default=100_000)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "Maximum optimizer steps. When omitted with --epochs, the epoch "
            f"count is not capped. Defaults to {DEFAULT_MAX_STEPS} only when "
            "--epochs is also omitted."
        ),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "muon"),
        default=DEFAULT_OPTIMIZER,
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--muon-learning-rate",
        type=float,
        default=None,
        help="Muon learning rate. Defaults to --learning-rate.",
    )
    parser.add_argument(
        "--lr-scheduler-type",
        choices=(
            "constant",
            "constant_with_warmup",
            "linear",
            "cosine",
            "cosine_with_restarts",
            "inverse_sqrt",
        ),
        default="constant",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--muon-weight-decay",
        type=float,
        default=None,
        help="Muon weight decay. Defaults to --weight-decay.",
    )
    parser.add_argument("--muon-momentum", type=float, default=DEFAULT_MUON_MOMENTUM)
    parser.add_argument(
        "--muon-nesterov",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_MUON_NESTEROV,
    )
    parser.add_argument("--muon-ns-steps", type=int, default=DEFAULT_MUON_NS_STEPS)
    parser.add_argument("--muon-eps", type=float, default=DEFAULT_MUON_EPS)
    parser.add_argument(
        "--muon-adjust-lr-fn",
        choices=("original", "match_rms_adamw"),
        default=DEFAULT_MUON_ADJUST_LR_FN,
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--keep-last-checkpoints",
        type=int,
        default=3,
        help="Keep only the newest N step checkpoints. Use 0 to disable pruning.",
    )
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument(
        "--preprocessing-num-workers",
        type=int,
        default=4,
        help="Workers for tokenization/chunking. Use 0 to disable multiprocessing.",
    )
    parser.add_argument("--preprocessing-batch-size", type=int, default=1000)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--dataloader-prefetch-factor", type=int, default=2)
    parser.add_argument("--train-drop-last", action="store_true")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint directory, or 'latest'. Optimizer and scheduler "
            "defaults are inherited from the checkpoint unless explicitly set."
        ),
    )
    parser.add_argument(
        "--allow-incompatible-resume",
        action="store_true",
        help=(
            "Bypass strict checkpoint compatibility checks. This can load "
            "optimizer/model/tokenizer state with mismatched semantics."
        ),
    )
    parser.add_argument(
        "--mixed-precision",
        choices=("no", "fp16", "bf16", "fp8"),
        default="no",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--loss-label-validation",
        choices=sorted(LOSS_LABEL_VALIDATION_MODES),
        default="startup",
        help=(
            "Validate non-empty shifted labels every training step, once at "
            "startup, or not at all. The startup mode keeps direct model calls "
            "safe while avoiding a per-step CUDA synchronization in this trainer."
        ),
    )
    parser.add_argument(
        "--loss-assume-all-valid-labels",
        action="store_true",
        help=(
            "Use the all-valid fast path for cut_cross_entropy loss. Enable only "
            "when labels[..., 1:] never contain -100 after batch preparation."
        ),
    )
    parser.add_argument(
        "--assume-full-attention-mask",
        action="store_true",
        help=(
            "Assume every token is visible in packed LM batches. This skips "
            "per-batch label masking and omits attention_mask from model calls, "
            "allowing causal SDPA fast paths. Do not enable with padded batches."
        ),
    )
    parser.add_argument(
        "--torch-compile",
        action="store_true",
        help=(
            "Compile the training model before Accelerator.prepare. This speeds "
            "fixed-shape CUDA training after the initial compile warmup."
        ),
    )
    parser.add_argument(
        "--torch-compile-mode",
        choices=TORCH_COMPILE_MODES,
        default="default",
        help="torch.compile mode to use when --torch-compile is enabled.",
    )
    parser.add_argument(
        "--torch-compile-dynamic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Allow dynamic shapes in torch.compile. Keep disabled for fixed "
            "batch/sequence training speed; enable when shapes vary in one run."
        ),
    )
    parser.add_argument(
        "--torch-compile-fullgraph",
        action="store_true",
        help=(
            "Require torch.compile to capture the whole model graph. This is "
            "useful for debugging graph breaks but can make runs fail earlier."
        ),
    )
    parser.add_argument(
        "--train-loops",
        type=int,
        default=None,
        help=(
            "Override the loop count for vanilla recurrence experiments. "
            "Hyperloop-style architectures require this to match config.num_loops."
        ),
    )
    parser.add_argument("--cpu", action="store_true")
    add_trackio_args(parser)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    args._provided_cli_options = collect_provided_cli_options(sys.argv[1:])
    apply_training_limit_defaults(args)
    return args


def apply_training_limit_defaults(args: argparse.Namespace) -> None:
    if args.max_steps is None and args.epochs is None:
        args.max_steps = DEFAULT_MAX_STEPS


def validate_training_args(args: argparse.Namespace) -> None:
    if args.max_steps is None and args.epochs is None:
        raise ValueError("Either --max-steps or --epochs must be set.")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1.")
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.seq_len < 2:
        raise ValueError("--seq-len must be at least 2.")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive.")
    if (
        getattr(args, "muon_learning_rate", None) is not None
        and args.muon_learning_rate <= 0
    ):
        raise ValueError("--muon-learning-rate must be positive.")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be non-negative.")
    if (
        getattr(args, "muon_weight_decay", None) is not None
        and args.muon_weight_decay < 0
    ):
        raise ValueError("--muon-weight-decay must be non-negative.")
    if not 0.0 <= getattr(args, "muon_momentum", DEFAULT_MUON_MOMENTUM) < 1.0:
        raise ValueError("--muon-momentum must be in [0, 1).")
    if getattr(args, "muon_ns_steps", DEFAULT_MUON_NS_STEPS) < 1:
        raise ValueError("--muon-ns-steps must be at least 1.")
    if getattr(args, "muon_eps", DEFAULT_MUON_EPS) <= 0:
        raise ValueError("--muon-eps must be positive.")
    if (
        getattr(args, "optimizer", DEFAULT_OPTIMIZER) == "muon"
        and not hasattr(torch.optim, "Muon")
    ):
        raise ValueError(
            "--optimizer muon requires torch.optim.Muon. "
            "Upgrade PyTorch or use --optimizer adamw."
        )
    if args.grad_clip < 0:
        raise ValueError("--grad-clip must be non-negative.")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be at least 1.")
    if getattr(args, "loss_label_validation", "startup") not in LOSS_LABEL_VALIDATION_MODES:
        raise ValueError(
            "--loss-label-validation must be one of: "
            + ", ".join(sorted(LOSS_LABEL_VALIDATION_MODES))
        )
    if getattr(args, "loss_chunk_size", 1024) < 1:
        raise ValueError("--loss-chunk-size must be at least 1.")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be non-negative.")
    if args.log_every < 1:
        raise ValueError("--log-every must be at least 1.")
    if args.eval_every < 0:
        raise ValueError("--eval-every must be non-negative.")
    if args.eval_steps < 1:
        raise ValueError("--eval-steps must be at least 1.")
    if args.save_every < 0:
        raise ValueError("--save-every must be non-negative.")
    if args.keep_last_checkpoints < 0:
        raise ValueError("--keep-last-checkpoints must be non-negative.")
    if args.max_train_examples is not None and args.max_train_examples < 1:
        raise ValueError("--max-train-examples must be at least 1.")
    if args.max_val_examples is not None and args.max_val_examples < 1:
        raise ValueError("--max-val-examples must be at least 1.")
    if args.preprocessing_num_workers < 0:
        raise ValueError("--preprocessing-num-workers must be non-negative.")
    if args.preprocessing_batch_size < 1:
        raise ValueError("--preprocessing-batch-size must be at least 1.")
    if args.dataloader_num_workers < 0:
        raise ValueError("--dataloader-num-workers must be non-negative.")
    if args.dataloader_prefetch_factor < 1:
        raise ValueError("--dataloader-prefetch-factor must be at least 1.")
    if args.trackio_gpu_log_interval <= 0:
        raise ValueError("--trackio-gpu-log-interval must be positive.")
    resolve_trackio_endpoints(args)


def main() -> None:
    args = parse_args()

    resume_checkpoint: Path | None = None
    if args.resume_from_checkpoint is not None:
        resume_checkpoint = resolve_resume_checkpoint(
            args.resume_from_checkpoint,
            args.output_dir,
        )
        apply_resume_optimizer_defaults(resume_checkpoint, args)

    validate_training_args(args)

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        cpu=args.cpu,
        rng_types=(["torch", "cuda", "generator"] if torch.cuda.is_available() else ["torch", "generator"]),
        dataloader_config=DataLoaderConfiguration(
            use_stateful_dataloader=True,
            use_seedable_sampler=True,
            data_seed=args.seed,
            non_blocking=True,
        ),
        project_config=ProjectConfiguration(project_dir=str(args.output_dir)),
    )
    set_seed(args.seed)
    device = accelerator.device

    dataset = load_or_download_tiny_stories(args.data_dir)
    if args.download_only:
        print(f"Saved {DATASET_ID} to {args.data_dir}")
        return

    train_dataset = select_split(dataset, args.train_split)
    val_dataset = select_split(dataset, args.val_split)
    text_column = find_text_column(train_dataset)

    config = load_training_config(args)
    if (
        args.train_loops is not None
        and config.architecture in {"hyperloop", "stable_hres"}
        and args.train_loops != config.num_loops
    ):
        raise ValueError(
            "--train-loops must match config.num_loops for hyperloop and "
            "stable_hres because their controller parameters are loop-specific."
        )

    tokenizer = load_or_train_tokenizer(train_dataset, text_column, args, config)
    sync_config_with_tokenizer(config, tokenizer)
    update_resume_metadata_args(args, config, tokenizer, text_column)

    if resume_checkpoint is not None:
        validate_resume_compatibility(
            resume_checkpoint,
            args,
            config,
            tokenizer,
            text_column,
        )

    train_dataset = select_max_examples(train_dataset, args.max_train_examples)
    val_dataset = select_max_examples(val_dataset, args.max_val_examples)
    train_lm_dataset = load_or_build_lm_dataset(
        train_dataset,
        tokenizer,
        text_column,
        args.seq_len,
        args.preprocessing_num_workers,
        args.preprocessing_batch_size,
        args.train_split,
        args.processed_data_dir,
        args.processed_cache,
        args.max_train_examples,
    )
    val_lm_dataset = load_or_build_lm_dataset(
        val_dataset,
        tokenizer,
        text_column,
        args.seq_len,
        args.preprocessing_num_workers,
        args.preprocessing_batch_size,
        args.val_split,
        args.processed_data_dir,
        args.processed_cache,
        args.max_val_examples,
    )
    if args.loss_label_validation == "startup":
        validate_lm_dataset_has_causal_targets(
            train_lm_dataset,
            split_label=args.train_split,
        )
        validate_lm_dataset_has_causal_targets(
            val_lm_dataset,
            split_label=args.val_split,
        )
    if args.assume_full_attention_mask:
        validate_lm_dataset_has_full_attention_mask(
            train_lm_dataset,
            split_label=args.train_split,
        )
        validate_lm_dataset_has_full_attention_mask(
            val_lm_dataset,
            split_label=args.val_split,
        )
    validate_labels_every_step = args.loss_label_validation == "every_step"

    model = LoopedTransformerForCausalLM(config)
    model.train()

    pin_memory = device.type == "cuda"
    if args.train_drop_last and len(train_lm_dataset) < args.batch_size:
        raise ValueError(
            "--train-drop-last would produce zero train batches because "
            f"train_blocks={len(train_lm_dataset)} < batch_size={args.batch_size}."
        )
    train_dataloader = make_dataloader(
        train_lm_dataset,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
        num_workers=args.dataloader_num_workers,
        pin_memory=pin_memory,
        drop_last=args.train_drop_last,
        prefetch_factor=args.dataloader_prefetch_factor,
    )
    val_dataloader = make_dataloader(
        val_lm_dataset,
        args.batch_size,
        shuffle=False,
        seed=args.seed + 1,
        num_workers=args.dataloader_num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        prefetch_factor=args.dataloader_prefetch_factor,
    )

    optimizer_steps_per_epoch = (
        len(train_dataloader) + args.gradient_accumulation_steps - 1
    ) // args.gradient_accumulation_steps
    effective_max_steps = compute_effective_max_steps(
        args.max_steps,
        args.epochs,
        optimizer_steps_per_epoch,
    )

    optimizer_setup = build_optimizer_setup(
        model,
        args,
        args.lr_scheduler_type,
        args.warmup_steps,
        effective_max_steps,
    )
    if args.torch_compile:
        accelerator.print(
            json.dumps(
                {
                    "torch_compile": "enabled",
                    "mode": args.torch_compile_mode,
                    "dynamic": args.torch_compile_dynamic,
                    "fullgraph": args.torch_compile_fullgraph,
                }
            )
        )
        model = compile_training_model(model, args)

    prepared = accelerator.prepare(
        model,
        *optimizer_setup.optimizers,
        train_dataloader,
        val_dataloader,
        *optimizer_setup.schedulers,
    )
    model = prepared[0]
    optimizer_count = len(optimizer_setup.optimizers)
    optimizer_setup.optimizers = list(prepared[1 : 1 + optimizer_count])
    dataloader_start = 1 + optimizer_count
    train_dataloader = prepared[dataloader_start]
    val_dataloader = prepared[dataloader_start + 1]
    optimizer_setup.schedulers = list(prepared[dataloader_start + 2 :])

    progress = TrainingProgress()
    accelerator.register_for_checkpointing(progress)
    accelerator.register_for_checkpointing(train_dataloader)

    if resume_checkpoint is not None:
        accelerator.print(
            json.dumps(
                {
                    "checkpoint_load": "starting",
                    "requested_checkpoint": str(args.resume_from_checkpoint),
                    "resolved_checkpoint": str(resume_checkpoint),
                }
            )
        )
        accelerator.load_state(str(resume_checkpoint))
        zero_model_pad_token_embedding(model, accelerator)
        accelerator.print(
            json.dumps(
                {
                    "checkpoint_load": "complete",
                    "requested_checkpoint": str(args.resume_from_checkpoint),
                    "resumed_from": str(resume_checkpoint),
                    **progress.state_dict(),
                }
            )
        )

    parameters = count_parameters(model)
    run_summary = {
        "dataset": DATASET_ID,
        "data_dir": str(args.data_dir),
        "architecture": args.architecture,
        "config_name_or_path": args.config_name_or_path,
        "resolved_config_path": args.resolved_config_path,
        "config_hash": args.config_hash,
        "loss_implementation": args.loss_implementation,
        "loss_chunk_size": args.loss_chunk_size,
        "loss_label_validation": args.loss_label_validation,
        "loss_assume_all_valid_labels": args.loss_assume_all_valid_labels,
        "assume_full_attention_mask": args.assume_full_attention_mask,
        "torch_compile": args.torch_compile,
        "torch_compile_mode": (
            args.torch_compile_mode if args.torch_compile else None
        ),
        "torch_compile_dynamic": (
            args.torch_compile_dynamic if args.torch_compile else None
        ),
        "torch_compile_fullgraph": (
            args.torch_compile_fullgraph if args.torch_compile else None
        ),
        "parameters": parameters,
        "device": str(device),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "effective_max_steps": effective_max_steps,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "optimizer": args.optimizer,
        **optimizer_setup.parameter_counts,
        "muon_learning_rate": (
            resolve_muon_learning_rate(args)
            if args.optimizer == "muon"
            else None
        ),
        "muon_weight_decay": (
            resolve_muon_weight_decay(args)
            if args.optimizer == "muon"
            else None
        ),
        "muon_momentum": args.muon_momentum if args.optimizer == "muon" else None,
        "muon_nesterov": args.muon_nesterov if args.optimizer == "muon" else None,
        "muon_ns_steps": args.muon_ns_steps if args.optimizer == "muon" else None,
        "muon_eps": args.muon_eps if args.optimizer == "muon" else None,
        "muon_adjust_lr_fn": (
            args.muon_adjust_lr_fn
            if args.optimizer == "muon"
            else None
        ),
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": args.warmup_steps,
        "preprocessing_num_workers": args.preprocessing_num_workers,
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_prefetch_factor": (
            args.dataloader_prefetch_factor if args.dataloader_num_workers > 0 else None
        ),
        "train_drop_last": args.train_drop_last,
        "tokenizer_vocab_size": len(tokenizer),
        "config_vocab_size": config.vocab_size,
        "pad_token_id": config.pad_token_id,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "train_blocks": len(train_lm_dataset),
        "validation_blocks": len(val_lm_dataset),
        "trackio_project": args.trackio_project,
        "trackio_run_name": args.trackio_run_name,
        "trackio_group": resolve_trackio_group(args),
    }

    trackio_config = build_trackio_config(
        args,
        parameters,
        device,
        len(tokenizer),
        len(train_lm_dataset),
        len(val_lm_dataset),
    )
    if args.trackio_split_train_eval_runs:
        if accelerator.is_main_process:
            train_run = trackio.init(
                **build_trackio_init_kwargs(
                    args,
                    {**trackio_config, "metric_stream": "train"},
                    name=make_trackio_phase_run_name(args, "train"),
                ),
            )
            eval_run = trackio.init(
                **build_trackio_init_kwargs(
                    args,
                    {**trackio_config, "metric_stream": "eval"},
                    name=make_trackio_phase_run_name(args, "eval"),
                    auto_log_gpu=False,
                ),
            )
        else:
            train_run = None
            eval_run = None
    else:
        if accelerator.is_main_process:
            train_run = trackio.init(
                **build_trackio_init_kwargs(
                    args,
                    trackio_config,
                ),
            )
            eval_run = train_run
        else:
            train_run = None
            eval_run = None

    accelerator.print(json.dumps(run_summary, indent=2))
    run_metadata_metrics = {
        "parameters": parameters,
        **optimizer_setup.parameter_counts,
        "tokenizer_vocab_size": len(tokenizer),
        "train_blocks": len(train_lm_dataset),
        "validation_blocks": len(val_lm_dataset),
    }
    if train_run is not None:
        train_run.log(
            run_metadata_metrics,
            step=0,
        )
        if eval_run is not train_run:
            eval_run.log(
                run_metadata_metrics,
                step=0,
            )

    train_log_tokens = 0.0
    train_log_steps = 0
    synchronize_for_timing(accelerator.device)
    train_log_started_at = time.perf_counter()

    try:
        while not should_stop_training(progress, args.max_steps, args.epochs):
            completed_epoch = False
            batches_per_epoch = len(train_dataloader)
            batch_window: list[dict[str, torch.Tensor]] = []
            for batch_index, batch in enumerate(train_dataloader):
                batch_window.append(batch)
                window_is_full = len(batch_window) == args.gradient_accumulation_steps
                epoch_is_ending = batch_index + 1 >= batches_per_epoch
                if not window_is_full and not epoch_is_ending:
                    continue

                model_batches = [
                    prepare_causal_lm_batch(
                        window_batch,
                        assume_full_attention_mask=args.assume_full_attention_mask,
                    )
                    for window_batch in batch_window
                ]
                local_window_tokens = torch.zeros(
                    (),
                    device=accelerator.device,
                    dtype=torch.float32,
                )
                for model_batch in model_batches:
                    local_window_tokens = local_window_tokens + causal_lm_token_count(
                        model_batch["labels"],
                        assume_all_valid=args.loss_assume_all_valid_labels,
                    ).to(accelerator.device)
                global_window_tokens = global_token_count(
                    local_window_tokens,
                    accelerator,
                )
                loss_scale = token_normalized_loss_scale(
                    global_window_tokens,
                    accelerator,
                    args.gradient_accumulation_steps,
                )
                # Manage the accumulation window explicitly so the denominator is
                # the total token count across all microbatches in the window.
                local_window_loss_sum = torch.zeros(
                    (),
                    device=accelerator.device,
                    dtype=torch.float32,
                )
                grad_norm = None

                for microbatch_index, model_batch in enumerate(model_batches):
                    sync_microbatch = microbatch_index + 1 == len(model_batches)
                    sync_context = (
                        contextlib.nullcontext()
                        if sync_microbatch
                        else accelerator.no_sync(model)
                    )
                    with sync_context:
                        loss_sum = model(
                            **model_batch,
                            num_loops=args.train_loops,
                            loss_reduction="sum",
                            validate_labels=validate_labels_every_step,
                            loss_assume_all_valid=args.loss_assume_all_valid_labels,
                        ).loss
                        if loss_sum is None:
                            raise ValueError("Training model output did not include loss.")
                        local_window_loss_sum = (
                            local_window_loss_sum + loss_sum.detach().float()
                        )
                        accelerator.backward(loss_sum * loss_scale)

                if args.grad_clip > 0:
                    grad_norm = accelerator.clip_grad_norm_(
                        model.parameters(),
                        args.grad_clip,
                    )
                else:
                    grad_norm = compute_total_grad_norm(model.parameters())

                for optimizer in optimizer_setup.optimizers:
                    optimizer.step()

                zero_model_pad_token_embedding(model, accelerator)

                for scheduler in optimizer_setup.schedulers:
                    scheduler.step()

                for optimizer in optimizer_setup.optimizers:
                    optimizer.zero_grad(set_to_none=True)

                progress.global_step += 1
                step = progress.global_step

                loss_metrics = torch.stack(
                    (local_window_loss_sum, local_window_tokens),
                ).reshape(1, 2)
                gathered_loss_metrics = accelerator.gather_for_metrics(loss_metrics)
                mean_loss = (
                    gathered_loss_metrics[:, 0].sum()
                    / gathered_loss_metrics[:, 1].sum()
                )
                train_log_tokens += float(gathered_loss_metrics[:, 1].sum().cpu())
                train_log_steps += 1
                batch_window = []
                logged_train_metrics = False

                if step == 1 or step % args.log_every == 0:
                    synchronize_for_timing(accelerator.device)
                    train_log_finished_at = time.perf_counter()
                    train_log_elapsed = train_log_finished_at - train_log_started_at
                    train_step_time = train_log_elapsed / max(train_log_steps, 1)
                    train_tokens_per_second = (
                        train_log_tokens / train_log_elapsed
                        if train_log_elapsed > 0
                        else 0.0
                    )
                    train_loss, train_perplexity = loss_to_metric_values(mean_loss)
                    train_metrics = {
                        "train_loss": train_loss,
                        "train_perplexity": train_perplexity,
                        "train_step_time_seconds": train_step_time,
                        "train_tokens_per_second": train_tokens_per_second,
                        "grad_norm": (
                            float(grad_norm.detach().float().cpu())
                            if torch.is_tensor(grad_norm)
                            else float(grad_norm or 0.0)
                        ),
                        **collect_learning_rates(optimizer_setup),
                        "epoch": progress.epoch,
                    }
                    accelerator.print(json.dumps({"step": step, **train_metrics}))

                    if accelerator.is_main_process and train_run is not None:
                        if args.trackio_split_train_eval_runs:
                            log_metrics = {
                                "loss": train_metrics["train_loss"],
                                "perplexity": train_metrics["train_perplexity"],
                                "grad_norm": train_metrics["grad_norm"],
                                "step_time_seconds": train_metrics[
                                    "train_step_time_seconds"
                                ],
                                "tokens_per_second": train_metrics[
                                    "train_tokens_per_second"
                                ],
                            }
                            log_metrics.update(
                                {
                                    key: value
                                    for key, value in train_metrics.items()
                                    if key.endswith("_learning_rate")
                                    or key == "learning_rate"
                                }
                            )
                            train_run.log(
                                log_metrics,
                                step=step,
                            )
                        else:
                            train_run.log(train_metrics, step=step)
                    logged_train_metrics = True

                if args.eval_every > 0 and step % args.eval_every == 0:
                    val_loss, val_perplexity = evaluate(
                        model,
                        val_dataloader,
                        args.eval_steps,
                        args.train_loops,
                        accelerator,
                        validate_labels=validate_labels_every_step,
                        loss_assume_all_valid=args.loss_assume_all_valid_labels,
                        assume_full_attention_mask=args.assume_full_attention_mask,
                    )
                    eval_metrics = {
                        "val_loss": val_loss,
                        "val_perplexity": val_perplexity,
                    }
                    accelerator.print(json.dumps({"step": step, **eval_metrics}))

                    if accelerator.is_main_process and eval_run is not None:
                        if args.trackio_split_train_eval_runs:
                            eval_run.log(
                                {
                                    "loss": eval_metrics["val_loss"],
                                    "perplexity": eval_metrics["val_perplexity"],
                                },
                                step=step,
                            )
                        else:
                            eval_run.log(eval_metrics, step=step)

                if args.save_every > 0 and step % args.save_every == 0:
                    save_checkpoint(
                        model,
                        tokenizer,
                        args,
                        args.output_dir / f"step_{step:06d}",
                        accelerator,
                        progress,
                    )
                    if accelerator.is_main_process and train_run is not None:
                        train_run.log({"checkpoint_saved": 1}, step=step)

                if logged_train_metrics:
                    synchronize_for_timing(accelerator.device)
                    train_log_tokens = 0.0
                    train_log_steps = 0
                    train_log_started_at = time.perf_counter()

                if should_stop_training(progress, args.max_steps, args.epochs):
                    completed_epoch = batch_index + 1 >= batches_per_epoch
                    break
            else:
                completed_epoch = True

            if completed_epoch:
                progress.epoch += 1
                epoch_log = {
                    "step": progress.global_step,
                    "epoch_completed": progress.epoch,
                }
                accelerator.print(json.dumps(epoch_log))
                if accelerator.is_main_process and train_run is not None:
                    train_run.log(
                        {"epoch_completed": progress.epoch},
                        step=progress.global_step,
                    )

        save_checkpoint(
            model,
            tokenizer,
            args,
            args.output_dir / "final",
            accelerator,
            progress,
        )
        if accelerator.is_main_process and train_run is not None:
            train_run.log({"final_checkpoint_saved": 1}, step=progress.global_step)
    finally:
        if accelerator.is_main_process:
            if train_run is not None:
                train_run.finish()
            if eval_run is not None and eval_run is not train_run:
                eval_run.finish()


if __name__ == "__main__":
    main()

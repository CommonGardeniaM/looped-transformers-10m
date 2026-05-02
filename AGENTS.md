# AGENTS.md

## Repository

This is a Python 3.13+ package for small decoder-only causal language models
compatible with Hugging Face `transformers`.

The package exports `LoopedTransformerConfig` and
`LoopedTransformerForCausalLM`. Importing `looped_transformers_10m` registers
the custom config/model with `AutoConfig` and `AutoModelForCausalLM`.

Supported architecture names:

- `vanilla`: begin blocks, shared middle loop, end blocks.
- `hyperloop`: Hyperloop-style parallel residual streams.
- `stable_hres`: Hyperloop with Parcae-style stable diagonal retention.

Default configs target roughly 10M trainable parameters and live in
`configs/`.

## Source Map

- `looped_transformers_10m/configuration_looped_transformer.py`: config
  defaults, validation, architecture names, attention type, and loss choices.
- `looped_transformers_10m/modeling_looped_transformer.py`: HF
  `PreTrainedModel` wrapper, generation support, loss selection, logits/cache
  behavior.
- `looped_transformers_10m/architectures.py`: vanilla, Hyperloop, and
  stable-H_res model flows.
- `looped_transformers_10m/layers.py`: transformer blocks, RMSNorm, MHA/MLA,
  RoPE, and KV-cache helpers.
- `looped_transformers_10m/loop_controller.py`: Hyperloop and stable-H_res
  loop controllers.
- `looped_transformers_10m/losses.py`: memory-aware causal LM loss helpers.
- `scripts/train_tiny_stories.py`: TinyStories download/tokenization/training,
  checkpointing, resume, Trackio logging, AdamW/Muon optimizer setup.
- `scripts/verify_package.py`: real 10M-class smoke tests plus save/load,
  AutoModel, and generate checks.
- `scripts/diagnose_kv_cache.py`: KV-cache diagnostics.
- `scripts/infer.py`: inference from a saved checkpoint directory.
- `tests/test_smoke.py`: broad regression coverage for config validation,
  architectures, cache/generate behavior, training helpers, and evaluation.

## Commands

- Install/update environment: `uv sync --dev`
- Run tests: `uv run pytest`
- Run one test file: `uv run pytest tests/test_smoke.py`
- Package smoke check: `uv run python scripts/verify_package.py`
- Quick local check: `uv run python quick_check.py`
- Diagnose cache: `uv run python scripts/diagnose_kv_cache.py`
- Train TinyStories: `uv run python scripts/train_tiny_stories.py`
- Inference: `uv run python scripts/infer.py --model-dir runs/tiny_stories_10m/final`

Use `uv` for dependency management and Python execution. Avoid non-`uv`
dependency or execution commands for normal repo work. The PowerShell training
wrappers also call `uv`; keep that pattern if editing them.

## Data And Artifacts

Do not treat these as source unless the task explicitly says so:

- `runs/`
- `data/hf_cache/`
- `data/tiny_stories/`
- `data/tiny_stories_lm/`
- `.pytest_cache/`
- `__pycache__/`
- `.venv/`
- `*.egg-info/`
- `unsloth_compiled_cache/`
- temporary files such as `tmp_*.py`

The checked-in TinyStories tokenizer under `data/tiny_stories_tokenizer/` is
used by the training scripts and may be referenced by examples.

## Implementation Notes

- Preserve Hugging Face save/load and `generate()` compatibility when changing
  model or config code.
- `past_key_values` are tuple-based. MLA stores compressed latent KV plus RoPE
  state, not expanded per-head K/V tensors.
- `use_cache` is disabled when `labels` are provided.
- During training with labels, logits are normally omitted unless
  `return_logits=True`; tests rely on this memory-saving behavior.
- `num_hidden_layers` is the effective depth:
  `begin + middle * num_loops + end`.
- Runtime `num_loops` overrides are mainly safe for `vanilla`. Hyperloop and
  `stable_hres` have loop-indexed controller parameters.
- If config defaults or fields change, update `configs/*.json`, README examples,
  and tests together.
- If adding a loss implementation, update `LOSS_IMPLEMENTATIONS`, model loss
  dispatch, CLI handling if needed, and tests.
- Keep validation errors early in `LoopedTransformerConfig`; many tests assert
  invalid configs fail before model construction.

## Testing Guidance

- For config, layer, cache, generation, or loss changes, run
  `uv run pytest tests/test_smoke.py`.
- For changes affecting default 10M settings, HF registration, save/load, or
  generation, also run `uv run python scripts/verify_package.py`.
- For training-script changes, include tests around argument validation,
  checkpoint resume/pruning, optimizer setup, and Trackio secret redaction when
  relevant.

## PowerShell Rules

- Keep PowerShell command input short.
- Do not use `-EncodedCommand`, Base64 command wrapping, obfuscation, or large
  one-liners.
- For complex work, prefer existing scripts, then short temporary `.ps1` or
  `.py` files.
- Use native PowerShell cmdlets for file operations.
- Prefer `rg` for searching files or text.

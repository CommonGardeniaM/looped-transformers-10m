# Looped Transformers 10M

This package implements three 10M-class decoder-only causal language models
compatible with Hugging Face `transformers`.

Implemented variants:

- **A. `vanilla`**: vanilla looped Transformer: `begin -> shared middle loop -> end`.
- **B. `hyperloop`**: Hyperloop-style loop-level hyper-connections with parallel residual streams.
- **C. `stable_hres`**: Hyperloop with Parcae-style stable diagonal retention, replacing `H_res = sigmoid(...)`
  with `H_res = exp(-softplus(lambda) * softplus(delta))`.

The default config is intentionally small but non-trivial:

```text
vocab_size=8192
hidden_size=384
num_attention_heads=6
attention_type=mla
q_lora_rank=128
kv_lora_rank=128
qk_nope_head_dim=48
qk_rope_head_dim=16
v_head_dim=64
use_cache=True
intermediate_size=1536
physical transformer blocks = 1 begin + 1 middle + 1 end
num_loops=4
num_streams=4
tied token embeddings / LM head
```

This uses Multi-head Latent Attention with latent KV caching by default and
produces roughly 10M trainable parameters per model.

## Install

From this directory:

```bash
pip install -e .
```

## Use directly

```python
import torch
from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM

config = LoopedTransformerConfig(architecture="stable_hres")
model = LoopedTransformerForCausalLM(config)

input_ids = torch.randint(3, config.vocab_size, (2, 32))
out = model(input_ids=input_ids, labels=input_ids)
out.loss.backward()
print(out.loss, out.logits)

with torch.no_grad():
    logits = model(input_ids=input_ids).logits
print(logits.shape)
```

## Use with AutoModelForCausalLM

Importing the package registers the custom config/model with `AutoConfig` and
`AutoModelForCausalLM`. Saved local checkpoints are intended to be loaded after
the package has been imported; this project does not currently write `auto_map`
metadata for standalone Hub remote-code loading.

```python
from transformers import AutoModelForCausalLM
import looped_transformers_10m  # registers Auto classes

model = AutoModelForCausalLM.from_pretrained("./some_saved_model_dir")
```

## Save/load

```python
from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM

config = LoopedTransformerConfig(architecture="hyperloop")
model = LoopedTransformerForCausalLM(config)
model.save_pretrained("./hyperloop_10m")

loaded = LoopedTransformerForCausalLM.from_pretrained("./hyperloop_10m")
```

## Generation

`generate()` works through `GenerationMixin` and uses a tuple-based KV cache.
For MLA, the cache stores compressed latent KV plus the decoupled RoPE key
component, rather than expanded per-head K/V tensors.

```python
tokens = model.generate(input_ids, max_new_tokens=16)
```

## Loop count

Vanilla looped Transformer accepts `num_loops` at forward time for test-time
recurrence experiments. Hyperloop-style variants require the executed loop count
to match `config.num_loops`, because their hyper-connection controller and loop
position parameters are loop-specific.

## TinyStories training

The training script downloads TinyStories and stores it under `data/tiny_stories`
by default. It trains or reuses a local tokenizer under
`data/tiny_stories_tokenizer` and stores tokenized/grouped language-modeling
blocks under `data/tiny_stories_lm`. These local data, tokenizer, and checkpoint
artifacts are intentionally ignored by Git.
Hugging Face dataset downloads use the default cache location from
`datasets`. The script trains or reuses a Hugging Face fast byte-level BPE
tokenizer, then tokenizes the dataset with batched `datasets.map`, groups text
into fixed length causal-LM blocks, saves those processed blocks with
`save_to_disk`, and reuses them with `load_from_disk` when the tokenizer, split,
sequence length, and preprocessing settings match. The model config stays at
the default roughly 10M trainable parameters. The default training loss uses the
cut-cross-entropy torch.compile linear CE path, so full LM-head logits are not
materialized during CUDA training.

```bash
pip install -e .
python scripts/train_tiny_stories.py --download-only
python scripts/train_tiny_stories.py --max-steps 100
python scripts/train_tiny_stories.py --epochs 1
```

Use `--no-processed-cache` to force tokenization/chunking for a run, or
`--processed-data-dir PATH` to store the processed datasets elsewhere.

For inference from a trained checkpoint, keep the checkpoint's tokenizer files
with that checkpoint directory. The source repository does not include a
pretrained tokenizer.

Training logs are sent to Trackio by default under the
`looped-transformers-10m` project. Runs are grouped by architecture unless
`--trackio-group` is set. Use `--trackio-run-name` for a readable run label.

For remote logging, pass `--trackio-space-id username/space` for a Hugging Face
Space or `--trackio-server-url http://host:port` for a self-hosted Trackio
server. When both are configured, Trackio uses the Space. For Space storage you
can also pass `--trackio-bucket-id` and `--trackio-private`. For system metrics,
use `--trackio-auto-log-gpu` / `--no-trackio-auto-log-gpu` and
`--trackio-gpu-log-interval`. Checkpoints redact Trackio write tokens and
webhook URLs before saving `training_args.json`.

Training prints and logs loss plus perplexity for both train and evaluation
steps. Trackio organizes slash-separated metric names into separate plot groups. To
overlay training and evaluation loss in one Trackio plot, use
`--trackio-split-train-eval-runs`. This creates two logical runs named
`<run>/train` and `<run>/eval` in the same group and logs both series as the
same `loss` and `perplexity` metrics, so the dashboard can compare them
directly.

Useful quick-run options:

```bash
python scripts/train_tiny_stories.py --architecture vanilla --max-steps 10 --batch-size 1 --seq-len 64 --train-loops 1
```

Training loop controls:

```bash
python scripts/train_tiny_stories.py --epochs 1 --max-steps 1000
python scripts/train_tiny_stories.py --lr-scheduler-type cosine --warmup-steps 100 --train-drop-last
python scripts/train_tiny_stories.py --preprocessing-num-workers 4
python scripts/train_tiny_stories.py --dataloader-num-workers 2 --dataloader-prefetch-factor 2
python scripts/train_tiny_stories.py --cpu
```

CUDA compile controls:

```bash
python scripts/train_tiny_stories.py --torch-compile --train-drop-last --assume-full-attention-mask --loss-assume-all-valid-labels
python scripts/train_tiny_stories.py --torch-compile --torch-compile-mode reduce-overhead
python scripts/train_tiny_stories.py --torch-compile --torch-compile-dynamic
```

`--torch-compile` calls `model.compile()` before `Accelerator.prepare`, so the
inner model is compiled before any distributed wrapper is applied. The default
compile settings use `mode=default` and `dynamic=False`, which matched the
fixed-shape TinyStories batches best in local checks. If batch or sequence
shapes vary substantially within one run, use `--torch-compile-dynamic`;
otherwise prefer `--train-drop-last` to keep train batches stable. Compile is
most useful with `--assume-full-attention-mask` and
`--loss-assume-all-valid-labels`, but only enable those fast paths when packed
LM blocks contain no padding or ignored labels after shifting.

Optimizer controls:

```bash
python scripts/train_tiny_stories.py --optimizer adamw
python scripts/train_tiny_stories.py --optimizer muon --muon-adjust-lr-fn match_rms_adamw
```

Muon uses `torch.optim.Muon` for hidden `nn.Linear` weight matrices and keeps
embeddings, the tied LM head, norms, biases, and learned loop-position
parameters on AdamW. Its learning rate and weight decay default to
`--learning-rate` and `--weight-decay`; override them with
`--muon-learning-rate` and `--muon-weight-decay`. For pretraining, the
recommended starting point is `--muon-adjust-lr-fn match_rms_adamw` with the
shared AdamW-tuned learning rate and weight decay, Muon momentum `0.95`,
Nesterov enabled, and `--muon-ns-steps 5`. Muon checkpoints can only be resumed
with matching optimizer settings. Legacy checkpoints without an `optimizer`
field are treated as AdamW checkpoints.

`--epochs 1` means one full pass over the training dataloader. When both
`--epochs` and `--max-steps` are explicitly set, training stops at whichever
limit is reached first. If both are omitted, training keeps the quick-run
default of 100 optimizer steps.

At the end of each completed epoch, training prints an `epoch_completed` JSON
event and logs the same marker to Trackio.

Checkpoints are saved under `runs/tiny_stories_10m` by default. Step
checkpoints are fully resumable and the trainer keeps the newest 3 step
checkpoints by default. Change this with `--keep-last-checkpoints N`, or use
`--keep-last-checkpoints 0` to disable pruning.

The latest step checkpoint is recorded in `latest_checkpoint.txt`, so a run can
resume without hard-coding a step directory:

```bash
python scripts/train_tiny_stories.py --resume-from-checkpoint latest
```

The final checkpoint is saved under `runs/tiny_stories_10m/final` and is not
removed by step checkpoint pruning.

## Verify

```bash
python scripts/verify_package.py
python scripts/diagnose_kv_cache.py
```

The verification script checks, for all three architectures:

- forward pass
- causal LM loss
- backward pass and finite gradients
- KV cache layer count
- local `save_pretrained` / `from_pretrained`
- `AutoConfig` / `AutoModelForCausalLM`
- `generate()`

The KV-cache diagnostic script reports full-vs-cached logits differences,
prefill-vs-step cache differences, cache layer lengths, and MLA-vs-MHA cache
dimensions.

## Attention

The default attention implementation is DeepSeek-V3-style dense MLA:

- low-rank query projection: `q_a_proj -> RMSNorm -> q_b_proj`
  (`q_lora_rank=0` uses a direct `q_proj`, matching the optional DeepSeek path)
- low-rank key/value projection: `kv_a_proj_with_mqa -> RMSNorm -> kv_b_proj`
- decoupled RoPE, where only `qk_rope_head_dim` dimensions carry rotary
  position information and `qk_nope_head_dim` dimensions remain non-positional
- PyTorch SDPA on CUDA for dense no-cache/prefill attention, with the existing
  padding mask preserved
- latent KV caching for generation; decode uses the MLA projection absorption
  identity to read the compressed cache without materializing full cached K/V

Set `attention_type="mha"` in `LoopedTransformerConfig` to use the previous
full MHA path for comparison. The MHA path also supports a standard expanded
`(k, v)` cache and uses the same CUDA SDPA fast path where applicable.

## Notes

This is a compact research/reference implementation, not a throughput-optimized
LLM kernel. It uses PyTorch SDPA where it fits the existing MHA and MLA dense
attention paths, while intentionally omitting third-party Triton kernels and
sparse/custom attention kernels to keep the architecture clear and easy to
modify.

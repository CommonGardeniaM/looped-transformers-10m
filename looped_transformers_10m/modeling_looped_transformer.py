from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from .architectures import BaseLoopedTransformerModel, build_looped_transformer_model
from .configuration_looped_transformer import LoopedTransformerConfig
from .layers import AttentionCache, RMSNorm as _RMSNorm
from .losses import (
    chunked_linear_cross_entropy,
    cut_cross_entropy_loss,
    validate_non_empty_loss_labels,
)

type ForwardOutput = CausalLMOutputWithPast | tuple[
    torch.Tensor | tuple[torch.Tensor, ...],
    ...,
]


def _past_key_values_seq_len(past_key_values: Any | None) -> int:
    if past_key_values is None:
        return 0
    if not past_key_values:
        return 0
    first = past_key_values[0][0]
    if first.dim() == 4:
        return int(first.size(-2))
    return int(first.size(1))


class LoopedTransformerForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = LoopedTransformerConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = ["LoopedTransformerBlock"]
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _keys_to_ignore_on_load_missing = [r"lm_head.weight"]

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # MLA stores compressed latent KV instead of the standard per-head K/V
        # tensors expected by transformers DynamicCache.
        return False

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__(config)
        self.model: BaseLoopedTransformerModel = build_looped_transformer_model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._pad_embedding_grad_hook: Any | None = None
        self._pad_embedding_grad_hook_weight_id: int | None = None
        self.register_load_state_dict_post_hook(self._zero_pad_embedding_after_load)

        # Initializes all normal modules via _init_weights.
        self.post_init()
        # Restore special loop-controller initializations after post_init touched them.
        self.model.reset_loop_parameters()
        self.tie_weights()
        self._configure_default_generation_suppression()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, _RMSNorm):
            nn.init.ones_(module.weight)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value
        self.zero_pad_token_embedding()
        self._register_pad_embedding_gradient_hook()

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def tie_weights(self, *args: Any, **kwargs: Any) -> None:
        # transformers>=5 passes internal keyword arguments such as
        # recompute_mapping. Accept and ignore them for version compatibility.
        del args, kwargs
        if self.config.tie_word_embeddings:
            # Direct tying works across transformers versions and keeps the
            # reference implementation simple.
            self.lm_head.weight = self.model.embed_tokens.weight
        self.zero_pad_token_embedding()
        self._register_pad_embedding_gradient_hook()

    def _pad_token_id_for_embeddings(self) -> int | None:
        pad_token_id = self.config.pad_token_id
        if pad_token_id is None:
            return None

        embeddings = self.get_input_embeddings()
        weight = getattr(embeddings, "weight", None)
        if weight is None:
            return None

        pad_token_id = int(pad_token_id)
        if not 0 <= pad_token_id < weight.shape[0]:
            return None
        return pad_token_id

    def zero_pad_token_embedding(self) -> None:
        pad_token_id = self._pad_token_id_for_embeddings()
        if pad_token_id is None:
            return

        weight = self.get_input_embeddings().weight
        with torch.no_grad():
            weight[pad_token_id].zero_()

    def _zero_pad_embedding_after_load(
        self,
        module: nn.Module,
        incompatible_keys: Any,
    ) -> None:
        del module, incompatible_keys
        self.zero_pad_token_embedding()

    @staticmethod
    def _zero_pad_row_in_gradient(
        grad: torch.Tensor,
        pad_token_id: int,
    ) -> torch.Tensor:
        if grad.is_sparse:
            grad = grad.coalesce()
            indices = grad.indices()
            values = grad.values().clone()
            values[indices[0].eq(pad_token_id)] = 0
            return torch.sparse_coo_tensor(
                indices,
                values,
                grad.shape,
                dtype=grad.dtype,
                device=grad.device,
            ).coalesce()

        if grad.ndim == 0 or pad_token_id >= grad.shape[0]:
            return grad
        masked_grad = grad.clone()
        masked_grad[pad_token_id].zero_()
        return masked_grad

    def _register_pad_embedding_gradient_hook(self) -> None:
        pad_token_id = self._pad_token_id_for_embeddings()
        embeddings = self.get_input_embeddings()
        weight = getattr(embeddings, "weight", None)

        if (
            pad_token_id is None
            or weight is None
            or not isinstance(weight, torch.Tensor)
            or not weight.requires_grad
        ):
            if self._pad_embedding_grad_hook is not None:
                self._pad_embedding_grad_hook.remove()
                self._pad_embedding_grad_hook = None
                self._pad_embedding_grad_hook_weight_id = None
            return

        if self._pad_embedding_grad_hook_weight_id == id(weight):
            return

        if self._pad_embedding_grad_hook is not None:
            self._pad_embedding_grad_hook.remove()

        self._pad_embedding_grad_hook = weight.register_hook(
            lambda grad: self._zero_pad_row_in_gradient(grad, pad_token_id)
        )
        self._pad_embedding_grad_hook_weight_id = id(weight)

    def _pad_token_id_for_generation_suppression(self) -> int | None:
        pad_token_id = self.config.pad_token_id
        eos_token_id = self.config.eos_token_id
        if pad_token_id is None or pad_token_id == eos_token_id:
            return None
        return int(pad_token_id)

    def _suppress_tokens_with_pad(self, suppress_tokens: Any | None) -> list[int] | None:
        pad_token_id = self._pad_token_id_for_generation_suppression()
        if pad_token_id is None:
            return None if suppress_tokens is None else list(suppress_tokens)

        tokens = [] if suppress_tokens is None else list(suppress_tokens)
        if pad_token_id not in tokens:
            tokens.append(pad_token_id)
        return tokens

    def _configure_default_generation_suppression(self) -> None:
        generation_config = getattr(self, "generation_config", None)
        if generation_config is None or not hasattr(generation_config, "suppress_tokens"):
            return
        generation_config.suppress_tokens = self._suppress_tokens_with_pad(
            generation_config.suppress_tokens
        )

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        if "suppress_tokens" not in kwargs:
            generation_config = kwargs.get(
                "generation_config",
                getattr(self, "generation_config", None),
            )
            existing = getattr(generation_config, "suppress_tokens", None)
            suppress_tokens = self._suppress_tokens_with_pad(existing)
            if suppress_tokens is not None:
                kwargs["suppress_tokens"] = suppress_tokens
        return super().generate(*args, **kwargs)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        past_key_values: Any | None = None,
        use_cache: bool | None = None,
        return_logits: bool | None = None,
        loss_reduction: str = "mean",
        validate_labels: bool = True,
        loss_assume_all_valid: bool = False,
        **kwargs: Any,
    ) -> ForwardOutput:
        del kwargs
        if input_ids is None:
            raise ValueError("input_ids must be provided")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError(
                "labels shape must match input_ids shape for causal LM loss; "
                f"got labels shape {tuple(labels.shape)} and input_ids shape "
                f"{tuple(input_ids.shape)}"
            )
        if past_key_values is not None and not isinstance(past_key_values, tuple):
            raise ValueError("LoopedTransformerForCausalLM expects tuple past_key_values")

        return_dict = self.config.return_dict if return_dict is None else return_dict
        output_hidden_states = (
            self.config.output_hidden_states
            if output_hidden_states is None
            else output_hidden_states
        )
        use_cache = self.config.use_cache if use_cache is None else use_cache
        use_cache = bool(use_cache and labels is None)

        hidden, hidden_states, present_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_loops=num_loops,
            output_hidden_states=output_hidden_states,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        keep_logits = (
            not self.training
            if return_logits is None
            else return_logits
        )
        if labels is not None:
            if validate_labels:
                validate_non_empty_loss_labels(
                    labels,
                    ignore_index=-100,
                    shift=1,
                    loss_name="causal LM loss",
                )
            if self.config.loss_implementation == "cut_cross_entropy":
                loss = cut_cross_entropy_loss(
                    hidden,
                    self.lm_head.weight,
                    labels,
                    ignore_index=-100,
                    shift=1,
                    reduction=loss_reduction,
                    _validate_labels=False,
                    _assume_all_valid=loss_assume_all_valid,
                )
                if keep_logits:
                    logits = self.lm_head(hidden)
            elif self.config.loss_implementation == "chunked_linear":
                loss = chunked_linear_cross_entropy(
                    hidden,
                    self.lm_head.weight,
                    labels,
                    ignore_index=-100,
                    shift=1,
                    chunk_size=self.config.loss_chunk_size,
                    reduction=loss_reduction,
                    _validate_labels=False,
                )
                if keep_logits:
                    logits = self.lm_head(hidden)
            else:
                logits = self.lm_head(hidden)
                # Standard causal LM next-token loss.
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction=loss_reduction,
                )
        else:
            logits = self.lm_head(hidden)

        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=present_key_values,
            hidden_states=hidden_states,
            attentions=None,
        )
        if not return_dict:
            return output.to_tuple()
        return output

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        next_sequence_length: int | None = None,
        past_key_values: Any | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if past_key_values is not None:
            if next_sequence_length is not None:
                input_ids = input_ids[:, -next_sequence_length:]
            else:
                past_length = _past_key_values_seq_len(past_key_values)
                if input_ids.shape[1] > past_length:
                    input_ids = input_ids[:, past_length:]
                else:
                    input_ids = input_ids[:, -1:]
        elif next_sequence_length is not None:
            input_ids = input_ids[:, -next_sequence_length:]

        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache", self.config.use_cache),
            "num_loops": kwargs.get("num_loops", None),
        }
        if "output_hidden_states" in kwargs:
            model_inputs["output_hidden_states"] = kwargs["output_hidden_states"]
        return model_inputs

    @staticmethod
    def _reorder_cache(
        past_key_values: tuple[AttentionCache, ...],
        beam_idx: torch.LongTensor,
    ) -> tuple[AttentionCache, ...]:
        return tuple(
            tuple(state.index_select(0, beam_idx) for state in layer_cache)
            for layer_cache in past_key_values
        )

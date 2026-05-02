from __future__ import annotations

import torch
import torch.nn as nn

from .configuration_looped_transformer import LoopedTransformerConfig
from .layers import (
    AttentionCache,
    LoopedTransformerBlock,
    RMSNorm,
    run_stack_with_cache,
)
from .loop_controller import HyperConnectionController

type HiddenStatesOutput = tuple[
    torch.Tensor,
    tuple[torch.Tensor, ...] | None,
    tuple[AttentionCache, ...] | None,
]


class BaseLoopedTransformerModel(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.begin = nn.ModuleList(
            [LoopedTransformerBlock(config) for _ in range(config.num_begin_layers)]
        )
        self.middle = nn.ModuleList(
            [LoopedTransformerBlock(config) for _ in range(config.num_middle_layers)]
        )
        self.end = nn.ModuleList(
            [LoopedTransformerBlock(config) for _ in range(config.num_end_layers)]
        )
        self.final_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def reset_loop_parameters(self) -> None:
        pass

    def _get_num_loops(self, num_loops: int | None) -> int:
        if num_loops is None:
            loops = self.config.num_loops
        elif isinstance(num_loops, int) and not isinstance(num_loops, bool):
            loops = num_loops
        else:
            raise ValueError("num_loops must be a positive integer")
        if loops < 1:
            raise ValueError("num_loops must be >= 1")
        return loops

    def _prepare_hidden_states_with_cache(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        output_hidden_states: bool,
        past_key_values: tuple[AttentionCache, ...] | None,
        use_cache: bool,
        cache_index: int = 0,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[AttentionCache], int]:
        if input_ids is None:
            raise ValueError("input_ids must be provided")

        hidden_states_list: list[torch.Tensor] = []
        present_key_values: list[AttentionCache] = []

        x = self.embed_tokens(input_ids)
        if output_hidden_states:
            hidden_states_list.append(x)

        x, begin_presents, cache_index = run_stack_with_cache(
            self.begin,
            x,
            attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_index=cache_index,
        )
        present_key_values.extend(begin_presents)
        if output_hidden_states:
            hidden_states_list.append(x)

        return x, hidden_states_list, present_key_values, cache_index

    def _finish_hidden_states_with_cache(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None,
        hidden_states_list: list[torch.Tensor],
        output_hidden_states: bool,
        past_key_values: tuple[AttentionCache, ...] | None,
        use_cache: bool,
        present_key_values: list[AttentionCache],
        cache_index: int,
    ) -> HiddenStatesOutput:
        x, end_presents, cache_index = run_stack_with_cache(
            self.end,
            x,
            attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_index=cache_index,
        )
        present_key_values.extend(end_presents)
        x = self.final_layernorm(x)

        if output_hidden_states:
            hidden_states_list.append(x)
            hidden_states = tuple(hidden_states_list)
        else:
            hidden_states = None
        if past_key_values is not None and cache_index != len(past_key_values):
            raise ValueError("past_key_values has more layers than this model run")
        return x, hidden_states, tuple(present_key_values) if use_cache else None

class VanillaLoopedTransformerModel(BaseLoopedTransformerModel):
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
        past_key_values: tuple[AttentionCache, ...] | None = None,
        use_cache: bool = False,
    ) -> HiddenStatesOutput:
        loops = self._get_num_loops(num_loops)
        x, hidden_states_list, present_key_values, cache_index = (
            self._prepare_hidden_states_with_cache(
                input_ids,
                attention_mask,
                output_hidden_states,
                past_key_values,
                use_cache,
            )
        )

        for _ in range(loops):
            x, middle_presents, cache_index = run_stack_with_cache(
                self.middle,
                x,
                attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_index=cache_index,
            )
            present_key_values.extend(middle_presents)
            if output_hidden_states:
                hidden_states_list.append(x)

        return self._finish_hidden_states_with_cache(
            x,
            attention_mask,
            hidden_states_list,
            output_hidden_states,
            past_key_values,
            use_cache,
            present_key_values,
            cache_index,
        )


class HyperConnectionLoopedTransformerModel(BaseLoopedTransformerModel):
    update_method_name: str

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__(config)
        self.controller = HyperConnectionController(config)

    def reset_loop_parameters(self) -> None:
        self.controller.reset_parameters()

    def _get_num_loops(self, num_loops: int | None) -> int:
        loops = super()._get_num_loops(num_loops)
        if num_loops is not None and loops != self.config.num_loops:
            raise ValueError(
                "Hyperloop-style architectures require num_loops to match "
                "config.num_loops because loop-specific controller parameters "
                "are not reused cyclically."
            )
        return loops

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
        past_key_values: tuple[AttentionCache, ...] | None = None,
        use_cache: bool = False,
    ) -> HiddenStatesOutput:
        loops = self._get_num_loops(num_loops)
        x, hidden_states_list, present_key_values, cache_index = (
            self._prepare_hidden_states_with_cache(
                input_ids,
                attention_mask,
                output_hidden_states,
                past_key_values,
                use_cache,
            )
        )

        batch_size, seq_len, hidden_size = x.shape
        y = x.unsqueeze(2).expand(
            batch_size, seq_len, self.config.num_streams, hidden_size
        ).contiguous()

        update = getattr(self.controller, self.update_method_name)

        for loop_index in range(loops):
            if use_cache:
                y, middle_presents, cache_index = update(
                    y,
                    self.middle,
                    attention_mask,
                    loop_index,
                    past_key_values=past_key_values,
                    use_cache=True,
                    cache_index=cache_index,
                )
                present_key_values.extend(middle_presents)
            else:
                y = update(y, self.middle, attention_mask, loop_index)
            if output_hidden_states:
                hidden_states_list.append(y.mean(dim=2))

        return self._finish_hidden_states_with_cache(
            y.mean(dim=2),
            attention_mask,
            hidden_states_list,
            output_hidden_states,
            past_key_values,
            use_cache,
            present_key_values,
            cache_index,
        )


class HyperloopTransformerModel(HyperConnectionLoopedTransformerModel):
    update_method_name = "hyperloop_update"


class StableHResLoopedTransformerModel(HyperConnectionLoopedTransformerModel):
    update_method_name = "stable_update"


def build_looped_transformer_model(config: LoopedTransformerConfig) -> BaseLoopedTransformerModel:
    if config.architecture == "vanilla":
        return VanillaLoopedTransformerModel(config)
    if config.architecture == "hyperloop":
        return HyperloopTransformerModel(config)
    if config.architecture == "stable_hres":
        return StableHResLoopedTransformerModel(config)
    raise ValueError(f"Unknown architecture: {config.architecture}")

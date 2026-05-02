from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_looped_transformer import LoopedTransformerConfig
from .layers import (
    AttentionCache,
    LoopedTransformerBlock,
    rms_norm_function,
    run_stack_with_cache,
)


def _inverse_softplus(x: float) -> float:
    # Stable enough for positive scalar initialization constants.
    return math.log(math.expm1(float(x)))


def _logit(x: float) -> float:
    x = min(max(float(x), 1e-6), 1.0 - 1e-6)
    return math.log(x / (1.0 - x))


def _init_projection_rows(
    linear: nn.Linear,
    start: int,
    stop: int,
    bias: float,
    std: float,
) -> None:
    nn.init.normal_(linear.weight[start:stop], mean=0.0, std=std)
    nn.init.constant_(linear.bias[start:stop], bias)


def _weighted_stream_sum(weights: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    return (weights.unsqueeze(-1) * streams).sum(dim=2)


class HyperConnectionController(nn.Module):
    """Loop-level Hyperloop controller.

    It maps flattened parallel residual streams [B, T, n_streams * hidden]
    to read/write/retention gates for each loop.
    """

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.config = config
        n = config.num_streams
        flat_dim = config.num_streams * config.hidden_size

        if config.architecture == "hyperloop":
            self.hyper_proj = nn.ModuleList(
                [nn.Linear(flat_dim, 3 * n) for _ in range(config.num_loops)]
            )
            self.alpha_pre = nn.Parameter(torch.ones(config.num_loops))
            self.alpha_post = nn.Parameter(torch.ones(config.num_loops))
            self.alpha_res = nn.Parameter(torch.ones(config.num_loops))
        elif config.architecture == "stable_hres":
            self.stable_proj = nn.ModuleList(
                [nn.Linear(flat_dim, 4 * n) for _ in range(config.num_loops)]
            )
            self.alpha_stable_pre = nn.Parameter(torch.ones(config.num_loops))
        else:
            raise ValueError(f"Unsupported hyper-connection architecture: {config.architecture}")

        self.loop_pos = nn.Parameter(torch.zeros(config.num_loops, config.hidden_size))

    def reset_parameters(self) -> None:
        config = self.config
        n = config.num_streams
        flat_dim = config.num_streams * config.hidden_size
        controller_std = config.initializer_range / math.sqrt(flat_dim)

        # Hyperloop initialization.
        # The begin state is duplicated across streams. If controller rows are
        # zero/symmetric, every stream receives identical gates and identical
        # gradients forever. Keep the gate centers stable, but initialize the
        # learned projections independently so Hyperloop's matrix-valued stream
        # can actually diversify. The fan-in scaling keeps the initial gates
        # close to their stable centers instead of making them highly routed
        # before training.
        pre_bias = _logit(1.0 / n)
        res_init = 0.88
        res_bias = _logit(res_init)

        if config.architecture == "hyperloop":
            for lin in self.hyper_proj:
                _init_projection_rows(lin, 0, n, pre_bias, controller_std)
                _init_projection_rows(lin, n, 2 * n, 0.0, controller_std)
                _init_projection_rows(lin, 2 * n, 3 * n, res_bias, controller_std)

        # Parcae-style stable retention initialization:
        # retention a = exp(-softplus(lambda) * softplus(delta)).
        target_retention = min(max(config.stable_init_retention, 1e-3), 1.0 - 1e-4)
        target_lam = -math.log(target_retention)
        target_dt = 1.0
        lam_bias = _inverse_softplus(target_lam)
        dt_bias = _inverse_softplus(target_dt)

        if config.architecture == "stable_hres":
            for lin in self.stable_proj:
                _init_projection_rows(lin, 0, n, 0.0, controller_std)
                _init_projection_rows(lin, n, 2 * n, lam_bias, controller_std)
                _init_projection_rows(lin, 2 * n, 3 * n, dt_bias, controller_std)
                _init_projection_rows(lin, 3 * n, 4 * n, 0.0, controller_std)

        nn.init.normal_(self.loop_pos, mean=0.0, std=config.initializer_range)
        if config.architecture == "hyperloop":
            nn.init.ones_(self.alpha_pre)
            nn.init.ones_(self.alpha_post)
            nn.init.ones_(self.alpha_res)
        if config.architecture == "stable_hres":
            nn.init.ones_(self.alpha_stable_pre)

    def hyperloop_update(
        self,
        y: torch.Tensor,
        middle_stack: Iterable[LoopedTransformerBlock],
        attention_mask: torch.Tensor | None,
        loop_index: int,
        past_key_values: tuple[AttentionCache, ...] | None = None,
        use_cache: bool = False,
        cache_index: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, list[AttentionCache], int]:
        config = self.config
        if loop_index >= config.num_loops:
            raise ValueError("loop_index must be less than config.num_loops")
        i = loop_index

        z = rms_norm_function(y.flatten(2), config.rms_norm_eps)
        projection = self.hyper_proj[i]
        pre_logits, post_logits, res_logits = F.linear(z, projection.weight, None).chunk(
            3,
            dim=-1,
        )
        pre_bias, post_bias, res_bias = projection.bias.chunk(3, dim=0)
        h_pre = torch.sigmoid(self.alpha_pre[i] * pre_logits + pre_bias)
        h_post = 2.0 * torch.sigmoid(self.alpha_post[i] * post_logits + post_bias)
        h_res = torch.sigmoid(self.alpha_res[i] * res_logits + res_bias)

        x = _weighted_stream_sum(h_pre, y)
        x, present_key_values, cache_index = run_stack_with_cache(
            middle_stack,
            x,
            attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_index=cache_index,
        )
        x = x + self.loop_pos[i].view(1, 1, -1)

        y = h_res.unsqueeze(-1) * y + h_post.unsqueeze(-1) * x.unsqueeze(2)
        if use_cache:
            return y, present_key_values, cache_index
        return y

    def stable_update(
        self,
        y: torch.Tensor,
        middle_stack: Iterable[LoopedTransformerBlock],
        attention_mask: torch.Tensor | None,
        loop_index: int,
        past_key_values: tuple[AttentionCache, ...] | None = None,
        use_cache: bool = False,
        cache_index: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, list[AttentionCache], int]:
        config = self.config
        if loop_index >= config.num_loops:
            raise ValueError("loop_index must be less than config.num_loops")
        i = loop_index

        z = rms_norm_function(y.flatten(2), config.rms_norm_eps)
        pre_logits, lam_logits, dt_logits, inject_logits = self.stable_proj[i](z).chunk(
            4,
            dim=-1,
        )
        pre_logits = self.alpha_stable_pre[i] * pre_logits
        if config.use_stable_read_softmax:
            h_pre = F.softmax(pre_logits.float(), dim=-1).to(dtype=y.dtype)
        else:
            h_pre = torch.sigmoid(pre_logits)

        x = _weighted_stream_sum(h_pre, y)
        update, present_key_values, cache_index = run_stack_with_cache(
            middle_stack,
            x,
            attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_index=cache_index,
        )
        update = rms_norm_function(update + self.loop_pos[i].view(1, 1, -1), config.rms_norm_eps)

        lam = F.softplus(lam_logits) + config.stable_min_decay
        dt = F.softplus(dt_logits) + config.stable_min_decay
        retention = torch.exp(-dt * lam).to(dtype=y.dtype)

        # Bounded injection: starts small when retention starts near 1.
        inject = (1.0 - retention) * torch.sigmoid(inject_logits).to(dtype=y.dtype)

        y = retention.unsqueeze(-1) * y + inject.unsqueeze(-1) * update.unsqueeze(2)
        if use_cache:
            return y, present_key_values, cache_index
        return y

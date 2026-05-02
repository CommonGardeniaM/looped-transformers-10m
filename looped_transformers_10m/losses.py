from __future__ import annotations

import torch
import torch.nn.functional as F


def validate_non_empty_loss_labels(
    labels: torch.Tensor,
    *,
    ignore_index: int,
    shift: int,
    loss_name: str,
) -> torch.Tensor:
    if shift < 0 or shift > labels.size(-1):
        raise ValueError(f"shift must be in [0, {labels.size(-1)}], got {shift}")

    shifted_labels = labels[..., shift:] if shift else labels
    valid_count = shifted_labels.ne(ignore_index).count_nonzero()
    if int(valid_count.item()) == 0:
        raise ValueError(
            f"{loss_name} requires at least one non-ignored label after shifting"
        )
    return valid_count


def validate_loss_hidden_labels_shape(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_name: str,
) -> None:
    if hidden.shape[:-1] != labels.shape:
        raise ValueError(
            f"{loss_name} expects labels shape to match hidden shape without "
            "the channel dimension; "
            f"got labels shape {tuple(labels.shape)} and hidden shape "
            f"{tuple(hidden.shape)}"
        )

def _linear_cross_entropy_fallback(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int,
    shift: int,
    reduction: str = "mean",
    _validate_labels: bool = True,
) -> torch.Tensor:
    if shift < 0 or shift > labels.size(-1):
        raise ValueError(f"shift must be in [0, {labels.size(-1)}], got {shift}")
    validate_loss_hidden_labels_shape(
        hidden,
        labels,
        loss_name="linear cross entropy",
    )
    if _validate_labels:
        validate_non_empty_loss_labels(
            labels,
            ignore_index=ignore_index,
            shift=shift,
            loss_name="linear cross entropy",
        )

    shifted_hidden = hidden[..., : labels.size(-1) - shift, :] if shift else hidden
    shifted_labels = labels[..., shift:] if shift else labels
    if shifted_hidden.shape[:-1] != shifted_labels.shape:
        raise ValueError(
            "linear cross entropy shifted hidden and labels shapes must match; "
            f"got shifted hidden shape {tuple(shifted_hidden.shape)} and "
            f"shifted labels shape {tuple(shifted_labels.shape)}"
        )
    flat_hidden = shifted_hidden.reshape(-1, hidden.size(-1))
    flat_labels = shifted_labels.reshape(-1)
    logits = flat_hidden @ weight.T
    return F.cross_entropy(
        logits.float(),
        flat_labels,
        ignore_index=ignore_index,
        reduction=reduction,
    )


@torch.compile(fullgraph=True, dynamic=True)
def _softcapping(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    return torch.tanh(logits / softcap) * softcap


@torch.compile(fullgraph=True, dynamic=True)
def _torch_compile_linear_cross_entropy_apply(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    softcap: float | None = None,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    logits = hidden @ weight.T

    if softcap is not None:
        logits = _softcapping(logits, softcap)

    return F.cross_entropy(
        logits.float(),
        targets,
        ignore_index=ignore_index,
        reduction=reduction,
    )


def _build_flat_valids(
    targets: torch.Tensor,
    ignore_index: int,
    shift: bool,
) -> torch.Tensor | None:
    shifted_targets = targets[..., 1:] if shift else targets.flatten()
    valids = shifted_targets.ne(ignore_index).nonzero().to(torch.int32)

    if not shift:
        if valids.numel() == targets.numel():
            return None
        return valids.squeeze(1)

    for dim in range(shifted_targets.ndim - 1):
        valids[:, dim] *= shifted_targets.stride(dim)

    return valids.sum(1)


def _handle_reduction_none(
    batch_shape: torch.Size,
    valids: torch.Tensor | None,
    shift: bool,
    loss: torch.Tensor,
) -> torch.Tensor:
    if valids is None:
        return loss.view(batch_shape)

    full_loss = loss.new_zeros((batch_shape.numel(),))
    full_loss[(valids + 1) if shift else valids] = loss
    return full_loss.view(batch_shape)


def _torch_compile_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    softcap: float | None = None,
    reduction: str = "mean",
    shift: bool = False,
    assume_all_valid: bool = False,
) -> torch.Tensor:
    if hidden.shape[:-1] != targets.shape:
        raise ValueError(
            "torch_compile linear cross entropy expects labels shape to match "
            "hidden shape without the channel dimension; "
            f"got labels shape {tuple(targets.shape)} and hidden shape "
            f"{tuple(hidden.shape)}"
        )
    if hidden.size(-1) != weight.size(1):
        raise ValueError(
            "torch_compile linear cross entropy expects hidden channel size to "
            f"match weight width; got {hidden.size(-1)} and {weight.size(1)}"
        )

    orig_batch_shape = targets.size()
    hidden = hidden.contiguous()
    targets = targets.contiguous()

    valids: torch.Tensor | None = None
    if assume_all_valid:
        if shift:
            hidden = hidden[..., :-1, :]
            targets = targets[..., 1:]
        hidden = hidden.flatten(0, -2)
        targets = targets.flatten()
    else:
        valids = _build_flat_valids(targets, ignore_index, shift)

        hidden = hidden.flatten(0, -2)
        targets = targets.flatten()

        if valids is not None:
            hidden = hidden[valids]
            targets = targets[(valids + 1) if shift else valids]

    loss = _torch_compile_linear_cross_entropy_apply(
        hidden,
        weight,
        targets,
        softcap,
        ignore_index=ignore_index,
        reduction=reduction,
    )

    if reduction == "none":
        if assume_all_valid and shift:
            return loss.view(orig_batch_shape[:-1] + (orig_batch_shape[-1] - 1,))
        if assume_all_valid:
            return loss.view(orig_batch_shape)

        loss = _handle_reduction_none(orig_batch_shape, valids, shift, loss)

        if shift:
            loss = loss[..., 1:]

    return loss

class ChunkedLinearCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int,
        shift: int,
        chunk_size: int,
        reduction: str,
        validate_labels: bool,
    ) -> torch.Tensor:
        if shift < 0 or shift > labels.size(-1):
            raise ValueError(f"shift must be in [0, {labels.size(-1)}], got {shift}")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if reduction not in {"mean", "sum"}:
            raise ValueError("chunked linear cross entropy supports mean or sum reduction")
        validate_loss_hidden_labels_shape(
            hidden,
            labels,
            loss_name="chunked linear cross entropy",
        )

        shifted_hidden = hidden[..., : labels.size(-1) - shift, :] if shift else hidden
        shifted_labels = labels[..., shift:] if shift else labels
        if shifted_hidden.shape[:-1] != shifted_labels.shape:
            raise ValueError(
                "chunked linear cross entropy shifted hidden and labels shapes "
                "must match; "
                f"got shifted hidden shape {tuple(shifted_hidden.shape)} and "
                f"shifted labels shape {tuple(shifted_labels.shape)}"
            )
        flat_hidden = shifted_hidden.reshape(-1, hidden.size(-1))
        flat_labels = shifted_labels.reshape(-1)
        valid_count = flat_labels.ne(ignore_index).count_nonzero()
        if validate_labels and int(valid_count.item()) == 0:
            raise ValueError(
                "chunked linear cross entropy requires at least one "
                "non-ignored label after shifting"
            )

        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, flat_hidden.size(0), chunk_size):
            stop = min(start + chunk_size, flat_hidden.size(0))
            logits = flat_hidden[start:stop] @ weight.T
            loss_sum.add_(F.cross_entropy(
                logits.float(),
                flat_labels[start:stop],
                ignore_index=ignore_index,
                reduction="sum",
            ))

        ctx.save_for_backward(hidden, weight, labels, valid_count)
        ctx.ignore_index = ignore_index
        ctx.shift = shift
        ctx.chunk_size = chunk_size
        ctx.reduction = reduction
        if reduction == "sum":
            return loss_sum
        return loss_sum / valid_count.to(dtype=loss_sum.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        hidden, weight, labels, valid_count = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        shift = ctx.shift
        chunk_size = ctx.chunk_size
        reduction = ctx.reduction

        shifted_hidden = hidden[..., : labels.size(-1) - shift, :] if shift else hidden
        shifted_labels = labels[..., shift:] if shift else labels
        flat_hidden = shifted_hidden.reshape(-1, hidden.size(-1))
        flat_labels = shifted_labels.reshape(-1)

        grad_flat_hidden = torch.zeros_like(flat_hidden)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        scale = grad_output.float().reshape(())
        if reduction == "mean":
            scale = scale / valid_count.to(dtype=torch.float32)

        for start in range(0, flat_hidden.size(0), chunk_size):
            stop = min(start + chunk_size, flat_hidden.size(0))
            hidden_chunk = flat_hidden[start:stop]
            label_chunk = flat_labels[start:stop]
            valid = label_chunk.ne(ignore_index)

            logits = (hidden_chunk @ weight.T).float()
            probs = torch.softmax(logits, dim=-1)
            safe_labels = label_chunk.clamp_min(0)
            probs[valid, safe_labels[valid]] -= 1.0
            probs = probs * valid.unsqueeze(1).to(dtype=probs.dtype) * scale

            grad_flat_hidden[start:stop] = (probs @ weight.float()).to(dtype=hidden.dtype)
            grad_weight.add_(probs.T @ hidden_chunk.float())

        if shift:
            grad_hidden = torch.zeros_like(hidden)
            grad_hidden[..., : labels.size(-1) - shift, :] = grad_flat_hidden.reshape(
                shifted_hidden.shape
            )
        else:
            grad_hidden = grad_flat_hidden.reshape(hidden.shape)

        return (
            grad_hidden,
            grad_weight.to(dtype=weight.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    shift: int = 1,
    chunk_size: int = 1024,
    reduction: str = "mean",
    _validate_labels: bool = True,
) -> torch.Tensor:
    return ChunkedLinearCrossEntropyFunction.apply(
        hidden,
        weight,
        labels,
        ignore_index,
        shift,
        chunk_size,
        reduction,
        _validate_labels,
    )


def cut_cross_entropy_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    shift: int = 1,
    reduction: str = "mean",
    _validate_labels: bool = True,
    _assume_all_valid: bool = False,
) -> torch.Tensor:
    if shift not in (0, 1):
        raise ValueError("cut_cross_entropy supports shift 0 or 1")
    validate_loss_hidden_labels_shape(
        hidden,
        labels,
        loss_name="cut cross entropy",
    )

    # CPU torch.compile requires a local C++ compiler on Windows; keep the
    # development path usable while CUDA training still uses CCE.
    if hidden.device.type == "cpu":
        return _linear_cross_entropy_fallback(
            hidden,
            weight,
            labels,
            ignore_index=ignore_index,
            shift=shift,
            reduction=reduction,
            _validate_labels=_validate_labels,
        )

    if _validate_labels:
        validate_non_empty_loss_labels(
            labels,
            ignore_index=ignore_index,
            shift=shift,
            loss_name="cut cross entropy",
        )

    return _torch_compile_linear_cross_entropy(
        hidden,
        weight,
        labels,
        ignore_index=ignore_index,
        shift=bool(shift),
        reduction=reduction,
        assume_all_valid=_assume_all_valid,
    )

"""Action-learning primitives with explicit masks and frozen feature extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Union

import torch
from torch import Tensor, nn


PathLike = Union[str, Path]


def freeze_backbone(model: nn.Module) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


@torch.no_grad()
def extract_frozen_hidden_states(
    model: nn.Module,
    model_inputs: Mapping[str, Any],
    layer_indices: Sequence[int],
) -> tuple[Tensor, ...]:
    """Return detached hidden states from requested API tuple indices.

    Pin the backbone and record whether index 0 represents embeddings or a transformer
    block. This helper does not infer token/message spans or KV-cache behavior.
    """
    freeze_backbone(model)
    output = model(**dict(model_inputs), output_hidden_states=True, use_cache=False)
    all_states = getattr(output, "hidden_states", None)
    if all_states is None:
        raise RuntimeError("backbone did not return hidden_states")
    if not layer_indices:
        raise ValueError("layer_indices must be non-empty")
    selected = []
    for index in layer_indices:
        try:
            state = all_states[index]
        except IndexError as exc:
            raise ValueError("hidden-state index out of range: {}".format(index)) from exc
        if not isinstance(state, Tensor) or state.ndim != 3:
            raise RuntimeError("expected hidden states with shape [B,S,D]")
        selected.append(state.detach())
    return tuple(selected)


def masked_l1_action_loss(
    prediction: Tensor, target: Tensor, valid_mask: Tensor
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    if valid_mask.shape == prediction.shape[:2]:
        valid_mask = valid_mask.unsqueeze(-1).expand_as(prediction)
    elif valid_mask.shape != prediction.shape:
        raise ValueError("valid_mask must have shape [B,H] or [B,H,D]")
    weights = valid_mask.to(dtype=prediction.dtype)
    denominator = weights.sum()
    if denominator.item() == 0:
        raise ValueError("valid_mask must select at least one action coordinate")
    return ((prediction - target).abs() * weights).sum() / denominator


def save_adapter_checkpoint(
    path: PathLike,
    model: nn.Module,
    metadata: Mapping[str, Any],
    optimizer: torch.optim.Optimizer = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "metadata": dict(metadata),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_adapter_checkpoint(
    path: PathLike, model: nn.Module, map_location: Any = "cpu"
) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    return payload.get("metadata", {})

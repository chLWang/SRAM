"""Reusable protocol-local loss contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from common.graph import StatePrediction


@dataclass(frozen=True)
class ProtocolLoss:
    total: torch.Tensor
    components: Mapping[str, torch.Tensor]


def _class_balanced_weights(state: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(state, minlength=3).to(torch.float32)
    present = counts > 0
    weights = torch.zeros_like(counts)
    weights[present] = counts[present].sum() / counts[present]
    weights[present] = weights[present] / weights[present].mean()
    return weights


def protocol_loss(
    prediction: StatePrediction,
    target: Mapping[str, torch.Tensor],
    config: Mapping[str, Any],
) -> ProtocolLoss:
    """Protocol-local voltage, state, tail, and boundary objective."""
    state = target["state"].long().to(prediction.state_logits.device)
    value = target["value_norm"].to(prediction.value_norm.device)
    if state.shape != prediction.state.shape or value.shape != prediction.value_norm.shape:
        raise ValueError("prediction and supervision shapes differ")
    if state.numel() == 0 or state.min() < 0 or state.max() > 2:
        raise ValueError("state supervision must contain class IDs 0, 1, or 2")
    if not torch.isfinite(value).all():
        raise ValueError("voltage supervision contains NaN/Inf")

    beta = float(config.get("huber_beta", 0.02))
    tail_fraction = float(config.get("tail_fraction", 0.05))
    if beta <= 0.0 or not 0.0 < tail_fraction <= 1.0:
        raise ValueError("loss beta and tail fraction are invalid")
    per_node = F.smooth_l1_loss(
        prediction.value_norm, value, reduction="none", beta=beta
    )
    voltage = per_node.mean()
    tail_count = max(1, int(round(tail_fraction * per_node.numel())))
    tail = torch.topk(per_node, min(tail_count, per_node.numel())).values.mean()
    state_ce = F.cross_entropy(
        prediction.state_logits,
        state,
        weight=_class_balanced_weights(state).to(prediction.state_logits.dtype),
    )

    low = state == 0
    interior = state == 1
    high = state == 2
    boundary_error = torch.zeros_like(prediction.value_norm)
    boundary_error[low] = F.relu(prediction.value_norm[low] - 0.12)
    boundary_error[interior] = (
        F.relu(0.12 - prediction.value_norm[interior])
        + F.relu(prediction.value_norm[interior] - 0.88)
    )
    boundary_error[high] = F.relu(0.88 - prediction.value_norm[high])
    boundary = boundary_error.mean()

    rail = low | high
    rail_bce_weight = float(config.get("rail_bce_weight", 0.0))
    rail_bce_reduction = str(config.get("rail_bce_reduction", "node_mean"))
    if rail_bce_reduction not in {"node_mean", "rail_class_mean"}:
        raise ValueError(
            "rail_bce_reduction must be 'node_mean' or 'rail_class_mean'"
        )
    rail_bce = torch.zeros((), device=prediction.value_norm.device)
    if rail_bce_weight > 0.0 and rail.any():
        if prediction.value_logit is None:
            raise ValueError("rail BCE requires the direct continuous-voltage logit")
        # BCE on the direct scalar voltage supplies a non-vanishing logit
        # gradient toward both rails. It never routes inference through the
        # auxiliary state head and therefore preserves direct regression.
        if rail_bce_reduction == "node_mean":
            rail_target = high[rail].to(prediction.value_norm.dtype)
            rail_bce = F.binary_cross_entropy_with_logits(
                prediction.value_logit[rail].float(), rail_target.float()
            )
        else:
            rail_class_losses = []
            if low.any():
                rail_class_losses.append(
                    F.binary_cross_entropy_with_logits(
                        prediction.value_logit[low].float(),
                        torch.zeros_like(prediction.value_logit[low]).float(),
                    )
                )
            if high.any():
                rail_class_losses.append(
                    F.binary_cross_entropy_with_logits(
                        prediction.value_logit[high].float(),
                        torch.ones_like(prediction.value_logit[high]).float(),
                    )
                )
            rail_bce = torch.stack(rail_class_losses).mean()

    weights = {
        "voltage": float(config.get("voltage_weight", 1.0)),
        "state": float(config.get("state_weight", 0.25)),
        "tail": float(config.get("tail_weight", 0.5)),
        "boundary": float(config.get("boundary_weight", 0.1)),
        "rail_bce": rail_bce_weight,
    }
    if min(weights.values()) < 0.0:
        raise ValueError("loss weights must be nonnegative")
    total = (
        weights["voltage"] * voltage
        + weights["state"] * state_ce
        + weights["tail"] * tail
        + weights["boundary"] * boundary
        + weights["rail_bce"] * rail_bce
    )
    components = {
        "voltage": voltage.detach(),
        "state": state_ce.detach(),
        "tail": tail.detach(),
        "boundary": boundary.detach(),
    }
    if weights["rail_bce"] > 0.0:
        components["rail_bce"] = rail_bce.detach()
    return ProtocolLoss(total=total, components=components)

"""Direct continuous-voltage decoding with an auxiliary state head."""

from __future__ import annotations

import torch
from torch import nn

from common.graph import StatePrediction


def voltage_to_state(
    value_norm: torch.Tensor,
    *,
    low_threshold: float = 0.12,
    high_threshold: float = 0.88,
) -> torch.Tensor:
    """Derive diagnostic low/interior/high states from continuous voltage."""
    if not 0.0 <= low_threshold < high_threshold <= 1.0:
        raise ValueError("voltage-state thresholds must be ordered within [0, 1]")
    state = torch.ones_like(value_norm, dtype=torch.long)
    state = torch.where(value_norm <= low_threshold, torch.zeros_like(state), state)
    state = torch.where(value_norm >= high_threshold, torch.full_like(state, 2), state)
    return state


def replace_continuous_voltage(
    prediction: StatePrediction,
    value_norm: torch.Tensor,
) -> StatePrediction:
    """Replace only the direct voltage path; auxiliary state logits stay diagnostic."""
    if value_norm.shape != prediction.value_norm.shape:
        raise ValueError("replacement voltage shape differs from target prediction")
    if not torch.isfinite(value_norm).all():
        raise FloatingPointError("non-finite direct continuous-voltage prediction")
    value_norm = value_norm.clamp(0.0, 1.0)
    # Protocol experts operate in voltage space around a legal anchor.  Recover
    # the equivalent scalar logit so rail-aware loss remains available without
    # introducing a second decoding path.
    # In fp16, ``1.0 - 1e-6`` rounds back to exactly 1.0.  Reconstruct the
    # equivalent loss-space logit in fp32 so saturated but valid rail values
    # cannot turn BCEWithLogits into NaN.
    value_logit = torch.logit(
        value_norm.float().clamp(1.0e-6, 1.0 - 1.0e-6)
    )
    return StatePrediction(
        state_logits=prediction.state_logits,
        state_probabilities=prediction.state_probabilities,
        state_values=value_norm.unsqueeze(-1).expand(-1, 3),
        state=voltage_to_state(value_norm),
        value_norm=value_norm,
        value_logit=value_logit,
    )


class DirectContinuousDecoder(nn.Module):
    """Predict one voltage per node without state-conditioned routing."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("decoder hidden dimension must be positive")
        self.state_head = nn.Linear(hidden_dim, 3)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> StatePrediction:
        if features.ndim != 2:
            raise ValueError("decoder features must have shape [nodes, hidden_dim]")
        state_logits = self.state_head(features)
        probabilities = torch.softmax(state_logits, dim=-1)
        value_logit = self.value_head(features).squeeze(-1)
        value_norm = torch.sigmoid(value_logit)
        tensors = (state_logits, probabilities, value_logit, value_norm)
        if any(not torch.isfinite(value).all() for value in tensors):
            raise FloatingPointError("non-finite direct continuous-voltage prediction")
        return StatePrediction(
            state_logits=state_logits,
            state_probabilities=probabilities,
            state_values=value_norm.unsqueeze(-1).expand(-1, 3),
            state=voltage_to_state(value_norm),
            value_norm=value_norm,
            value_logit=value_logit,
        )

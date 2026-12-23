"""Layout transfer (P2) and operating-condition transfer (P3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from common.graph import SparseCandidates
from common.candidates import CANDIDATE_RELATION_DIM, ReferenceAlignment
from common.sparse_attention import sparse_candidate_attention


class P2LayoutTransport(nn.Module):
    """Learn from mapping candidates, including their reference collision count."""

    def __init__(self, hidden_dim: int, relation_dim: int = CANDIDATE_RELATION_DIM) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.reference_observation = nn.Sequential(
            nn.Linear(4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.relation_score = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        self.null_key = nn.Parameter(torch.zeros(1, hidden_dim))
        self.null_value = nn.Parameter(torch.zeros(1, hidden_dim))
        self.null_bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        target: torch.Tensor,
        reference: torch.Tensor,
        mapping: SparseCandidates,
        reference_state: torch.Tensor,
        reference_value: torch.Tensor,
    ) -> torch.Tensor:
        observation = torch.cat(
            (F.one_hot(reference_state, num_classes=3).to(reference.dtype),
             reference_value.unsqueeze(-1)),
            dim=-1,
        )
        reference = reference + self.reference_observation(observation)
        return sparse_candidate_attention(
            target=target,
            reference=reference,
            candidates=mapping,
            query=self.query,
            key=self.key,
            value=self.value,
            relation_score=self.relation_score,
            null_key=self.null_key,
            null_value=self.null_value,
            null_bias=self.null_bias,
        )


class P3CornerTransport(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        target: torch.Tensor,
        reference: torch.Tensor,
        alignment: ReferenceAlignment,
        condition_delta: torch.Tensor,
        reference_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aligned_reference = reference[alignment.reference_index]
        matched = alignment.matched.unsqueeze(-1)
        expanded_delta = condition_delta.unsqueeze(0).expand(len(target), -1)
        matched_delta = torch.where(matched, expanded_delta, torch.zeros_like(expanded_delta))
        residual = self.delta(
            torch.cat(
                (target, aligned_reference, target - aligned_reference, matched_delta),
                dim=-1,
            )
        )
        transported = self.norm(aligned_reference + residual)
        context = torch.where(matched, transported, target)
        baseline = torch.where(
            alignment.matched,
            reference_values[alignment.reference_index],
            torch.zeros(len(target), dtype=reference_values.dtype, device=target.device),
        )
        return context, baseline

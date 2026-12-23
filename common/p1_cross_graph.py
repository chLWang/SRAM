"""Sparse learned cross-graph transport for protocol P1."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from common.graph import SparseCandidates
from common.candidates import CANDIDATE_RELATION_DIM
from common.sparse_attention import sparse_candidate_attention


class P1CrossGraphTransport(nn.Module):
    """Attend only over bounded hierarchical candidates and a null token."""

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
        candidates: SparseCandidates,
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
            candidates=candidates,
            query=self.query,
            key=self.key,
            value=self.value,
            relation_score=self.relation_score,
            null_key=self.null_key,
            null_value=self.null_value,
            null_bias=self.null_bias,
        )

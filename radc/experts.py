"""Small interface for independently parameterized protocol experts."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from common.candidates import ReferenceAlignment, candidate_target_mask
from common.decoder import DirectContinuousDecoder, replace_continuous_voltage
from common.graph import EncodedGraph, GraphTensor, SparseCandidates, StatePrediction
from common.p1_cross_graph import P1CrossGraphTransport
from .transport import P2LayoutTransport, P3CornerTransport


class ProtocolExpert(nn.Module, ABC):
    protocol: str

    @abstractmethod
    def forward(
        self,
        target_encoded: EncodedGraph,
        reference_encoded: EncodedGraph,
        target_graph: GraphTensor,
        reference_graph: GraphTensor,
    ) -> StatePrediction:
        raise NotImplementedError


def fusion_network(hidden_dim: int, dropout: float) -> nn.Sequential:
    """Create a fresh fusion network for one expert; callers never share it."""
    return nn.Sequential(
        nn.Linear(hidden_dim * 4, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
    )


def bounded_residual_head(hidden_dim: int) -> nn.Linear:
    """Start protocol correction at zero so its effect is explicit and bounded."""
    head = nn.Linear(hidden_dim, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


class P1Expert(ProtocolExpert):
    protocol = "P1"

    def __init__(
        self,
        hidden_dim: int,
        *,
        candidate_top_k: int = 8,
        candidate_pool: int = 64,
        correction_scale: float = 0.25,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.candidate_top_k = int(candidate_top_k)
        self.candidate_pool = int(candidate_pool)
        if correction_scale <= 0.0:
            raise ValueError("P1 correction scale must be positive")
        self.correction_scale = float(correction_scale)
        self.transport = P1CrossGraphTransport(hidden_dim)
        self.fusion = fusion_network(hidden_dim, dropout)
        self.target_decoder = DirectContinuousDecoder(hidden_dim)
        self.correction_head = bounded_residual_head(hidden_dim)

    def forward(
        self,
        target_encoded: EncodedGraph,
        reference_encoded: EncodedGraph | None,
        target_graph: GraphTensor,
        reference_graph: GraphTensor | None,
        candidates: SparseCandidates | None = None,
    ) -> StatePrediction:
        target_prediction = self.target_decoder(target_encoded.node)
        if reference_encoded is None or reference_graph is None:
            if reference_encoded is not None or reference_graph is not None:
                raise ValueError("P1 null-reference inputs must both be absent")
            if candidates is not None:
                raise ValueError("P1 null-reference path cannot receive candidates")
            return target_prediction
        if reference_graph.state is None or reference_graph.value_norm is None:
            raise ValueError("P1 transport requires legal reference observations")
        if candidates is None:
            raise ValueError("P1 requires cross-size candidates for a supplied reference")
        transported = self.transport(
            target_encoded.node,
            reference_encoded.node,
            candidates,
            reference_graph.state,
            reference_graph.value_norm,
        )
        condition_delta = (
            target_encoded.condition - reference_encoded.condition
        ).unsqueeze(0).expand(target_graph.node_count, -1)
        fused = self.fusion(
            torch.cat(
                (
                    target_encoded.node,
                    transported,
                    target_encoded.node - transported,
                    condition_delta,
                ),
                dim=-1,
            )
        )
        matched = candidate_target_mask(candidates)
        correction = self.correction_scale * torch.tanh(
            self.correction_head(fused).squeeze(-1)
        )
        correction = torch.where(matched, correction, torch.zeros_like(correction))
        return replace_continuous_voltage(
            target_prediction,
            target_prediction.value_norm + correction,
        )


class P2Expert(ProtocolExpert):
    protocol = "P2"

    def __init__(
        self,
        hidden_dim: int,
        *,
        candidate_top_k: int = 12,
        candidate_pool: int = 96,
        residual_scale: float = 0.20,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.candidate_top_k = int(candidate_top_k)
        self.candidate_pool = int(candidate_pool)
        if residual_scale <= 0.0:
            raise ValueError("P2 residual scale must be positive")
        self.residual_scale = float(residual_scale)
        self.transport = P2LayoutTransport(hidden_dim)
        self.fusion = fusion_network(hidden_dim, dropout)
        self.target_decoder = DirectContinuousDecoder(hidden_dim)
        self.residual_head = bounded_residual_head(hidden_dim)

    def forward(
        self,
        target_encoded: EncodedGraph,
        reference_encoded: EncodedGraph,
        target_graph: GraphTensor,
        reference_graph: GraphTensor,
        *,
        candidates: SparseCandidates,
        alignment: ReferenceAlignment,
    ) -> StatePrediction:
        if reference_graph.state is None or reference_graph.value_norm is None:
            raise ValueError("P2 transport requires legal reference observations")
        transported = self.transport(
            target_encoded.node,
            reference_encoded.node,
            candidates,
            reference_graph.state,
            reference_graph.value_norm,
        )
        condition_delta = (
            target_encoded.condition - reference_encoded.condition
        ).unsqueeze(0).expand(target_graph.node_count, -1)
        fused = self.fusion(
            torch.cat(
                (
                    target_encoded.node,
                    transported,
                    target_encoded.node - transported,
                    condition_delta,
                ),
                dim=-1,
            )
        )
        target_prediction = self.target_decoder(target_encoded.node)
        anchor = reference_graph.value_norm[alignment.reference_index]
        residual = self.residual_scale * torch.tanh(
            self.residual_head(fused).squeeze(-1)
        )
        anchored = anchor + residual
        value_norm = torch.where(
            alignment.matched,
            anchored,
            target_prediction.value_norm,
        )
        return replace_continuous_voltage(target_prediction, value_norm)


class P3Expert(ProtocolExpert):
    protocol = "P3"

    def __init__(
        self,
        hidden_dim: int,
        *,
        residual_scale: float = 0.12,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if residual_scale <= 0.0:
            raise ValueError("P3 residual scale must be positive")
        self.residual_scale = float(residual_scale)
        self.transport = P3CornerTransport(hidden_dim, dropout)
        self.fusion = fusion_network(hidden_dim, dropout)
        self.target_decoder = DirectContinuousDecoder(hidden_dim)
        self.residual_head = bounded_residual_head(hidden_dim)

    def forward(
        self,
        target_encoded: EncodedGraph,
        reference_encoded: EncodedGraph,
        target_graph: GraphTensor,
        reference_graph: GraphTensor,
        *,
        alignment: ReferenceAlignment,
    ) -> StatePrediction:
        if reference_graph.value_norm is None:
            raise ValueError("P3 identity transport requires legal reference labels")
        condition_delta = target_encoded.condition - reference_encoded.condition
        transported, baseline = self.transport(
            target_encoded.node,
            reference_encoded.node,
            alignment,
            condition_delta,
            reference_graph.value_norm,
        )
        expanded_delta = condition_delta.unsqueeze(0).expand(target_graph.node_count, -1)
        matched_delta = torch.where(
            alignment.matched.unsqueeze(-1),
            expanded_delta,
            torch.zeros_like(expanded_delta),
        )
        fused = self.fusion(
            torch.cat(
                (
                    target_encoded.node,
                    transported,
                    target_encoded.node - transported,
                    matched_delta,
                ),
                dim=-1,
            )
        )
        target_prediction = self.target_decoder(target_encoded.node)
        residual = self.residual_scale * torch.tanh(
            self.residual_head(fused).squeeze(-1)
        )
        anchored = baseline + residual
        value_norm = torch.where(
            alignment.matched,
            anchored,
            target_prediction.value_norm,
        )
        return replace_continuous_voltage(target_prediction, value_norm)

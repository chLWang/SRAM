"""Tensor contracts for a prepared circuit and its selected query nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch


RELATIONS = ("input", "output", "bidirectional", "unknown")


@dataclass(frozen=True)
class LocalHierarchyTensor:
    """Sparse local-factor hierarchy without edge-by-hidden persistent tensors."""

    template_count: int
    net_semantic_id: torch.Tensor
    net_descriptor_features: torch.Tensor
    net_template_index: torch.Tensor
    device_kind_id: torch.Tensor
    device_descriptor_features: torch.Tensor
    device_template_index: torch.Tensor
    net_from_device: torch.Tensor
    device_from_net: torch.Tensor
    net_role: torch.Tensor
    device_role: torch.Tensor
    block_template_index: torch.Tensor
    query_factor_net_index: torch.Tensor
    query_slot_hash_features: torch.Tensor
    interface_from_local: Mapping[str, torch.Tensor]
    interface_from_block: Mapping[str, torch.Tensor]
    block_from_interface: Mapping[str, torch.Tensor]
    local_from_interface: Mapping[str, torch.Tensor]

    @property
    def net_count(self) -> int:
        return int(self.net_semantic_id.numel())

    @property
    def device_count(self) -> int:
        return int(self.device_kind_id.numel())


@dataclass(frozen=True)
class GraphTensor:
    """One circuit represented without changing its query node order."""

    circuit: str
    canonical_name_stream_sha256: str
    node_count: int
    block_features: torch.Tensor
    net_features: torch.Tensor
    block_edge_features: torch.Tensor
    net_edge_features: torch.Tensor
    relation_block_to_net: Mapping[str, torch.Tensor]
    relation_net_to_block: Mapping[str, torch.Tensor]
    block_index: torch.Tensor
    motif_id: torch.Tensor
    slot_id: torch.Tensor
    query_indices: np.ndarray
    motif_matched: torch.Tensor
    coordinates: torch.Tensor
    name_hash: np.ndarray
    condition: torch.Tensor
    state: torch.Tensor | None
    value_norm: torch.Tensor | None
    local_hierarchy: LocalHierarchyTensor | None
    homogeneous: object | None
    p2_base_name_hash: np.ndarray | None


@dataclass(frozen=True)
class EncodedGraph:
    """Shared-encoder output consumed by exactly one protocol expert."""

    node: torch.Tensor
    block: torch.Tensor
    net: torch.Tensor
    condition: torch.Tensor
    local_net: torch.Tensor | None = None
    local_device: torch.Tensor | None = None
    template: torch.Tensor | None = None


@dataclass(frozen=True)
class SparseCandidates:
    """Bounded sparse target-to-reference candidate edges."""

    target_index: torch.Tensor
    reference_index: torch.Tensor
    relation_features: torch.Tensor
    target_count: int
    max_candidates_per_target: int
    source: str

    @property
    def edge_count(self) -> int:
        return int(self.target_index.numel())


@dataclass(frozen=True)
class StatePrediction:
    """Direct voltage plus auxiliary/diagnostic state outputs for every node."""

    state_logits: torch.Tensor
    state_probabilities: torch.Tensor
    state_values: torch.Tensor
    state: torch.Tensor
    value_norm: torch.Tensor
    value_logit: torch.Tensor | None = None

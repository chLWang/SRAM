"""Deterministic sparse candidates built only from observable cached features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from common.graph import SparseCandidates


CANDIDATE_RELATION_DIM = 10
P3_UNMATCHED = 0
P3_EXACT_NAME = 1
P3_SAME_SLOT = 2
P2_EXACT_NAME = 1
P2_COLLAPSED_BASE_NAME = 2
P2_UNIQUE_SEMANTIC_SLOT = 3


@dataclass(frozen=True)
class ReferenceAlignment:
    """Auditable node alignment with an explicit target-only fallback."""

    reference_index: torch.Tensor
    match_kind: torch.Tensor

    @property
    def matched(self) -> torch.Tensor:
        return self.match_kind != P3_UNMATCHED

    @property
    def exact(self) -> torch.Tensor:
        return self.match_kind == P3_EXACT_NAME

    @property
    def collapsed(self) -> torch.Tensor:
        return self.match_kind == P2_COLLAPSED_BASE_NAME


P3Alignment = ReferenceAlignment


@dataclass(frozen=True)
class P1ReferenceIndex:
    """CPU index for sparse P1 matching without full reference tensorization."""

    circuit: str
    pair_indices: Mapping[tuple[int, int], np.ndarray]
    coordinates: np.ndarray
    coordinate_minimum: np.ndarray
    coordinate_span: np.ndarray
    condition: np.ndarray


def candidate_target_mask(candidates: SparseCandidates) -> torch.Tensor:
    """Return targets having at least one legal structural candidate."""
    mask = torch.zeros(
        candidates.target_count,
        dtype=torch.bool,
        device=candidates.target_index.device,
    )
    if candidates.edge_count:
        mask[candidates.target_index] = True
    return mask

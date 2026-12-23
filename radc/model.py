"""RADC experts for preselected reference circuits and prepared graph tensors."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.candidates import ReferenceAlignment, candidate_target_mask
from common.decoder import DirectContinuousDecoder
from common.encoder import HEPEncoder
from common.graph import GraphTensor, StatePrediction
from .experts import P1Expert, P2Expert, P3Expert
from common.matching import aligned, cross_size_rows, role_pairs
from .matching import layout_rows


def default_config():
    return json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


def _queries(graph: GraphTensor, rows: np.ndarray, *, observed=False):
    """Keep the circuit context intact when selecting query nodes."""
    idx = torch.as_tensor(rows, dtype=torch.long, device=graph.coordinates.device)
    local = graph.local_hierarchy
    if local is not None:
        local = replace(local, query_factor_net_index=local.query_factor_net_index[idx],
                        query_slot_hash_features=local.query_slot_hash_features[idx])
    return replace(
        graph, node_count=len(rows), query_indices=graph.query_indices[rows],
        block_index=graph.block_index[idx], motif_id=graph.motif_id[idx],
        slot_id=graph.slot_id[idx], motif_matched=graph.motif_matched[idx],
        coordinates=graph.coordinates[idx], name_hash=graph.name_hash[rows],
        p2_base_name_hash=None, local_hierarchy=local,
        state=graph.state[idx] if observed and graph.state is not None else None,
        value_norm=graph.value_norm[idx] if observed and graph.value_norm is not None else None,
    )


class TargetProbes(nn.Module):
    """Pretrain the shared encoder with three equally weighted target-only probes."""

    def __init__(self, config=None):
        super().__init__()
        config = default_config() if config is None else config
        self.backbone = HEPEncoder(**config["encoder"])
        self.probes = nn.ModuleList(DirectContinuousDecoder(self.backbone.hidden_dim) for _ in range(3))

    def forward(self, target: GraphTensor):
        latent = self.backbone(target).node
        return tuple(probe(latent) for probe in self.probes)


class Transfer(nn.Module):
    """Use the frozen encoder and a separate voltage correction for each scenario."""

    def __init__(self, config=None):
        super().__init__()
        config = default_config() if config is None else config
        self.encoder = HEPEncoder(**config["encoder"])
        self.encoder.requires_grad_(False).eval()
        self.experts = nn.ModuleDict({
            key: cls(self.encoder.hidden_dim, **config["experts"][key])
            for key, cls in (("P1", P1Expert), ("P2", P2Expert), ("P3", P3Expert))
        })

    def initialize(self, probes: TargetProbes):
        self.encoder.load_state_dict(probes.backbone.state_dict())
        for expert, probe in zip(self.experts.values(), probes.probes):
            expert.target_decoder.load_state_dict(probe.state_dict())

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(
        self, protocol: str, target: GraphTensor, reference: GraphTensor | None = None, *,
        indices=None, target_pairs=None, reference_pairs=None,
        target_degree=None, reference_degree=None,
    ) -> tuple[StatePrediction, int]:
        """Predict an ordered target batch and count rows with a reference match.

        Pass complete graphs with normalized coordinates and observed reference
        voltages. The optional indices select target rows for one attention batch.
        P1 accepts per-node terminal degrees. P1 and P2 use stable (motif, slot)
        pairs, defaulting to the graph IDs when the vocabulary is shared.
        P2 needs base-name hashes. P3 accepts only unique exact name matches.
        """
        if protocol not in self.experts:
            raise ValueError(f"unknown RADC scenario {protocol}")
        expert = self.experts[protocol]
        if indices is None:
            indices = np.arange(target.node_count, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int64)
        if (indices.ndim != 1 or not len(indices) or indices.min() < 0
                or indices.max() >= target.node_count):
            raise ValueError("target indices must select at least one valid query row")
        queries = _queries(target, indices)
        with torch.no_grad():
            target_encoded = self.encoder(queries)
        if reference is None:
            if protocol != "P1":
                raise ValueError(f"{protocol} requires a paired reference")
            return expert(target_encoded, None, queries, None), 0
        if reference.node_count == 0 or reference.coordinates.device != target.coordinates.device:
            raise ValueError("expected a nonempty reference on the target device")

        if protocol in ("P1", "P2"):
            pairs = role_pairs(target, target_pairs)
            ref_pairs = role_pairs(reference, reference_pairs)
        if protocol == "P1":
            if (np.shape(target_degree) != (target.node_count,)
                    or np.shape(reference_degree) != (reference.node_count,)):
                raise ValueError("P1 requires per-node target_degree and reference_degree")
            candidates, rows = cross_size_rows(
                queries, reference, pairs[indices], ref_pairs,
                np.asarray(target_degree)[indices], np.asarray(reference_degree),
                top_k=expert.candidate_top_k, candidate_pool=expert.candidate_pool, legacy=True,
            )
            options = dict(candidates=candidates)
            matched = candidate_target_mask(candidates)
        elif protocol == "P2":
            rows, candidates, alignment = layout_rows(
                target, reference, indices, pairs, ref_pairs,
                expert.candidate_top_k, expert.candidate_pool,
            )
            options = dict(candidates=candidates, alignment=alignment)
            matched = alignment.matched
        else:
            identities, kinds = aligned(protocol, target, reference)
            rows, mapping = np.unique(identities[indices], return_inverse=True)
            device = target.coordinates.device
            alignment = ReferenceAlignment(
                torch.as_tensor(mapping, device=device, dtype=torch.long),
                torch.as_tensor(kinds[indices], device=device, dtype=torch.int8),
            )
            options = dict(alignment=alignment)
            matched = alignment.matched
        ref_queries = _queries(reference, rows, observed=True)
        with torch.no_grad():
            ref_encoded = self.encoder(ref_queries)
        return expert(target_encoded, ref_encoded, queries, ref_queries, **options), int(matched.sum())

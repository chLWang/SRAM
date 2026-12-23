"""Vectorized, query-batch-invariant cross-size candidate construction."""

from __future__ import annotations

import numpy as np
import torch

from common.graph import GraphTensor, SparseCandidates
from common.candidates import CANDIDATE_RELATION_DIM, P1ReferenceIndex


def cross_size_candidates(
    target: GraphTensor, reference: P1ReferenceIndex, target_degree: np.ndarray,
    reference_degree: np.ndarray, *, top_k: int = 8, candidate_pool: int = 64,
    full_classes=None, legacy=False,
) -> tuple[SparseCandidates, np.ndarray]:
    if top_k <= 0 or candidate_pool < top_k:
        raise ValueError("invalid cross-size candidate budget")
    motif = target.motif_id.detach().cpu().numpy()
    slot = target.slot_id.detach().cpu().numpy()
    coords = target.coordinates.detach().float().cpu().numpy()
    valid = np.flatnonzero(target.motif_matched.detach().cpu().numpy().reshape(-1) > 0.5)
    condition_distance = np.abs(target.condition.detach().float().cpu().numpy()
                                - reference.condition).mean()
    keyed = np.stack((motif[valid], slot[valid]), axis=-1)
    keys, inverse = np.unique(keyed, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(keys)))]
    edges_t, edges_r, evidence = [], [], []
    for pair, left, right in zip(keys, boundaries[:-1], boundaries[1:]):
        key = tuple(map(int, pair))
        pool = reference.pair_indices.get(key)
        if pool is None:
            continue
        search = None if full_classes is None else full_classes.get(key)
        candidates = pool if search is not None else pool[:candidate_pool]
        capacity = min(top_k, len(candidates))
        raw_coords = reference.coordinates[candidates]
        if legacy:
            raw_coords = raw_coords.astype(np.float32, copy=False)
        ref_coords = 2.0 * (raw_coords - reference.coordinate_minimum)
        ref_coords = ref_coords / np.maximum(reference.coordinate_span, 1.0) - 1.0
        ref_degree = np.log1p(reference_degree[candidates])
        for offset in range(left, right, 4096):
            targets = valid[order[offset:min(offset + 4096, right)]]
            degree = np.log1p(target_degree[targets])
            if search is None:
                delta = coords[targets, None, :] - ref_coords[None, :, :]
                degree_gap = np.abs(degree[:, None] - ref_degree[None, :])
                distance = np.square(delta).sum(axis=-1)
                if not legacy:
                    distance = distance + 0.25 * np.square(degree_gap)
                best = np.argsort(distance, axis=-1, kind="stable")[:, :capacity]
            else:
                queries = np.column_stack((coords[targets], 0.5 * degree))
                _, best = search.query(queries, k=capacity)
                best = best.reshape(len(targets), capacity)
            delta = coords[targets, None, :] - ref_coords[best]
            degree_gap = np.abs(degree[:, None] - ref_degree[best])
            length = len(targets) * capacity
            attributes = np.ones((length, CANDIDATE_RELATION_DIM), dtype=np.float32)
            attributes[:, 0] = 0.0 if legacy else degree_gap.ravel()
            attributes[:, 4:8] = delta.reshape(length, 4)
            attributes[:, 8] = condition_distance
            attributes[:, 9] = 0.0 if legacy else np.log1p(len(pool) - 1)
            edges_t.append(np.repeat(targets, capacity))
            edges_r.append(candidates[best.ravel()])
            evidence.append(attributes)

    if edges_t:
        target_rows = np.concatenate(edges_t)
        reference_rows, inverse = np.unique(np.concatenate(edges_r), return_inverse=True)
        attributes = np.concatenate(evidence)
        if legacy:
            # The RADC collision feature counts reuse within the current query batch.
            attributes[:, 9] = np.log(np.bincount(inverse)[inverse])
            by_target = np.argsort(target_rows, kind="stable")
            target_rows, inverse, attributes = target_rows[by_target], inverse[by_target], attributes[by_target]
    else:
        target_rows = inverse = np.empty(0, dtype=np.int64)
        reference_rows = np.zeros(1, dtype=np.int64)
        attributes = np.empty((0, CANDIDATE_RELATION_DIM), dtype=np.float32)
    device = target.coordinates.device
    return SparseCandidates(
        target_index=torch.as_tensor(target_rows, dtype=torch.long, device=device),
        reference_index=torch.as_tensor(inverse, dtype=torch.long, device=device),
        relation_features=torch.as_tensor(attributes, dtype=torch.float32, device=device),
        target_count=target.node_count, max_candidates_per_target=top_k,
        source="observable_hierarchy" if legacy else "observable_hierarchy_and_terminal_degree",
    ), reference_rows

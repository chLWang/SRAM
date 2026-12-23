"""Reference selection and node alignment on complete, prepared circuits."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch

from .candidates import P1ReferenceIndex
from .graph import GraphTensor
from .tcad_candidates import cross_size_candidates


def select_p1_reference_by_metadata(target: GraphTensor, references: tuple[GraphTensor, ...]):
    """Rank eligible references if no specific pairing has been supplied."""
    if not references:
        raise ValueError("expected at least one eligible reference")
    options = torch.stack([graph.condition for graph in references])
    scores = torch.reciprocal(1.0 + torch.mean(torch.abs(options - target.condition), dim=1))
    return int(torch.argmax(scores).item()), scores


HASH_DTYPE = np.dtype([("first", np.uint64), ("second", np.uint64)])


def _exact_unique(target: np.ndarray, reference: np.ndarray, *, multiple_target: bool):
    """Resolve candidate rows without allocating Python objects per node."""
    if target.ndim != 2 or reference.ndim != 2 or target.shape[1] != 2 or reference.shape[1] != 2:
        raise ValueError("alignment keys must have shape (nodes, 2)")
    keys = np.ascontiguousarray(reference, dtype=np.uint64).view(HASH_DTYPE).reshape(-1)
    queries = np.ascontiguousarray(target, dtype=np.uint64).view(HASH_DTYPE).reshape(-1)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    lo = np.searchsorted(sorted_keys, queries, side="left")
    hi = np.searchsorted(sorted_keys, queries, side="right")
    matched = hi - lo == 1
    if not multiple_target:
        _, inverse, counts = np.unique(queries, return_inverse=True, return_counts=True)
        matched &= counts[inverse] == 1
    indices = np.zeros(len(queries), dtype=np.int32)
    indices[matched] = order[lo[matched]]
    return indices, matched


def aligned(protocol: str, target: GraphTensor, reference: GraphTensor):
    """Match unique names over both full circuits before selecting query rows."""
    indices, exact = _exact_unique(target.name_hash, reference.name_hash, multiple_target=False)
    kind = exact.astype(np.uint8)
    if protocol == "P2":
        if target.p2_base_name_hash is None or reference.p2_base_name_hash is None:
            raise ValueError("P2 requires base-name hashes on both graphs")
        collapsed_indices, collapsed = _exact_unique(
            target.p2_base_name_hash, reference.p2_base_name_hash, multiple_target=True,
        )
        collapsed &= ~exact
        indices[collapsed] = collapsed_indices[collapsed]
        kind[collapsed] = 2
    return indices, kind


def role_pairs(graph, pairs):
    """Use shared semantic IDs for matching independently of the encoder vocabulary."""
    if pairs is None:
        pairs = torch.stack((graph.motif_id, graph.slot_id), dim=1).detach().cpu().numpy()
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.shape != (graph.node_count, 2):
        raise ValueError("expected one motif/slot pair per node")
    return pairs


def _groups(keys, keep):
    result = defaultdict(list)
    for index in keep:
        result[tuple(keys[index])].append(int(index))
    return result


def cross_size_rows(queries, reference, pairs, ref_pairs, target_degree, reference_degree, *,
                    top_k=8, candidate_pool=64, legacy=False):
    """Restrict P1 candidates to the same observable motif/slot class."""
    observed = np.flatnonzero(reference.motif_matched.detach().cpu().numpy().reshape(-1) > 0)
    grouped = _groups(ref_pairs, observed)
    # GraphTensor coordinates are already normalized. Map back to the unit
    # interval for the shared index, which applies its own normalization.
    coords = (reference.coordinates.detach().float().cpu().numpy() + 1.0) * 0.5
    index = P1ReferenceIndex(
        circuit=reference.circuit,
        pair_indices={k: np.asarray(v, dtype=np.int64) for k, v in grouped.items()},
        coordinates=coords,
        coordinate_minimum=np.zeros((1, 4), dtype=np.float32),
        coordinate_span=np.ones((1, 4), dtype=np.float32),
        condition=reference.condition.detach().float().cpu().numpy(),
    )
    match_queries = replace(queries, motif_id=torch.from_numpy(pairs[:, 0]),
                            slot_id=torch.from_numpy(pairs[:, 1]))
    return cross_size_candidates(
        match_queries, index, target_degree, reference_degree,
        top_k=top_k, candidate_pool=candidate_pool, legacy=legacy,
    )

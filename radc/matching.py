"""RADC layout alignment and sparse P2 attention candidates."""

import numpy as np
import torch

from common.candidates import CANDIDATE_RELATION_DIM, P2_UNIQUE_SEMANTIC_SLOT, ReferenceAlignment
from common.graph import SparseCandidates
from common.matching import _exact_unique, _groups, aligned


def layout_rows(target, donor, indices, role_pairs, ref_pairs, top_k, budget):
    """Resolve P2 anchors and index the donor rows needed for this query batch."""
    device = target.coordinates.device
    target_matched = target.motif_matched.detach().cpu().numpy().reshape(-1) > 0.5
    donor_matched = donor.motif_matched.detach().cpu().numpy().reshape(-1) > 0.5
    rows = np.arange(donor.node_count)
    available = rows[donor_matched]
    anchors, anchor_kinds = aligned("P2", target, donor)
    mapped, valid = _exact_unique(role_pairs, ref_pairs[available], multiple_target=True)
    valid &= (anchor_kinds == 0) & target_matched
    anchors[valid] = available[mapped[valid]]
    anchor_kinds[valid] = P2_UNIQUE_SEMANTIC_SLOT
    anchors, anchor_kinds = anchors[indices], anchor_kinds[indices]
    by_name = _groups(donor.name_hash, rows)
    by_base = _groups(donor.p2_base_name_hash, rows)
    by_pair = _groups(ref_pairs, available)
    target_coords = target.coordinates.detach().float().cpu().numpy()
    donor_coords = donor.coordinates.detach().float().cpu().numpy()
    names = target.name_hash[indices]
    bases = target.p2_base_name_hash[indices]
    pair_ids = role_pairs[indices]
    target_matched = target_matched[indices]
    condition_gap = float(np.abs(target.condition.detach().cpu().numpy()
                                 - donor.condition.detach().cpu().numpy()).mean())

    def tensor(values, dtype):
        return torch.as_tensor(values, dtype=dtype, device=device)

    trows, rrows, features = [], [], []
    for local, (name, base, pair, observed) in enumerate(zip(names, bases, pair_ids, target_matched)):
        levels = (by_name.get(tuple(name), ()), by_base.get(tuple(base), ()),
                  by_pair.get(tuple(pair), ()) if observed else ())
        pool = list(dict.fromkeys(row for level in levels for row in level[:budget]))[:budget]
        if not pool:
            continue
        pool = np.asarray(pool, dtype=np.int64)
        delta = target_coords[indices[local]] - donor_coords[pool]
        closest = np.argsort(np.square(delta).sum(axis=1), kind="stable")[:top_k]
        selected = pool[closest]
        n = len(selected)
        terms = np.zeros((n, CANDIDATE_RELATION_DIM), dtype=np.float32)
        terms[:, 0] = (
            (donor.name_hash[selected] == name).all(axis=1)
            | (donor.p2_base_name_hash[selected] == base).all(axis=1)
        )
        terms[:, 1:3] = ref_pairs[selected] == pair
        terms[:, 3] = observed & donor_matched[selected]
        terms[:, 4:8] = delta[closest]
        terms[:, 8] = condition_gap
        trows.extend([local] * n)
        rrows.extend(selected.tolist())
        features.append(terms)
    edges = np.asarray(rrows, dtype=np.int64)
    references, inverse = np.unique(np.r_[edges, anchors], return_inverse=True)
    attributes = np.concatenate(features) if features else np.empty((0, CANDIDATE_RELATION_DIM), dtype=np.float32)
    if len(edges):
        attributes[:, 9] = np.log(np.bincount(inverse[:len(edges)], minlength=len(references))[inverse[:len(edges)]])
    candidates = SparseCandidates(
        target_index=tensor(trows, torch.long),
        reference_index=tensor(inverse[:len(edges)], torch.long),
        relation_features=tensor(attributes, torch.float32),
        target_count=len(indices), max_candidates_per_target=top_k, source="mapping_and_structure",
    )
    alignment = ReferenceAlignment(tensor(inverse[len(edges):], torch.long),
                                   tensor(anchor_kinds, torch.int8))
    return references, candidates, alignment

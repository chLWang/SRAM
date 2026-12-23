"""Sparse segment attention shared as stateless transport machinery."""

from __future__ import annotations

import math

import torch
from torch import nn

from common.graph import SparseCandidates


def sparse_candidate_attention(
    *,
    target: torch.Tensor,
    reference: torch.Tensor,
    candidates: SparseCandidates,
    query: nn.Module,
    key: nn.Module,
    value: nn.Module,
    relation_score: nn.Module,
    null_key: torch.Tensor,
    null_value: torch.Tensor,
    null_bias: torch.Tensor,
) -> torch.Tensor:
    """Attend over E candidate edges plus one null edge per target node."""
    target_count, hidden_dim = target.shape
    if candidates.target_count != target_count:
        raise ValueError("candidate target count mismatch")
    projected_query = query(target)
    if candidates.edge_count:
        edge_query = projected_query[candidates.target_index]
        edge_key = key(reference[candidates.reference_index])
        edge_score = (edge_query * edge_key).sum(dim=-1) / math.sqrt(hidden_dim)
        edge_score = edge_score + relation_score(candidates.relation_features).squeeze(-1)
        edge_value = value(reference[candidates.reference_index])
    else:
        edge_score = target.new_empty((0,))
        edge_value = target.new_empty((0, hidden_dim))
    null_score = (projected_query * null_key).sum(dim=-1) / math.sqrt(hidden_dim)
    null_score = null_score + null_bias
    all_index = torch.cat(
        (candidates.target_index, torch.arange(target_count, device=target.device))
    )
    all_score = torch.cat((edge_score, null_score))
    all_value = torch.cat((edge_value, null_value.expand(target_count, -1)), dim=0)
    maximum = target.new_full((target_count,), -torch.inf)
    maximum.scatter_reduce_(0, all_index, all_score, reduce="amax", include_self=True)
    exponential = torch.exp(all_score - maximum[all_index])
    denominator = target.new_zeros((target_count,))
    denominator.index_add_(0, all_index, exponential)
    weight = exponential / denominator[all_index].clamp_min(torch.finfo(target.dtype).tiny)
    context = target.new_zeros((target_count, hidden_dim))
    context.index_add_(0, all_index, all_value * weight.unsqueeze(-1))
    return context

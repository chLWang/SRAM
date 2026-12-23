"""Shared hierarchical electrical-structure encoder."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from common.graph import EncodedGraph, GraphTensor, RELATIONS


DEVICE_KIND_COUNT = 9
LOCAL_SEMANTIC_COUNT = 8
TERMINAL_ROLE_COUNT = 10


def _mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


def _sparse_mm(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Keep sparse aggregation numerically stable when AMP is introduced."""
    with torch.autocast(device_type=values.device.type, enabled=False):
        return torch.sparse.mm(matrix, values.float())


def _segment_mean(
    values: torch.Tensor, index: torch.Tensor, count: int
) -> torch.Tensor:
    result = values.new_zeros((count, values.shape[-1]))
    if values.numel():
        result.index_add_(0, index, values)
        denominator = torch.bincount(index, minlength=count).to(values.dtype)
        result = result / denominator.clamp_min(1.0).unsqueeze(-1)
    return result


class RelationMessageLayer(nn.Module):
    """Alternating block/net messages over four frozen relation channels."""

    def __init__(self, hidden_dim: int, edge_feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.block_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.net_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.block_relation_scale = nn.Parameter(torch.ones(len(RELATIONS), hidden_dim))
        self.net_relation_scale = nn.Parameter(torch.ones(len(RELATIONS), hidden_dim))
        self.net_edge = nn.Linear(edge_feature_dim, hidden_dim, bias=False)
        self.block_edge = nn.Linear(edge_feature_dim, hidden_dim, bias=False)
        self.net_norm = nn.LayerNorm(hidden_dim)
        self.block_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _aggregate(
        projected: torch.Tensor,
        scales: torch.Tensor,
        matrices: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        result = None
        for index, relation in enumerate(RELATIONS):
            message = _sparse_mm(matrices[relation], projected * scales[index])
            result = message if result is None else result + message
        if result is None:
            raise RuntimeError("relation aggregation has no channels")
        return result

    def forward(
        self,
        block: torch.Tensor,
        net: torch.Tensor,
        graph: GraphTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        net_update = self._aggregate(
            self.block_projection(block),
            self.block_relation_scale,
            graph.relation_block_to_net,
        ) + self.net_edge(graph.net_edge_features)
        net = self.net_norm(net + self.dropout(F.silu(net_update)))
        block_update = self._aggregate(
            self.net_projection(net),
            self.net_relation_scale,
            graph.relation_net_to_block,
        ) + self.block_edge(graph.block_edge_features)
        block = self.block_norm(block + self.dropout(F.silu(block_update)))
        return block, net


class LocalTerminalFactorLayer(nn.Module):
    """Device/net propagation with terminal roles aggregated as sparse scalars."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.role = nn.Embedding(TERMINAL_ROLE_COUNT, hidden_dim)
        self.device_to_net = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.net_to_device = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.net_norm = nn.LayerNorm(hidden_dim)
        self.device_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        device: torch.Tensor,
        net: torch.Tensor,
        graph: GraphTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hierarchy = graph.local_hierarchy
        if hierarchy is None:
            raise ValueError("local terminal layer requires a hierarchy tensor")
        role = self.role.weight
        net_update = _sparse_mm(
            hierarchy.net_from_device, self.device_to_net(device)
        ) + _sparse_mm(hierarchy.net_role, role)
        net = self.net_norm(net + self.dropout(F.silu(net_update)))
        device_update = _sparse_mm(
            hierarchy.device_from_net, self.net_to_device(net)
        ) + _sparse_mm(hierarchy.device_role, role)
        device = self.device_norm(device + self.dropout(F.silu(device_update)))
        return device, net


class LocalFactorEncoder(nn.Module):
    """Encode each unique local topology template once per circuit."""

    def __init__(self, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.device_kind = nn.Embedding(DEVICE_KIND_COUNT, hidden_dim)
        self.net_semantic = nn.Embedding(LOCAL_SEMANTIC_COUNT, hidden_dim)
        self.device_descriptor = nn.Linear(4, hidden_dim, bias=False)
        self.net_descriptor = nn.Linear(4, hidden_dim, bias=False)
        self.layers = nn.ModuleList(
            LocalTerminalFactorLayer(hidden_dim, dropout) for _ in range(layers)
        )
        self.template_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, graph: GraphTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hierarchy = graph.local_hierarchy
        if hierarchy is None:
            raise ValueError("hierarchical encoder requires local-factor inputs")
        device = self.device_kind(hierarchy.device_kind_id) + self.device_descriptor(
            hierarchy.device_descriptor_features
        )
        net = self.net_semantic(hierarchy.net_semantic_id) + self.net_descriptor(
            hierarchy.net_descriptor_features
        )
        for layer in self.layers:
            device, net = layer(device, net, graph)
        template = self.template_norm(
            _segment_mean(net, hierarchy.net_template_index, hierarchy.template_count)
            + _segment_mean(
                device, hierarchy.device_template_index, hierarchy.template_count
            )
        )
        return device, net, template


class LocalGlobalBridgeLayer(nn.Module):
    """Direction-aware local -> interface/block -> local sparse propagation."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.local_to_interface = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.block_to_interface = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.interface_to_block = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.interface_to_local = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.forward_scale = nn.Parameter(torch.ones(len(RELATIONS), hidden_dim))
        self.block_scale = nn.Parameter(torch.ones(len(RELATIONS), hidden_dim))
        self.local_scale = nn.Parameter(torch.ones(len(RELATIONS), hidden_dim))
        self.interface_norm = nn.LayerNorm(hidden_dim)
        self.block_norm = nn.LayerNorm(hidden_dim)
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _sum_relations(
        matrices: Mapping[str, torch.Tensor],
        projected: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        result = None
        for relation_index, relation in enumerate(RELATIONS):
            message = _sparse_mm(
                matrices[relation], projected * torch.tanh(scale[relation_index])
            )
            result = message if result is None else result + message
        if result is None:
            raise RuntimeError("local/global bridge has no relation channels")
        return result

    def forward(
        self,
        block: torch.Tensor,
        interface: torch.Tensor,
        local_net: torch.Tensor,
        graph: GraphTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hierarchy = graph.local_hierarchy
        if hierarchy is None:
            raise ValueError("local/global bridge requires hierarchy inputs")
        interface_update = self._sum_relations(
            hierarchy.interface_from_local,
            self.local_to_interface(local_net),
            self.forward_scale,
        ) + self._sum_relations(
            hierarchy.interface_from_block,
            self.block_to_interface(block),
            self.forward_scale,
        )
        interface = self.interface_norm(
            interface + self.dropout(F.silu(interface_update))
        )
        block_update = self._sum_relations(
            hierarchy.block_from_interface,
            self.interface_to_block(interface),
            self.block_scale,
        )
        block = self.block_norm(block + self.dropout(F.silu(block_update)))
        local_update = self._sum_relations(
            hierarchy.local_from_interface,
            self.interface_to_local(interface),
            self.local_scale,
        )
        local_net = self.local_norm(
            local_net + self.dropout(F.silu(local_update))
        )
        return block, interface, local_net


class HEPEncoder(nn.Module):
    """Encode structure and working conditions without any expert prediction head."""

    def __init__(
        self,
        *,
        block_feature_dim: int = 73,
        net_feature_dim: int = 15,
        edge_feature_dim: int = 6,
        condition_dim: int = 13,
        hidden_dim: int = 64,
        id_vocab_size: int = 32768,
        id_embedding_dim: int = 16,
        message_layers: int = 2,
        local_layers: int | None = None,
        message_mode: str = "coarse",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(hidden_dim, id_vocab_size, id_embedding_dim, message_layers) <= 0:
            raise ValueError("encoder dimensions and layer count must be positive")
        if message_mode not in {"coarse", "hierarchical_flat", "hierarchical_direct"}:
            raise ValueError(f"unsupported encoder message mode: {message_mode}")
        if local_layers is None:
            local_layers = message_layers
        if local_layers <= 0:
            raise ValueError("local layer count must be positive")
        self.hidden_dim = int(hidden_dim)
        self.id_vocab_size = int(id_vocab_size)
        self.message_mode = message_mode
        self.config = {
            "block_feature_dim": int(block_feature_dim),
            "net_feature_dim": int(net_feature_dim),
            "edge_feature_dim": int(edge_feature_dim),
            "condition_dim": int(condition_dim),
            "hidden_dim": self.hidden_dim,
            "id_vocab_size": self.id_vocab_size,
            "id_embedding_dim": int(id_embedding_dim),
            "message_layers": int(message_layers),
            "local_layers": int(local_layers),
            "message_mode": message_mode,
            "dropout": float(dropout),
        }
        self.block_input = _mlp(block_feature_dim, hidden_dim, hidden_dim, dropout)
        self.net_input = _mlp(net_feature_dim, hidden_dim, hidden_dim, dropout)
        self.layers = nn.ModuleList(
            RelationMessageLayer(hidden_dim, edge_feature_dim, dropout)
            for _ in range(message_layers)
        )
        self.motif = nn.Embedding(id_vocab_size, id_embedding_dim)
        self.slot = nn.Embedding(id_vocab_size, id_embedding_dim)
        self.condition_encoder = _mlp(condition_dim, hidden_dim, hidden_dim, dropout)
        if self.message_mode != "coarse":
            self.local_factor = LocalFactorEncoder(hidden_dim, local_layers, dropout)
            self.factor_to_block = nn.Linear(hidden_dim, hidden_dim, bias=False)
            if self.message_mode == "hierarchical_direct":
                self.bridge_layers = nn.ModuleList(
                    LocalGlobalBridgeLayer(hidden_dim, dropout)
                    for _ in range(message_layers)
                )
        query_dim = hidden_dim * 2 + id_embedding_dim * 2 + 5
        if self.message_mode != "coarse":
            query_dim += hidden_dim + 4
        self.query = _mlp(query_dim, hidden_dim, hidden_dim, dropout)
        self.query_norm = nn.LayerNorm(hidden_dim)

    def encode_context(self, graph: GraphTensor) -> EncodedGraph:
        """Compute context once, independently of the requested node query rows."""
        block = self.block_input(graph.block_features)
        net = self.net_input(graph.net_features)
        local_device = None
        local_net = None
        template = None
        if self.message_mode != "coarse":
            hierarchy = graph.local_hierarchy
            if hierarchy is None:
                raise ValueError(
                    f"{self.message_mode} requires local hierarchy: {graph.circuit}"
                )
            local_device, local_net, template = self.local_factor(graph)
            retained = hierarchy.block_template_index >= 0
            if retained.any():
                block = block.clone()
                block[retained] = block[retained] + self.factor_to_block(
                    template[hierarchy.block_template_index[retained]]
                )
        for layer_index, layer in enumerate(self.layers):
            block, net = layer(block, net, graph)
            if self.message_mode == "hierarchical_direct":
                if local_net is None:
                    raise RuntimeError("hierarchical local-net state was not initialized")
                block, net, local_net = self.bridge_layers[layer_index](
                    block, net, local_net, graph
                )
        condition = self.condition_encoder(graph.condition)
        return EncodedGraph(
            node=block.new_empty((0, self.hidden_dim)), block=block, net=net,
            condition=condition, local_net=local_net, local_device=local_device,
            template=template,
        )

    def readout(self, graph: GraphTensor, context: EncodedGraph) -> torch.Tensor:
        """Read any node query batch from an already computed circuit context."""
        block = context.block
        condition = context.condition
        local_net = context.local_net
        motif_id = torch.remainder(graph.motif_id, self.id_vocab_size)
        slot_id = torch.remainder(graph.slot_id, self.id_vocab_size)
        query_parts = [
                block[graph.block_index],
                self.motif(motif_id),
                self.slot(slot_id),
                graph.motif_matched,
                graph.coordinates,
                condition.unsqueeze(0).expand(graph.node_count, -1),
        ]
        if self.message_mode != "coarse":
            hierarchy = graph.local_hierarchy
            if hierarchy is None or local_net is None:
                raise RuntimeError("hierarchical query state was not initialized")
            query_parts.extend(
                (
                    local_net[hierarchy.query_factor_net_index],
                    hierarchy.query_slot_hash_features,
                )
            )
        query = torch.cat(query_parts, dim=-1)
        node = self.query_norm(self.query(query) + block[graph.block_index])
        if node.shape != (graph.node_count, self.hidden_dim):
            raise RuntimeError("shared encoder changed the query node domain")
        if not torch.isfinite(node).all():
            raise FloatingPointError(f"non-finite shared encoding: {graph.circuit}")
        return node

    def forward(self, graph: GraphTensor) -> EncodedGraph:
        context = self.encode_context(graph)
        return EncodedGraph(
            node=self.readout(graph, context), block=context.block, net=context.net,
            condition=context.condition, local_net=context.local_net,
            local_device=context.local_device, template=context.template,
        )

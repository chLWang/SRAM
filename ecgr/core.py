"""Conditioned hierarchical voltage prediction and three independent corrections."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from common.decoder import DirectContinuousDecoder, replace_continuous_voltage
from common.encoder import HEPEncoder, _mlp, _segment_mean, _sparse_mm
from common.graph import EncodedGraph, GraphTensor, SparseCandidates, StatePrediction
from common.candidates import candidate_target_mask
from common.p1_cross_graph import P1CrossGraphTransport


INPUT_WIDTH = 2
PARAMETERS = ("mos:w", "mos:l", "mos:m", "mos:nf", "mos:nfin", "resistor:r")
ELECTRICAL_DIM = 4 * len(PARAMETERS)
GRAPH_ABLATIONS = ("no_graph_conditioning", "no_template_conditioning", "no_instance_conditioning")
CONDITIONED_EXPERTS = ("full", *GRAPH_ABLATIONS)


def interpolate_layout_anchor(prediction, reference_prior, anchor, matched):
    agreement = (1.0 - 4.0 * (reference_prior - anchor).abs()).clamp(0.0, 1.0)
    return torch.lerp(prediction, anchor.clamp(0.0, 1.0), 0.75 * agreement * matched)


@dataclass(frozen=True)
class CircuitContext:
    backbone: EncodedGraph
    local_conditioned: torch.Tensor
    instance: torch.Tensor
    resistor_context: torch.Tensor


@dataclass(frozen=True)
class TargetOutput:
    latent: torch.Tensor
    prediction: StatePrediction
    preclip_voltage: torch.Tensor | None = None


@dataclass(frozen=True)
class CrossSizeOutput:
    prediction: StatePrediction
    trial_voltage: torch.Tensor
    trust_logit: torch.Tensor
    matched: torch.Tensor


class TCADComplete(nn.Module):
    """Shared target predictor with bounded, optional P1/P2/P3 residuals."""

    def __init__(self, backbone: HEPEncoder, *, variant: str = "full",
                 excitation_inputs: bool = False, learned_p1_anchor: bool = False,
                 target_voltage_response: bool = False) -> None:
        super().__init__()
        if variant not in (*CONDITIONED_EXPERTS, "no_expert_conditioning"):
            raise ValueError(f"invalid TCAD variant: {variant}")
        self.backbone = backbone
        self.variant = variant
        self.excitation_inputs = excitation_inputs
        self.learned_p1_anchor = learned_p1_anchor
        self.target_voltage_response = target_voltage_response
        self.corner_residual_multiplier = 1.0
        self.corner_rail_taper = False
        self.layout_anchor_calibration = False
        width = backbone.hidden_dim
        condition_dim = backbone.config["condition_dim"]
        self.target_decoder = DirectContinuousDecoder(width)
        self.template_condition = _mlp(ELECTRICAL_DIM + condition_dim, width, width, 0.0)
        self.terminal_message = nn.Linear(width, width, bias=False)
        self.instance_condition = _mlp(ELECTRICAL_DIM + width * 2 + condition_dim, width, width, 0.0)
        if excitation_inputs:
            self.excitation_projection = nn.Linear(INPUT_WIDTH, width, bias=False)
            nn.init.zeros_(self.excitation_projection.weight)
        self.query_update = _mlp(2 * width, width, width, 0.0)
        nn.init.zeros_(self.query_update[-1].weight)
        nn.init.zeros_(self.query_update[-1].bias)
        if target_voltage_response:
            self.voltage_response = _mlp(3 * width, 2 * width, 1, 0.0)
            nn.init.zeros_(self.voltage_response[-1].weight)
            nn.init.zeros_(self.voltage_response[-1].bias)

        self.p1_transport = P1CrossGraphTransport(width)
        self.p1_response = _mlp(3 * width + 3, width, width, 0.0)
        self.p1_change = nn.Linear(width, 1)
        self.p1_trust = nn.Linear(width, 1)
        if learned_p1_anchor:
            self.p1_anchor_gate = _mlp(3 * width + 4, width, 1, 0.0)
            nn.init.zeros_(self.p1_anchor_gate[-1].weight)
            nn.init.zeros_(self.p1_anchor_gate[-1].bias)
        self.p2_response = _mlp(3 * width + 11, width, 2, 0.0)
        self.p3_sensitivity = _mlp(2 * width + 1, width, condition_dim, 0.0)
        for head in (self.p1_change, self.p2_response[-1], self.p3_sensitivity[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if variant == "no_expert_conditioning":
            self.p3_unconstrained = _mlp(3 * width + condition_dim + 1, width, 1, 0.0)
            nn.init.zeros_(self.p3_unconstrained[-1].weight)
            nn.init.zeros_(self.p3_unconstrained[-1].bias)

    def encode_context(
        self, graph: GraphTensor, electrical: torch.Tensor, backbone: EncodedGraph,
        excitation: torch.Tensor | None = None,
    ) -> CircuitContext:
        local = graph.local_hierarchy
        assert local is not None and backbone.local_device is not None
        retained = local.block_template_index >= 0
        template_params = _segment_mean(
            electrical[retained], local.block_template_index[retained], local.template_count,
        )
        condition = graph.condition
        template_drive = self.template_condition(torch.cat((
            template_params, condition.expand(local.template_count, -1),
        ), dim=-1))
        device_drive = template_drive[local.device_template_index]
        local_message = _sparse_mm(local.net_from_device, self.terminal_message(
            backbone.local_device * torch.sigmoid(device_drive) + device_drive,
        ))
        interface = backbone.net
        if self.excitation_inputs:
            if excitation is None or excitation.shape != (len(interface), INPUT_WIDTH):
                raise ValueError("expected aligned excitation for each interface net")
            interface = interface + self.excitation_projection(excitation) * (1.0 + torch.tanh(interface))
        incoming = sum(_sparse_mm(local.block_from_interface[role], interface)
                       for role in ("input", "bidirectional"))
        outgoing = _sparse_mm(local.block_from_interface["output"], backbone.net)
        instance = self.instance_condition(torch.cat((
            electrical, incoming, outgoing, condition.expand(len(electrical), -1),
        ), dim=-1))
        # R summaries use the sparse block/interface incidence as context.
        # Capacitor parameters do not enter the DC layout residual.
        resistance = electrical[:, -4:]
        attached = sum(_sparse_mm(local.interface_from_block[role], resistance)
                       for role in ("input", "output", "bidirectional"))
        neighborhood = sum(_sparse_mm(local.block_from_interface[role], attached)
                           for role in ("input", "output", "bidirectional"))
        return CircuitContext(backbone, local_message, instance,
                              torch.cat((resistance, neighborhood), dim=-1))

    def target(self, queries: GraphTensor, context: CircuitContext) -> TargetOutput:
        local = queries.local_hierarchy
        assert local is not None
        state = self.backbone.readout(queries, context.backbone)
        latent = state
        local_signal = context.local_conditioned[local.query_factor_net_index]
        instance_signal = context.instance[queries.block_index]
        if self.variant in {"no_graph_conditioning", "no_template_conditioning"}:
            local_signal = torch.zeros_like(local_signal)
        if self.variant in {"no_graph_conditioning", "no_instance_conditioning"}:
            instance_signal = torch.zeros_like(instance_signal)
        if self.variant != "no_graph_conditioning":
            latent = state + self.query_update(torch.cat((local_signal, instance_signal), dim=-1))
        prediction = self.target_decoder(latent)
        preclip = None
        if self.target_voltage_response:
            features = torch.cat((latent, local_signal, instance_signal), dim=-1)
            delta = 0.20 * torch.tanh(self.voltage_response(features).float().squeeze(-1))
            preclip = prediction.value_norm + delta
            prediction = replace_continuous_voltage(prediction, preclip)
        return TargetOutput(latent, prediction, preclip)

    def cross_size(
        self, target: TargetOutput, reference: TargetOutput, reference_queries: GraphTensor,
        candidates: SparseCandidates,
    ) -> CrossSizeOutput:
        assert reference_queries.state is not None and reference_queries.value_norm is not None
        matched = candidate_target_mask(candidates)
        transported = self.p1_transport(target.latent, reference.latent, candidates,
                                        reference_queries.state, reference_queries.value_norm)
        incoming = candidates.target_index
        counts = torch.bincount(incoming, minlength=len(matched)).float()
        distance = torch.linalg.vector_norm(candidates.relation_features[:, 4:8], dim=-1)
        agreement = target.latent.new_zeros(len(matched), dtype=torch.float32)
        disagreement = torch.zeros_like(agreement)
        agreement.index_add_(0, incoming, distance.float())
        disagreement.index_add_(0, incoming, (reference_queries.value_norm[candidates.reference_index]
                                             - target.prediction.value_norm[incoming]).abs().float())
        evidence = torch.stack((counts.log1p(), agreement / counts.clamp_min(1),
                                disagreement / counts.clamp_min(1)), dim=-1)
        fused = self.p1_response(torch.cat((target.latent, transported,
                                            target.latent - transported, evidence), dim=-1))
        delta = 0.35 * torch.tanh(self.p1_change(fused).squeeze(-1).float())
        trust = self.p1_trust(fused).squeeze(-1).float()
        baseline = target.prediction.value_norm.float()
        actual_delta = delta if self.variant == "no_expert_conditioning" else torch.sigmoid(trust) * delta
        values = torch.where(matched, baseline + actual_delta, baseline)
        return CrossSizeOutput(replace_continuous_voltage(target.prediction, values),
                               (baseline + delta).clamp(0, 1), trust, matched)

    def anchor_confidence(self, target: TargetOutput, reference: TargetOutput,
                          target_rows: torch.Tensor, reference_rows: torch.Tensor,
                          anchor: torch.Tensor, learned: torch.Tensor) -> torch.Tensor:
        target_latent = target.latent[target_rows]
        donor_latent = reference.latent[reference_rows]
        voltages = torch.stack((target.prediction.value_norm[target_rows],
                                reference.prediction.value_norm[reference_rows],
                                anchor, learned), dim=-1)
        features = torch.cat((target_latent, donor_latent, (target_latent - donor_latent).abs(), voltages), dim=-1)
        return torch.sigmoid(self.p1_anchor_gate(features).float().squeeze(-1))

    def layout(
        self, target: TargetOutput, reference: TargetOutput, target_graph: GraphTensor,
        reference_graph: GraphTensor, target_context: CircuitContext,
        reference_context: CircuitContext, mapping: torch.Tensor, kind: torch.Tensor,
    ) -> StatePrediction:
        assert reference_graph.value_norm is not None
        aligned = reference.latent[mapping]
        anchor = reference_graph.value_norm[mapping]
        electrical_delta = target_context.resistor_context[target_graph.block_index] - (
            reference_context.resistor_context[reference_graph.block_index[mapping]]
        )
        if self.variant == "no_expert_conditioning":
            electrical_delta = torch.zeros_like(electrical_delta)
        features = torch.cat((target.latent, aligned, target.latent - aligned, electrical_delta,
                              anchor.unsqueeze(-1), (kind == 1).float().unsqueeze(-1),
                              (kind == 2).float().unsqueeze(-1)), dim=-1)
        update, gate_logit = self.p2_response(features).float().unbind(-1)
        baseline = target.prediction.value_norm.float()
        # A collapsed extraction name supplies an anchor but weaker prior confidence.
        prior = torch.where(kind == 1, 3.0, torch.where(kind == 2, 1.0, -1.0))
        anchored = anchor + 0.35 * torch.tanh(update)
        values = anchored if self.variant == "no_expert_conditioning" else (
            baseline + torch.sigmoid(prior + gate_logit) * (anchored - baseline)
        )
        matched = kind > 0
        values = torch.where(matched, values, baseline)
        if self.layout_anchor_calibration:
            values = interpolate_layout_anchor(values.clamp(0.0, 1.0),
                                               reference.prediction.value_norm[mapping], anchor, matched)
        return replace_continuous_voltage(target.prediction, values)

    def corner(
        self, target: TargetOutput, reference: TargetOutput, target_graph: GraphTensor,
        reference_graph: GraphTensor, mapping: torch.Tensor, kind: torch.Tensor, *,
        physical_conditions_only: bool = False,
    ) -> StatePrediction:
        assert reference_graph.value_norm is not None
        donor = reference.latent[mapping]
        anchor = reference_graph.value_norm[mapping]
        symmetric = torch.cat(((target.latent + donor) * 0.5, (target.latent - donor).abs(),
                               anchor.unsqueeze(-1)), dim=-1)
        signed_delta = target_graph.condition - reference_graph.condition
        if self.variant == "no_expert_conditioning":
            features = torch.cat((target.latent, donor, target.latent - donor,
                signed_delta.expand(len(donor), -1), anchor.unsqueeze(-1)), dim=-1)
            delta = self.p3_unconstrained(features).squeeze(-1).float()
        else:
            sensitivity = self.p3_sensitivity(symmetric).float()
            if physical_conditions_only:
                # The frozen condition schema stores temperature, rails, and
                # process indicators at 2:9, apart from layout and hash keys.
                sensitivity, signed_delta = sensitivity[:, 2:9], signed_delta[2:9]
            delta = (sensitivity * signed_delta).sum(dim=-1)
        repaired = anchor + 0.18 * torch.tanh(delta)
        if self.corner_rail_taper or self.corner_residual_multiplier != 1.0:
            scale = self.corner_residual_multiplier
            if self.corner_rail_taper:
                bounded = anchor.clamp(0, 1)
                scale = scale * (4.0 * bounded * (1.0 - bounded))
            repaired = anchor + scale * (repaired.clamp(0, 1) - anchor)
        return replace_continuous_voltage(target.prediction, torch.where(
            kind > 0, repaired, target.prediction.value_norm.float(),
        ))

"""Independent and reference-assisted ECGR readouts and paired training loss."""

import torch
from torch import nn
from torch.nn import functional as F

from common.conductance import FEATURES


SLOT_VOCABULARY = 4096
PROTOCOLS = ("P1", "P2", "P3")


class ElectricalReadout(nn.Module):
    def __init__(self, structure_dim, observation_dim, latent_dim, identifier_drop):
        super().__init__()
        width = 128
        self.identifier_drop = identifier_drop
        self.identifier = nn.Embedding(SLOT_VOCABULARY, 12, padding_idx=0)
        self.structure = nn.Sequential(nn.Linear(structure_dim + 36, width), nn.LayerNorm(width), nn.SiLU(),
                                       nn.Linear(width, width), nn.SiLU())
        self.structural_output = nn.Linear(width, 1)
        self.joint = nn.Sequential(nn.Linear(width + observation_dim + latent_dim, width), nn.LayerNorm(width),
                                   nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, 2))

    def forward(self, structure, slots, observation, latent):
        if self.training and self.identifier_drop:
            masked = torch.rand((len(slots), 1), device=slots.device) < self.identifier_drop
            slots = slots.masked_fill(masked, 0)
        local = self.structure(torch.cat((structure, self.identifier(slots).flatten(1)), dim=1))
        standalone = self.structural_output(local).squeeze(-1)
        joint, correction = self.joint(torch.cat((local, observation, F.dropout(latent, 0.15, self.training)), dim=1)).unbind(-1)
        previous = torch.logit(observation[:, 1].clamp(0.005, 0.995))
        return torch.stack((standalone, joint, previous + correction), dim=1)


class ProtocolVoltageReadout(nn.Module):
    def __init__(self, structure_dim, observation_dim, latent_dim):
        super().__init__()
        self.independent = ElectricalReadout(structure_dim, observation_dim, latent_dim, identifier_drop=0.35)
        self.reference = nn.Sequential(
            nn.Linear(structure_dim + observation_dim + latent_dim + 10, 128),
            nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2),
        )
        nn.init.zeros_(self.reference[-1].weight)
        nn.init.zeros_(self.reference[-1].bias)
        self.register_buffer("protocol_code", torch.eye(len(PROTOCOLS)))
        self.register_buffer("residual_limit", torch.tensor([0.20, 0.18, 0.08]))
        self.register_buffer("trust_prior", torch.tensor([0.0, 0.5, 2.5]))
        self.register_buffer("target_weights", torch.tensor([0.20, 0.60, 0.20]))

    def target(self, structure, slots, observation, latent):
        views = self.independent(structure, slots, observation, latent)
        voltage = (views.sigmoid() * self.target_weights).sum(dim=-1)
        return voltage, views

    def correct(self, structure, observation, latent, target, evidence, protocol):
        """Apply a bounded residual to a legal anchor and learn when to use it."""
        proposal, anchor, donor, exact, confidence, matched = evidence.unbind(dim=-1)
        features = torch.cat((structure, observation, F.dropout(latent, 0.2, self.training),
                              target[:, None], evidence, self.protocol_code[protocol].expand(len(target), -1)), dim=-1)
        residual, trust = self.reference(features).unbind(dim=-1)
        limit = self.residual_limit[protocol]
        expected = (proposal - anchor).clamp(-limit, limit)
        # An observed rail in the same circuit has low corner sensitivity.
        if protocol == 2:
            corner_scale = 4 * anchor * (1 - anchor)
            expected = expected * (0.25 + 0.75 * corner_scale)
            limit = limit * (0.25 + 0.75 * corner_scale)
        anchored = (anchor + (expected + limit * torch.tanh(residual)).clamp(-limit, limit)).clamp(0, 1)
        gate = (self.trust_prior[protocol] + exact + 0.5 * (confidence - 0.5) + trust).sigmoid()
        return torch.where(matched.bool(), torch.lerp(target, anchored, gate), target)


class ConfidenceVoltageReadout(ProtocolVoltageReadout):
    def __init__(self, structure_dim, observation_dim, latent_dim):
        super().__init__(structure_dim, observation_dim, latent_dim)
        self.graph_confidence = nn.Sequential(
            nn.Linear(structure_dim + observation_dim + 3, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 1),
        )
        nn.init.zeros_(self.graph_confidence[-1].weight)
        nn.init.constant_(self.graph_confidence[-1].bias, 0.5)

    def target(self, structure, slots, observation, latent):
        views = self.independent(structure, slots, observation, latent)
        values = views.sigmoid()
        structural, joint, residual = values.unbind(dim=-1)
        graph = 0.75 * joint + 0.25 * residual
        disagreement = (structural - graph).abs()
        confidence = self.graph_confidence(torch.cat((structure, observation, values), dim=-1)).squeeze(-1).sigmoid()
        weight = 0.15 + 0.75 * confidence * (1 - 0.5 * disagreement)
        return torch.lerp(structural, graph, weight), views


class ConductanceReadout(ConfidenceVoltageReadout):
    def __init__(self, structure_dim, observation_dim, latent_dim):
        super().__init__(structure_dim, observation_dim, latent_dim)
        self.conductance = nn.Sequential(nn.Linear(len(FEATURES) + 5, 48), nn.LayerNorm(48), nn.SiLU(),
                                         nn.Linear(48, 2))
        nn.init.zeros_(self.conductance[-1].weight)
        with torch.no_grad():
            self.conductance[-1].bias.copy_(torch.tensor([0.0, -2.4]))

    def target(self, structure, slots, observation, latent):
        neural, views = super().target(structure, slots, observation, latent)
        physical = structure[:, -len(FEATURES):]
        reference = physical[:, 3].clamp(0.004, 0.996)
        values = views.sigmoid()
        inputs = torch.cat((physical, values, neural[:, None], (neural - reference)[:, None]), dim=-1)
        adjustment, trust = self.conductance(inputs).unbind(dim=-1)
        proposed = torch.sigmoid(reference.logit() + 2.6 * adjustment.tanh())
        certainty = (1.0 - 0.7 * physical[:, 6]).clamp(0.0, 1.0)
        voltage = torch.lerp(neural, proposed, trust.sigmoid() * certainty)
        return voltage, views

    def initialize_from(self, prior, old_width):
        expanded = {"independent.structure.0.weight", "reference.0.weight", "graph_confidence.0.weight"}
        updated = self.state_dict()
        unknown = set(updated) - set(prior)
        if unknown != {f"conductance.{key}" for key in self.conductance.state_dict()}:
            raise ValueError("incompatible shared readout architecture")
        for key, old in prior.items():
            if key in expanded:
                weight = updated[key]
                if weight.shape[1] != old.shape[1] + len(FEATURES):
                    raise ValueError(f"incompatible feature layout for {key}")
                weight[:, :old_width] = old[:, :old_width]
                weight[:, old_width:old_width + len(FEATURES)] = 0.0
                weight[:, old_width + len(FEATURES):] = old[:, old_width:]
            else:
                updated[key] = old
        self.load_state_dict(updated, strict=True)
        return self


def grouped_tail(error, fraction=0.04):
    count = max(1, round(error.shape[1] * fraction))
    return error.topk(count, dim=1).values.mean()


def readout_loss(target, views, repaired, evidence, truth):
    """Supervise both modes, limiting harmful corrections and large circuit tails."""
    error = (target - truth).abs()
    view_error = (views.sigmoid() - truth[..., None]).abs()
    loss = error.mean() + 0.25 * error.square().mean() + 0.12 * grouped_tail(error)
    loss = loss + 0.25 * view_error.mean() + 0.025 * F.binary_cross_entropy_with_logits(
        views, truth[..., None].expand_as(views))
    mask = evidence[..., -1]
    anchor = evidence[..., 1]
    paired_error = (repaired - truth[..., None]).abs()
    anchor_error = (anchor - truth[..., None]).abs()
    available = mask.sum().clamp_min(1)
    harm = (paired_error - error.detach()[..., None]).clamp_min(0) * mask
    anchor_harm = (paired_error - anchor_error).clamp_min(0) * (-anchor_error / 0.045).exp() * mask
    pair_loss = ((paired_error + 0.25 * paired_error.square()) * mask).sum() / available
    pair_loss = pair_loss + 0.15 * grouped_tail(harm) + 0.25 * anchor_harm.sum() / available
    return loss + 0.8 * pair_loss

"""ECGR from prepared graph tensors to independent and paired neural readouts."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.conductance import FEATURES
from common.encoder import HEPEncoder
from common.graph import GraphTensor
from common.matching import aligned, cross_size_rows, role_pairs
from .core import TCADComplete
from .electrical import RailConnectivity, relax_voltage
from .readout import PROTOCOLS, ConductanceReadout, ConfidenceVoltageReadout


def default_config():
    return json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Circuit:
    """One full circuit. Degree and shared motif/slot IDs apply to P1 matching."""

    graph: GraphTensor
    electrical: torch.Tensor
    excitation: torch.Tensor
    degree: np.ndarray | None = None
    pairs: np.ndarray | None = None


@dataclass(frozen=True)
class ReadoutResult:
    independent: torch.Tensor
    paired: torch.Tensor | None = None
    evidence: torch.Tensor | None = None

    def relax(self, network: RailConnectivity, steps=6):
        """Return normalized NumPy voltages after target relaxation and masking."""
        target = relax_voltage(self.independent.detach().cpu().numpy(), network, steps)
        if self.paired is None:
            return target
        fixed = network.group_confidence[network.query_groups] == 1.0
        matched = self.evidence[:, -1].detach().cpu().numpy().astype(bool)
        return np.where(matched & ~fixed, self.paired.detach().cpu().numpy(), target)


class ECGR(nn.Module):
    """Combine the target predictor and the fitted readout for one feature set."""

    def __init__(self, *, conductance=True, config=None):
        super().__init__()
        config = default_config() if config is None else config
        backbone = HEPEncoder(**config["encoder"])
        self.core = TCADComplete(backbone, **config["core"])
        self.anchor_weight = config["p1_verified_anchor_weight"]
        self.width = config["readout"]["structure_dim"] + (len(FEATURES) if conductance else 0)
        head = ConductanceReadout if conductance else ConfidenceVoltageReadout
        self.readout = head(self.width, config["readout"]["observation_dim"], backbone.hidden_dim)

    def encode(self, circuit: Circuit):
        graph = circuit.graph
        backbone = self.core.backbone.encode_context(graph)
        context = self.core.encode_context(graph, circuit.electrical, backbone, circuit.excitation)
        return self.core.target(graph, context), context

    def _cross_size(self, target, reference, own, donor, mapping, exact):
        t, r = target.graph, reference.graph
        if np.shape(target.degree) != (t.node_count,) or np.shape(reference.degree) != (r.node_count,):
            raise ValueError("P1 requires one terminal degree per node on both circuits")
        if r.state is None:
            raise ValueError("P1 requires reference states")
        pairs, ref_pairs = role_pairs(t, target.pairs), role_pairs(r, reference.pairs)
        candidates, rows = cross_size_rows(t, r, pairs, ref_pairs, target.degree, reference.degree)
        # The compact candidate indices refer to 'rows'. The donor here is encoded in full.
        device = t.coordinates.device
        indices = torch.as_tensor(rows, device=device)[candidates.reference_index]
        result = self.core.cross_size(own, donor, r, replace(candidates, reference_index=indices))

        # A name match alone is insufficient for a measured cross-size anchor.
        ix = mapping.cpu().numpy()
        valid = (pairs == ref_pairs[ix]).all(axis=1) & (target.degree == reference.degree[ix])
        exact = exact & torch.as_tensor(valid, device=device)
        exact &= (t.motif_matched.flatten() > .5) & (r.motif_matched.flatten()[mapping] > .5)
        observed = r.value_norm[mapping].float()
        proposal = torch.lerp(result.prediction.value_norm, observed, self.anchor_weight * exact.float())
        anchor = torch.where(exact, observed, result.trial_voltage)
        return proposal, anchor, proposal, exact, result.trust_logit.sigmoid(), result.matched | exact

    def _evidence(self, protocol, target, reference, own, context):
        t, r = target.graph, reference.graph
        if r.node_count == 0 or r.value_norm is None or t.coordinates.device != r.coordinates.device:
            raise ValueError("expected a nonempty, solved reference on the target device")
        donor, ref_context = self.encode(reference)
        rows, kinds = aligned(protocol, t, r)
        mapping = torch.as_tensor(rows, device=t.coordinates.device, dtype=torch.long)
        kind = torch.as_tensor(kinds, device=t.coordinates.device)
        exact = kind == 1
        if protocol == "P1":
            columns = self._cross_size(target, reference, own, donor, mapping, exact)
        else:
            anchor = r.value_norm[mapping].float()
            if protocol == "P2":
                prediction = self.core.layout(own, donor, t, r, context, ref_context, mapping, kind)
                prior = donor.prediction.value_norm[mapping]
            else:
                prediction = self.core.corner(own, donor, t, r, mapping, kind)
                prior = anchor
            columns = prediction.value_norm, anchor, prior, exact, .5 + .5 * exact.float(), kind > 0
        proposal, anchor, prior, exact, confidence, matched = columns
        evidence = torch.column_stack((proposal, anchor.clamp(0, 1), prior, exact.float(),
                                       confidence, matched.float()))
        return evidence * matched[:, None]

    def forward(self, target: Circuit, structure: torch.Tensor, slots: torch.Tensor, *,
                protocol: str | None = None, reference: Circuit | None = None) -> ReadoutResult:
        """Pass neither optional argument for the independent prediction."""
        if ((protocol is None) != (reference is None)
                or (protocol is not None and protocol not in PROTOCOLS)):
            raise ValueError("supply both a reference and a P1/P2/P3 scenario, or neither")
        n = target.graph.node_count
        if structure.shape != (n, self.width) or slots.shape != (n, 3):
            raise ValueError(f"expected structure [{n}, {self.width}] and slots [{n}, 3]")
        own, context = self.encode(target)
        base = own.prediction.value_norm.float()
        absent = torch.zeros_like(base)
        observation = torch.column_stack((base, base, base, absent, absent,
                                          own.prediction.state_probabilities.float()))
        latent = own.latent.float()
        independent, _ = self.readout.target(structure, slots, observation, latent)
        if reference is None:
            return ReadoutResult(independent)
        evidence = self._evidence(protocol, target, reference, own, context)
        paired = self.readout.correct(structure, observation, latent, independent, evidence,
                                      PROTOCOLS.index(protocol))
        return ReadoutResult(independent, paired, evidence)

"""Continuous target and reference corrections from observable MOS responses."""

from dataclasses import dataclass

import numpy as np

from .electrical import relax_voltage


@dataclass(frozen=True)
class ProjectionPolicy:
    target_prior: float = 0.0
    reference_relaxation: float = 0.0
    reference_disagreement: float = 0.0
    same_node_corner_response: float | None = None
    layout_core_weight: float = 0.0
    cross_size_evidence_weight: float = 0.0


@dataclass(frozen=True)
class DisagreementPolicy(ProjectionPolicy):
    target_disagreement: float = 0.0
    layout_anchor_damping: float = 0.0
    cross_size_damping: float = 0.0
    novelty_half_response: float | None = None
    cross_size_core_weight: float = 0.0


class CircuitProjection:
    def __init__(self, target, repaired, matches, evidence, network, static_trace, novel, steps):
        groups = network.query_groups
        confidence = network.group_confidence[groups]
        self.fixed = confidence == 1.0
        self.independent = target
        self.raw_reference = repaired
        self.matches = matches
        self.evidence = evidence
        self.novel = novel
        self.static_voltage = static_trace[groups, 1]
        spread = static_trace[groups, -1]
        # Near-steady trajectories and missing training vocabulary favor the physical prior.
        self.prior_weight = (0.30 + 0.70 * novel) * (0.65 + 0.35 * confidence) * (1.0 - spread)
        self.relaxed_reference = {p: relax_voltage(voltage, network, steps=steps)
                                  for p, voltage in repaired.items()}

    def apply(self, policy):
        if policy == ProjectionPolicy():
            return self.independent, self.raw_reference
        adaptive = isinstance(policy, DisagreementPolicy)
        scale = 1.0
        if adaptive and policy.novelty_half_response is not None:
            circuit_novelty = float(self.novel.mean())
            scale = circuit_novelty ** 2 / (circuit_novelty ** 2 + policy.novelty_half_response ** 2)
        target = self.independent + scale * policy.target_prior * self.prior_weight * (self.static_voltage - self.independent)
        if adaptive:
            gap = self.static_voltage - self.independent
            confidence = np.minimum(2.0 * np.abs(gap), 1.0) ** 2
            target = target + scale * policy.target_disagreement * self.prior_weight * confidence * gap
        target = np.where(self.fixed, self.independent, target)
        repaired = {}
        for protocol, raw in self.raw_reference.items():
            proposal, anchor, _, exact = self.evidence[protocol].T
            if protocol == "P3" and policy.same_node_corner_response is not None:
                # The observed same-node anchor is stronger than a predicted operating state.
                voltage = anchor + policy.same_node_corner_response * (proposal - anchor)
                repaired[protocol] = np.where(self.matches[protocol], voltage, target)
                continue
            voltage = raw + scale * policy.reference_relaxation * (self.relaxed_reference[protocol] - raw)
            if protocol == "P2":
                weight = scale * policy.layout_core_weight * (0.75 + 0.25 * exact)
                voltage = np.where(self.fixed, raw, voltage)
                voltage = voltage + weight * (proposal - voltage)
                if adaptive:
                    gap = anchor - voltage
                    discrepancy = np.square(gap)
                    confidence = discrepancy / (discrepancy + 0.12 ** 2)
                    voltage = voltage + scale * policy.layout_anchor_damping * confidence * (0.60 + 0.40 * exact) * gap
            if protocol == "P1" and adaptive:
                weight = scale * policy.cross_size_core_weight * (0.60 + 0.40 * exact)
                voltage = voltage + weight * (proposal - voltage)
            delta = voltage - target
            disagreement = np.square(delta) * (0.5 + 0.5 * self.novel)
            correction_weight = 1.0 - scale * policy.reference_disagreement * disagreement
            if protocol == "P1":
                correction_weight *= 1.0 - scale * policy.cross_size_evidence_weight * (1.0 - exact) * (0.5 + 0.5 * self.novel)
                if adaptive:
                    correction_weight *= 1.0 - scale * policy.cross_size_damping * disagreement * (1.0 - exact)
            voltage = target + correction_weight * delta
            anchor_overrides_projection = protocol == "P2" and policy.layout_core_weight > 0
            anchor_overrides_projection |= protocol == "P2" and adaptive and policy.layout_anchor_damping > 0
            available = self.matches[protocol] & (~self.fixed | (anchor_overrides_projection & exact.astype(bool)))
            repaired[protocol] = np.where(available, voltage, target)
        return target, repaired

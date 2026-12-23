"""Final ECGR reference corrections on aligned arrays in normalized voltage units."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairEvidence:
    """Evidence restricted to the eligible target indices of one P1 or P2 pair.

    Each vector has length M. The two phase arrays have shape (M, 3).
    Indices select free nodes with a readout match, with an additional
    donor alignment required for P2. For P1, unaligned donor entries have
    zero reference_phase and measured values. Direct and matched are
    Boolean masks for verified anchors and donor alignment, respectively.
    Groups are nonnegative integer electrical group IDs. Before_physics
    contains the target estimates preceding physical calibration.
    """

    indices: np.ndarray
    anchor: np.ndarray
    direct: np.ndarray
    matched: np.ndarray
    target_phase: np.ndarray
    reference_phase: np.ndarray
    measured: np.ndarray
    before_physics: np.ndarray
    groups: np.ndarray


@dataclass(frozen=True)
class PeripheralPaths:
    """Boolean masks in P2 evidence order for verified peripheral paths."""

    delay: np.ndarray
    inverse: np.ndarray
    clock_gate: np.ndarray
    sense: np.ndarray
    supply: np.ndarray


def progress(values, lower, upper):
    return np.clip((values - lower) / (upper - lower), 0., 1.)


def flight_distance(estimate, branches):
    return np.abs(estimate[:, None] - branches).mean(axis=1)


def group_mean(values, groups):
    count = np.bincount(groups)
    return (np.bincount(groups, weights=values, minlength=len(count)) / count.clip(min=1))[groups]


def weighted_group_mean(groups, values, weights):
    totals = np.bincount(groups, weights=weights)
    weighted = np.bincount(groups, weights=values * weights, minlength=len(totals))
    return (weighted / totals.clip(min=1.e-8))[groups].astype(np.float32)


def group_prediction(e, own):
    """Combine locally matched anchors using measured agreement over an electrical group."""
    raw = e.anchor - own
    translated = e.measured + np.median(e.target_phase - e.reference_phase, axis=1)
    measured = np.where(e.matched, translated.clip(0., 1.) - own, raw)
    consistency = 1. - progress(flight_distance(e.measured, e.reference_phase), .09, .60)
    similarity = 1. - progress(np.abs(e.target_phase - e.reference_phase).mean(axis=1), .09, .49)
    target_vote = progress(flight_distance(own, e.target_phase) -
                           flight_distance(e.anchor, e.target_phase), -.05, .34)
    previous_vote = progress(np.sign(raw) * (e.before_physics - own), -.02, .36)
    response = .55 * target_vote + .45 * previous_vote

    strength = (e.direct * (.20 + .80 * np.sqrt(similarity * consistency)) +
                (~e.direct & e.matched) * .08 * similarity * consistency)
    verified = strength * e.direct
    center = weighted_group_mean(e.groups, raw, verified)
    variance = weighted_group_mean(e.groups, raw ** 2, verified) - center ** 2
    density = group_mean(verified, e.groups)
    coherence = 1. - progress(np.sqrt(variance.clip(min=0.)), .06, .30)
    group_support = progress(density, .02, .48) * coherence
    group_delta = .60 * center + .40 * weighted_group_mean(e.groups, measured, verified)

    stable = 1. - progress(np.ptp(e.target_phase, axis=1), .17, .55)
    small = 1. - progress(np.abs(raw), .13, .57)
    extreme = progress(np.abs(own - .5), .22, .48) * (1. - target_vote)
    local = strength * (.22 + .38 * (.62 * response + .18 * stable + .20 * small) + .40 * (1. - extreme))
    group_weight = 0.85 * group_support
    gain = 0.9 * (local + group_weight * (1. - local) * (.35 + .65 * response))
    correction = .60 * raw + .40 * measured
    correction += group_weight * (group_delta - correction)
    step = gain * correction.clip(-0.75, 0.75)
    direction = np.sign(step)
    motion = direction * (own - e.before_physics)
    corroborated = progress(motion, .035, .51)
    opposed = progress(-motion, .025, .44)
    step *= 1. - 0.72 * opposed
    step += 0.57 * e.direct * corroborated * raw.clip(-.65, .65)
    return np.clip(own + step.clip(-0.75, 0.75), 0., 1.)


def interval_prediction(e, own, paired):
    """Limit source residuals that move farther beyond all target supply trajectories."""
    delta = paired - own
    direction = np.sign(delta)
    source_fit = 1. - progress(flight_distance(e.measured, e.reference_phase), .14, .57)
    source_fit = .8 * source_fit + .2 * group_mean(source_fit, e.groups)
    phase_gap = np.abs(e.target_phase - e.reference_phase).mean(axis=1)
    similarity = 1. - progress(phase_gap, .08, .48)
    source_strength = np.sqrt(source_fit * (.5 + .5 * similarity))
    target_vote = progress(flight_distance(own, e.target_phase) -
                           flight_distance(paired, e.target_phase), -.06, .25)
    allowance = 0.3 + 0.65 * (.70 * source_strength + .30 * target_vote)

    magnitude = np.abs(delta)
    conflict = progress(magnitude, .19, .70) * (1. - .50 * (source_strength + target_vote))
    edge = np.where(direction > 0., e.target_phase.max(axis=1), e.target_phase.min(axis=1))
    beyond = progress(direction * (own - edge), .04, .48)
    near_rail = progress(direction * (own - .5), .20, .45)
    trajectory_risk = np.sqrt(beyond * near_rail)
    residual_risk = progress(magnitude, .08, .53) * (1. - .49 * source_strength)
    limit = (.43 + .57 * residual_risk) * trajectory_risk
    damping = 1. - 0.94 * limit
    step = (1. - .88 * conflict) * damping * allowance * np.tanh(delta / allowance)
    motion = direction * (own - e.before_physics)
    corroborated = progress(motion, .02, .42)
    opposed = progress(-motion, .025, .45)
    support = 0.48 * corroborated * (1. - limit)
    step += .28 * support * (damping * delta - step)
    step *= 1. - 0.75 * opposed * (.24 + .76 * (1. - source_strength))
    return np.clip(own + step, 0., 1.)


def revision_weight(protocol, total, evidence):
    if protocol == "P1":
        # Preserve structural correspondence when verified anchors are sparse.
        return float(progress(evidence.direct.mean(), .005, .02))
    # A nearly complete same-layout match supports transporting the measured
    # operating point even when the unanchored prediction is far from it.
    return 1. - float(progress(len(evidence.indices) / total, .96, .98))


def observe(evidence, own, paths, celsius):
    delay, inverse, clock = paths.delay, paths.inverse, paths.clock_gate
    if not all(np.any(mask) for mask in (delay, inverse, clock)):
        return None
    reference = evidence.measured
    phase = np.median(evidence.target_phase, axis=1)
    warm = progress(celsius, 68., 111.)
    delay_support = progress(float(np.mean(phase[delay] - reference[delay])), .55, .91)
    inverse_support = progress(float(np.mean(reference[inverse] - phase[inverse])), .56, .94)
    gate = float(np.mean(evidence.target_phase[clock, 0] - reference[clock]))
    variation = float(np.mean(np.ptp(evidence.target_phase[clock], axis=1)))
    clock_support = progress(.75 * gate + .25 * variation, .30, .82)
    delay_evidence = float(np.mean(own[delay] - reference[delay]))
    inverse_evidence = float(np.mean(reference[inverse] - own[inverse]))
    corroboration = progress(.22 * delay_evidence + .78 * inverse_evidence, .37, .81)
    support = warm * delay_support * inverse_support * clock_support * (.18 + .82 * corroboration)
    if not support:
        return None
    supported = delay | inverse | clock | paths.sense | paths.supply
    rising = (delay | clock).astype(np.float32)
    oppose = progress(np.abs(rising - reference), .26, .65)
    return rising, support * supported * oppose


def phase_envelope(value, evidence, own, paired, phase_support):
    """Limit near-rail transfer when the donor voltage conflicts with its trajectory."""
    reference = evidence.measured
    branches = evidence.target_phase
    being_pulled_high = reference > .5
    direction = np.where(being_pulled_high, 1., -1.).astype(np.float32)
    source_conflict = progress(flight_distance(reference, evidence.reference_phase), .13, .58)
    extreme_anchor = progress(np.abs(reference - .5), .29, .47)
    outward = progress(direction * (value - .5), .24, .46)
    own_motion = progress(direction * (own - evidence.before_physics), .018, .21)
    stability = .42 + .58 * (1. - .62 * own_motion)
    risk = extreme_anchor * source_conflict * outward * stability
    branch_edge = np.where(being_pulled_high, branches.max(axis=1), branches.min(axis=1))
    outside = progress(direction * (value - branch_edge), .005, .23)
    displacement = progress(np.abs(paired - own), .035, .28)
    cold = branches[:, 0]
    margin = .015
    edge = np.where(being_pulled_high, np.minimum(value, cold + margin), np.maximum(value, cold - margin))
    weight = .85 * progress(float(phase_support.max()), .16, .75) * risk
    weight *= (.35 + .65 * outside) * (.60 + .40 * displacement)
    scale = .29 + margin
    return np.clip(value + weight * scale * np.tanh((edge - value) / scale), 0., 1.)


class PeripheralReferenceProjection:
    """Apply the P1 group and P2 trajectory corrections to calibrated predictions.

    Supply an N-vector target and a protocol-to-N-vector mapping after
    correspondence calibration. Pairs maps P1/P2 to PairEvidence for
    eligible nodes only. Use an empty mapping to pass predictions through.
    When verified peripheral masks are available for P2, supply both paths
    and the target temperature in degrees Celsius.
    """

    def __init__(self, target, references, pairs, *, paths=None, celsius=None):
        self.target = target
        self.references = references
        self.pairs = pairs
        self.paths = paths
        self.celsius = celsius
        if not set(pairs) <= {"P1", "P2"} or not set(pairs) <= set(references):
            raise ValueError("each pair must identify an available P1 or P2 prediction")
        if paths is not None and celsius is None:
            raise ValueError("peripheral path correction requires the target temperature")

    def apply(self):
        """Return the target and corrected reference predictions without mutating inputs."""
        refs = dict(self.references)
        for protocol, evidence in self.pairs.items():
            indices = evidence.indices
            if not len(indices):
                continue
            weight = revision_weight(protocol, len(self.target), evidence)
            if weight == 0.:
                continue
            original = self.references[protocol]
            own = self.target[indices]
            paired = original[indices]
            voltage = original.copy()
            if protocol == "P1":
                voltage[indices] = group_prediction(evidence, own)
            else:
                voltage[indices] = interval_prediction(evidence, own, paired)
                if self.paths is not None and self.celsius > 68.:
                    peripheral = observe(evidence, own, self.paths, self.celsius)
                    if peripheral is not None:
                        rising, support = peripheral
                        prior = voltage[indices]
                        estimate = .05 + (1. - 2. * .05) * rising
                        value = np.clip(prior + .94 * support * (estimate - prior), 0., 1.)
                        voltage[indices] = phase_envelope(value, evidence, own, paired, support)
            if weight < 1.:
                voltage = original + weight * (voltage - original)
            refs[protocol] = voltage
        return self.target, refs

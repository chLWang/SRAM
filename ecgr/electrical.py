"""Physical observations and voltage relaxation on prepared MOS and passive groups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .core import ELECTRICAL_DIM, PARAMETERS


@dataclass(frozen=True)
class RailConnectivity:
    query_groups: np.ndarray
    group_voltage: np.ndarray
    group_confidence: np.ndarray
    drain: np.ndarray
    source: np.ndarray
    gate: np.ndarray
    p_channel: np.ndarray


class SwitchReadoutInputs:
    def __init__(self, graph: RailConnectivity):
        count = len(graph.group_voltage)
        self.groups = graph.query_groups
        confidence = graph.group_confidence
        voltage = graph.group_voltage
        drive = 0.5 + confidence * (voltage - 0.5)
        occupancy = np.log1p(np.bincount(self.groups, minlength=count))
        data = [voltage, confidence, occupancy]
        for level in (0, 1):
            branch = graph.p_channel == bool(level)
            left, right, gate = graph.drain[branch], graph.source[branch], graph.gate[branch]
            conduction = 1.0 - drive[gate] if level == 1 else drive[gate]
            terminals = np.bincount(left, minlength=count) + np.bincount(right, minlength=count)
            gate_count = np.bincount(gate, minlength=count)
            data.extend((np.log1p(terminals), np.log1p(gate_count)))
            reach = np.where(voltage == level, confidence, 0.0).astype(np.float32, copy=False)
            for step in range(1, 7):
                next_reach = reach.copy()
                attenuation = conduction * 0.90
                np.maximum.at(next_reach, left, attenuation * reach[right])
                np.maximum.at(next_reach, right, attenuation * reach[left])
                reach = next_reach
                if step in (1, 3, 6):
                    data.append(reach)
        self.features = np.column_stack(data).astype(np.float32, copy=False)

    def select(self, indices):
        return self.features[self.groups[indices]]


def relax_voltage(voltage: np.ndarray, network: RailConnectivity, steps: int = 6) -> np.ndarray:
    """Apply damped conductance updates with the neural voltage as a soft prior."""
    return relaxation_trajectory(voltage, network, (steps,))[steps]


def relaxation_trajectory(voltage: np.ndarray, network: RailConnectivity,
                          steps: tuple[int, ...], *, prior_strength: float = 1.0,
                          query_output: bool = True) -> dict[int, np.ndarray]:
    """Reuse conductance iterations for several relaxation depths."""
    if not steps or min(steps) < 0 or prior_strength <= 0:
        raise ValueError("relaxation requires nonnegative depths and a positive prior strength")
    groups = network.query_groups
    count = len(network.group_voltage)
    sizes = np.bincount(groups, minlength=count)
    occupied = sizes > 0
    prior = np.full(count, 0.5, dtype=np.float64)
    prior[occupied] = np.bincount(groups, weights=voltage, minlength=count)[occupied] / sizes[occupied]
    confidence = network.group_confidence
    fixed = confidence == 1.0
    prior = prior + confidence * (network.group_voltage - prior)
    prior_weight = prior_strength * np.where(occupied, 1.5, 0.10) + 2.0 * confidence
    observed = occupied | (confidence > 0)
    signal = prior.copy()

    active = (network.drain != network.source) & observed[network.gate]
    drain, source, gate = network.drain[active], network.source[active], network.gate[active]
    p_channel = network.p_channel[active]

    def snapshot():
        return (signal[groups] if query_output else signal).astype(voltage.dtype)

    samples = {0: snapshot()} if 0 in steps else {}
    for step in range(1, max(steps) + 1):
        low = np.minimum(signal[drain], signal[source])
        high = np.maximum(signal[drain], signal[source])
        overdrive = np.where(p_channel, high - signal[gate], signal[gate] - low)
        conductance = expit(16.0 * (overdrive - 0.32))
        source_mass = np.bincount(drain, weights=conductance, minlength=count)
        drain_mass = np.bincount(source, weights=conductance, minlength=count)
        neighbor = (np.bincount(drain, weights=conductance * signal[source], minlength=count)
                    + np.bincount(source, weights=conductance * signal[drain], minlength=count))
        updated = (prior_weight * prior + neighbor) / (prior_weight + source_mass + drain_mass)
        updated[fixed] = prior[fixed]
        signal = (signal + updated) * 0.5
        if step in steps:
            samples[step] = snapshot()
    return samples


def block_parameters(rows, block_count: int) -> np.ndarray:
    """Expand six parameter summaries into 24 ordered features per block."""
    if len(rows) != block_count:
        raise ValueError("electrical block count differs from graph")
    result = np.zeros((block_count, ELECTRICAL_DIM), dtype=np.float32)
    for expected, row in enumerate(rows):
        if int(row["block_index"]) != expected:
            raise ValueError("electrical block order differs from graph")
        parameters = row.get("parameter_summary", {})
        for column, name in enumerate(PARAMETERS):
            summary = parameters.get(name)
            if not summary or not summary["count"]:
                continue
            mean, deviation = summary["signed_log_mean"], summary["signed_log_std"]
            if name in ("mos:w", "mos:l"):
                mean = np.arcsinh(mean * 1e9)  # maintain sensitivity at nanometre scale
                deviation = np.arcsinh(deviation * 1e9)
            result[expected, column * 4:column * 4 + 4] = (
                1.0, np.log1p(summary["count"]), mean, deviation,
            )
    if not np.isfinite(result).all():
        raise ValueError("non-finite electrical input")
    return result


def switch_features(network: RailConnectivity) -> tuple[np.ndarray, np.ndarray]:
    """Return the 18 node features and the five relaxation statistics per group."""
    switch = SwitchReadoutInputs(network)
    neutral = np.full(len(network.query_groups), 0.5, dtype=np.float32)
    trace = relaxation_trajectory(neutral, network, (6, 12), prior_strength=0.3, query_output=False)
    low = relaxation_trajectory(neutral - 0.25, network, (12,), prior_strength=0.3, query_output=False)[12]
    high = relaxation_trajectory(neutral + 0.25, network, (12,), prior_strength=0.3, query_output=False)[12]
    static = np.column_stack((trace[6], trace[12], low, high, np.abs(high - low)))
    return np.column_stack((switch.features[switch.groups], static[switch.groups])), static

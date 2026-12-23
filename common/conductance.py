"""Rail reachability and target-only conductance features for grouped nodes."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit


FEATURES = ("drive", "confidence", "neutral_12", "neutral_32", "low_32", "high_32", "spread", "movement",
            "conducting_low", "conducting_high", "conducting_total", "gate_degree")


def _components(left, right, count):
    edges = coo_matrix((np.ones(len(left), dtype=np.bool_), (left, right)), shape=(count, count))
    return connected_components(edges, directed=False)


def _reachable(left, right, roots, count):
    group_count, group = _components(left, right, count)
    reached = np.zeros(group_count, dtype=np.bool_)
    reached[group[roots]] = True
    return reached[group]


def _resolve_rails(component_count, groups, switches, seeds, rounds):
    anchors = [np.unique(groups[seeds == level]) for level in range(2)]
    low, high = (np.isin(np.arange(component_count), anchor) for anchor in anchors)
    driven = low ^ high
    contradictory = low & high
    voltage = np.full(component_count, 0.5, dtype=np.float32)
    voltage[driven] = high[driven]
    confidence = driven.astype(np.float32)
    drain, source, gate, polarity = switches
    drain, source, gate = groups[drain], groups[source], groups[gate]
    valid = (drain != source) & ~contradictory[gate]
    for step in range(1, rounds + 1):
        known_gate = confidence[gate] > 0
        conducting = valid & known_gate & (voltage[gate] == 1 - polarity)
        low_mask, high_mask = conducting & (polarity == 0), conducting & (polarity == 1)
        low = _reachable(drain[low_mask], source[low_mask], anchors[0], component_count)
        high = _reachable(drain[high_mask], source[high_mask], anchors[1], component_count)
        update = (low ^ high) & ~(driven | contradictory)
        previous = confidence > 0
        new_voltage = np.where(update, high, 0.5)
        changed = update & ((new_voltage != voltage) | ~previous)
        voltage[~driven] = new_voltage[~driven]
        confidence[~(driven | update)] = 0.0
        confidence[changed] = 0.8 ** step
        if np.array_equal(previous, confidence > 0) and not np.any(changed):
            break
    return voltage, confidence


def solve_groups(groups, seeds, mos, group_count, query_count, supply_span):
    """Estimate switched potentials with all gate nets present in the iteration."""
    drain_net, source_net, gate_net, polarity, width, threshold = mos
    drain, source, gate = groups[drain_net], groups[source_net], groups[gate_net]
    active = drain != source
    drain, source, gate, polarity = (item[active] for item in (drain, source, gate, polarity))
    p_channel = polarity.astype(np.bool_)
    width = width[active].astype(np.float32)
    threshold = np.clip(threshold[active] / supply_span, 0.15, 0.50)
    rail, confidence = _resolve_rails(group_count, groups, mos[:4], seeds, rounds=8)
    fixed = confidence == 1
    query_groups, inverse = np.unique(groups[:query_count], return_inverse=True)
    # Keep finite weak conduction through unresolved switches and a small diagonal mass.
    tie = 0.035 + 0.40 * confidence ** 2

    def incidence(left, right):
        return np.bincount(drain, weights=left, minlength=group_count) + np.bincount(
            source, weights=right, minlength=group_count)

    def trajectory(fill, *, keep_flows=False):
        prior = fill + confidence * (rail - fill)
        value = prior.copy()
        initial = None
        for step in range(1, 33):
            left, right, gated = value[drain], value[source], value[gate]
            overdrive = np.where(p_channel, np.maximum(left, right) - gated, gated - np.minimum(left, right))
            average_drive = np.where(p_channel, 0.5 * (left + right) - gated, gated - 0.5 * (left + right))
            active = expit(18.0 * (overdrive - threshold))
            saturation = expit(8.0 * (average_drive - threshold))
            conductance = width * (0.001 + active * (0.10 + 0.90 * saturation))
            mass = incidence(conductance, conductance)
            weighted = incidence(conductance * right, conductance * left)
            proposed = ((tie * prior + weighted) / (tie + mass)).astype(np.float32)
            proposed[fixed] = rail[fixed]
            value += (proposed - value) * 0.65
            if step == 12 and keep_flows:
                initial = value[query_groups].copy()
        if not keep_flows:
            return value[query_groups]
        low = incidence(conductance * (1.0 - right), conductance * (1.0 - left))
        high = incidence(conductance * right, conductance * left)
        return initial, value[query_groups], low[query_groups], high[query_groups], mass[query_groups]

    before, neutral, incoming_low, incoming_high, mass = trajectory(0.5, keep_flows=True)
    low, high = trajectory(0.20), trajectory(0.80)
    degree = np.bincount(gate, minlength=group_count)[query_groups]
    observations = np.column_stack((rail[query_groups], confidence[query_groups], before, neutral, low, high,
                                    np.abs(high - low), neutral - before, np.log1p(incoming_low),
                                    np.log1p(incoming_high), np.log1p(mass), np.log1p(degree)))
    return observations.astype(np.float32), inverse.astype(np.int32)

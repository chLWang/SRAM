"""Optional P2 and P3 anchor corrections applied after reference projection."""

import numpy as np


def extraction_anchor_weight(independent, anchor, resistor_change, baseline_change):
    """Restore stable pre-layout anchors where post-layout differences are substantial."""
    if not len(anchor) or baseline_change is None:
        return np.zeros_like(anchor), 0.
    gap = float(np.abs(independent - anchor).mean())
    consensus = 1. - np.clip((gap - .027) / .133, 0., 1.)
    extraction = np.clip((resistor_change - baseline_change) / (.16 * baseline_change + 1.e-6), 0., 1.)
    return consensus * extraction, gap


def preserve_layout_anchors(prior, anchor, indices, weight, strength):
    """Blend toward the measured anchor on the admissible matched nodes."""
    values = prior.copy()
    values[indices] += strength * weight * (anchor - values[indices])
    return values


def anchor_risk(prior, independent, anchor):
    """Summarize condition displacement on the set of admissible matched nodes."""
    movement = prior - anchor
    absolute = np.abs(movement)
    magnitude = float(absolute.mean()) if len(absolute) else 0.
    agreement = np.maximum(np.sign(movement) * (independent - anchor), 0.)
    corroboration = float(np.dot(absolute, agreement) / max(float(absolute.sum()), 1.e-12))
    displaced = np.clip((magnitude - .075) / .125, 0., 1.)
    supported = np.clip((corroboration - .13) / .27, 0., 1.)
    return float(displaced * supported), magnitude, corroboration


def corner_anchor_weights(prior, independent, reference, *, high_strength):
    if not len(reference):
        return 0., 0.
    risk, motion, _ = anchor_risk(prior, independent, reference)
    gap = float(np.abs(independent - reference).mean())
    closeness = 1. - np.clip((gap - .064) / .066, 0., 1.)
    quiet = 1. - np.clip((motion - .025) / .055, 0., 1.)
    return high_strength * risk, float(closeness * quiet)


def guarded_corner_voltage(prior, independent, reference, indices, high_weight, anchor_weight, strength):
    values = prior.copy()
    baseline = prior[indices]
    source_weight = min(1. - high_weight, strength * anchor_weight)
    values[indices] = baseline + high_weight * (independent[indices] - baseline) + source_weight * (reference - baseline)
    return values


def corrected_references(independent, predictions, *, matched, free, anchors, resistor_change=None):
    """Return a corrected protocol mapping using normalized node voltages.

    Use this additional step for paired SADRL and SASSL predictions only.
    Independent and free are length-N vectors of calibrated target voltages
    and Boolean eligibility. Predictions, matched and anchors map protocols
    to length-N voltage vectors, Boolean match masks and aligned reference
    voltages. For P2, resistor_change is the per-node L1 distance between
    the four resistor features of the target and aligned reference blocks.
    """
    values = predictions.copy()
    for protocol in ("P2", "P3"):
        if protocol not in predictions:
            continue
        mask = matched[protocol]
        indices = np.flatnonzero(mask & free)
        if not len(indices):
            continue
        before = predictions[protocol]
        reference = anchors[protocol][indices]
        if protocol == "P2":
            if resistor_change is None:
                raise ValueError("P2 requires the aligned resistor feature differences")
            # The baseline uses all matched nodes, including fixed nodes.
            positive = resistor_change[mask & (resistor_change > 1.e-6)]
            threshold = float(np.median(positive)) if len(positive) else None
            weight, _ = extraction_anchor_weight(independent[indices], reference,
                                                  resistor_change[indices], threshold)
            values[protocol] = preserve_layout_anchors(before, reference, indices, weight, 1.)
        else:
            high, low = corner_anchor_weights(before[indices], independent[indices], reference,
                                              high_strength=.83)
            values[protocol] = guarded_corner_voltage(before, independent, reference, indices,
                                                       high, low, .8)
    return values

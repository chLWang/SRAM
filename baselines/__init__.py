"""Control initializations, returned in volts for the selected target nodes."""

import numpy as np

from common.conductance import FEATURES


def rail_based(observations, vss, vdd):
    """Assign VDD only for a high path. Unresolved and conflicting drives use VSS."""
    rail = observations[:, FEATURES.index("drive")]
    return np.where(rail == 1, vdd, vss)


def conducting_path_only(observations, vss, vdd):
    """Use the neutral-start conducting-path estimate after 32 updates."""
    neutral = observations[:, FEATURES.index("neutral_32")].astype(np.float64)
    return vss + (vdd - vss) * neutral


def restricted_oracle(default_volts, rows):
    """Offline control using solved target values on the chosen nodes, without clipping."""
    return np.asarray(default_volts, dtype=np.float64)[rows]

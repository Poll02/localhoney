"""Statistics: paired bootstrap CIs, Wilson intervals, online-curve summaries."""
import math

import numpy as np


def boot_ci(d, B, rng):
    """Mean of d with a 95% bootstrap CI (d = per-password difference, paired)."""
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilson(succ, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = succ / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, centre - half, centre + half


def users_to_fraction(curve, universal, oracle, fracs=(0.5, 0.8, 0.9)):
    """First number of users at which the EMA curve reaches a fraction of the oracle gain."""
    gain = universal - oracle
    out = {}
    for f in fracs:
        hit = None
        if gain > 0:
            for users, _, e in curve:
                if (universal - e) / gain >= f:
                    hit = users
                    break
        out[f"{int(f * 100)}%"] = hit
    return out

"""Attacker utilities: lexical features, choice with random tie-break."""
import numpy as np

from .generators import DIGITS, LOWER, UPPER, SYMBOLS


def features(pw):
    return [len(pw), sum(c in DIGITS for c in pw), sum(c in UPPER for c in pw),
            sum(c in LOWER for c in pw), sum(c in SYMBOLS for c in pw),
            float(pw[-1] in DIGITS), float(pw[0] in UPPER), float(pw.isdigit()),
            float(pw.isalpha())]


def pick(scores, rng):
    """Index of the max score, ties broken at random."""
    s = np.asarray(scores, dtype=float)
    best = np.flatnonzero(s >= s.max() - 1e-9)
    return int(rng.choice(best))

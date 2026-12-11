"""Decoy generators: chaffing-by-tweaking and pools sampled from a password model."""
import string

DIGITS, LOWER, UPPER = string.digits, string.ascii_lowercase, string.ascii_uppercase
SYMBOLS = string.punctuation


class PoolGenerator:
    """Decoys from a password model, drawn from a pre-sampled pool."""

    def __init__(self, sampler):
        self.sampler, self.pool = sampler, []

    def decoys(self, real, k1, rng):
        got = []
        while len(got) < k1:
            if not self.pool:
                self.pool = self.sampler(4096)
            w = self.pool.pop()
            if w != real and w not in got:
                got.append(w)
        return got


def tweak(real, rng, max_chars, t=3):
    """Chaffing-by-tweaking: re-draw each of the last t characters within its class."""
    chars = list(real)
    for i in range(max(0, len(chars) - t), len(chars)):
        c = chars[i]
        pool = (DIGITS if c in DIGITS else LOWER if c in LOWER else UPPER if c in UPPER else SYMBOLS)
        chars[i] = rng.choice(pool)
    return "".join(chars)


def tweak_decoys(real, k1, rng, max_chars):
    got, tries = [], 0
    while len(got) < k1 and tries < 500:
        w = tweak(real, rng, max_chars)
        tries += 1
        if w != real and w not in got:
            got.append(w)
    while len(got) < k1:                      # very short passwords: tweak more positions
        w = tweak(real, rng, max_chars, t=len(real))
        if w != real and w not in got:
            got.append(w)
    return got

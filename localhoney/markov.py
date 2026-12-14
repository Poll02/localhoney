"""Character-level Markov (n-gram) password model with Witten-Bell smoothing.

Used as an attacker model from a different family than PassGPT: the
likelihood-ratio attacker with P_hat = PassGPT + psi shares the base model with
the defender, so PassGPT's own systematic errors cancel out in P_hat / Q. A
Markov model trained only on the attacker's data does not share them.
"""
import math
from collections import defaultdict

from .data import ALLOWED

BOS, EOS = "\x02", "\x03"


class MarkovModel:
    def __init__(self, order=4):
        self.n = order                     # context length = order - 1
        self.count = defaultdict(lambda: defaultdict(int))   # context -> next char -> count
        self.total = defaultdict(int)
        self.vocab = len(ALLOWED) + 1      # characters + end symbol

    def fit(self, passwords):
        k = self.n - 1
        for pw in passwords:
            s = BOS * k + pw + EOS
            for i in range(k, len(s)):
                for j in range(k + 1):     # all context lengths 0..k
                    ctx = s[i - j:i]
                    self.count[ctx][s[i]] += 1
                    self.total[ctx] += 1
        return self

    def _prob(self, ctx, c):
        """Witten-Bell: P(c|h) = (C(h,c) + T(h) P(c|h')) / (C(h) + T(h))."""
        lower = 1.0 / self.vocab if ctx == "" else self._prob(ctx[1:], c)
        if ctx == "":
            tot = self.total.get("", 0)
            if tot == 0:
                return lower
            t = len(self.count[""])
            return (self.count[""].get(c, 0) + t * lower) / (tot + t)
        tot = self.total.get(ctx, 0)
        if tot == 0:
            return lower
        t = len(self.count[ctx])
        return (self.count[ctx].get(c, 0) + t * lower) / (tot + t)

    def log2prob(self, pw):
        k = self.n - 1
        s = BOS * k + pw + EOS
        return sum(math.log2(self._prob(s[i - k:i], s[i])) for i in range(k, len(s)))

    def log2probs(self, passwords):
        return [self.log2prob(p) for p in passwords]

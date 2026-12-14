"""
Where does the gain of psi_c come from? Breaks the generic and specific parts of
the premise test down by password type, and lists the passwords that contribute
most to the specific part.

Rebuilds the exact test split of each seed (same code and random sequence as
experiments/premise.py) and aligns it with the per-password -log2 Q(x) saved in
nll_seed_<s>.npz.

  python -m analysis.by_password_class --results results_v2

Output goes to the console and to <results>/by_password_class.txt.
Note: the output lists real test passwords; keep it out of the repository.
"""
import argparse
import collections
import json
import os
import random
import re

import numpy as np

from localhoney.data import read_accounts, split_accounts

CLASSES = ["digits only", "lowercase only", "letters + trailing digits", "other alphanumeric", "with symbols"]


def password_class(p):
    if p.isdigit():
        return "digits only"
    if re.fullmatch(r"[a-z]+", p):
        return "lowercase only"
    if re.fullmatch(r"[a-z]+[0-9]+", p):
        return "letters + trailing digits"
    if re.fullmatch(r"[A-Za-z0-9]+", p):
        return "other alphanumeric"
    return "with symbols"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_v2", help="output folder of experiments.premise")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    with open(os.path.join(a.results, "args.json")) as f:
        args = json.load(f)
    comms = dict(e.split("=", 1) for e in args["data"])
    raw = {c: read_accounts(p, args["max_chars"])[0] for c, p in comms.items()}

    rows = {c: [] for c in comms}                       # (password, generic, specific)
    used = []
    for seed in args["seeds"]:
        path = os.path.join(a.results, f"nll_seed_{seed}.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        rng = random.Random(seed)                       # same sequence as premise.run_seed
        for c in comms:
            _, test = split_accounts(raw[c], rng, args["n_train"], args["n_test"])
            U, M, O = z[f"universal__{c}"], z[f"mix__{c}"], z[f"{c}__{c}"]
            if len(test) != len(U):
                raise SystemExit(f"seed {seed}, {c}: split size {len(test)} != saved {len(U)}; "
                                 "data or arguments differ from the original run")
            rows[c] += [(p, u - m, m - o) for p, u, m, o in zip(test, U, M, O)]
        used.append(seed)

    out = [f"Seeds pooled: {used}. Gains in bits/password (generic = universal - mix, "
           f"specific = mix - own psi).\n"]
    for c, r in rows.items():
        out.append(f"== {c}  ({len(r)} test passwords)")
        out.append(f"{'class':<27}{'share':>7}{'generic':>9}{'specific':>10}{'% of specific':>15}")
        total_spec = sum(sp for _, _, sp in r)
        groups = collections.defaultdict(list)
        for p, ge, sp in r:
            groups[password_class(p)].append((ge, sp))
        for k in sorted(groups, key=lambda k: -len(groups[k])):
            v = np.array(groups[k])
            out.append(f"{k:<27}{len(v) / len(r):7.1%}{v[:, 0].mean():+9.2f}{v[:, 1].mean():+10.2f}"
                       f"{v[:, 1].sum() / total_spec:15.0%}")
        contrib, count = collections.defaultdict(float), collections.Counter()
        for p, _, sp in r:
            contrib[p] += sp
            count[p] += 1
        top = sorted(contrib.items(), key=lambda kv: -kv[1])[:a.top]
        out.append("top contributions to the specific gain (occurrences, mean bits): "
                   + ", ".join(f"{p} ({count[p]}x, {v / count[p]:+.1f})" for p, v in top))
        out.append("")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(a.results, "by_password_class.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()

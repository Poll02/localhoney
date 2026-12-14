"""
Correctness checks of the experimental pipeline (run before trusting the results).

Check 1 - sampling vs probabilities.
  Sample many passwords from a generator Q and compare the observed count of the
  most frequent ones with the count predicted by Q(x) (renormalised over the valid
  passwords, using the measured acceptance rate). Large z-scores mean that the
  decoys we sample do not follow the Q we use to score them.

Check 2 - null experiment.
  The "real" passwords of the test users are sampled from the same generator as
  the decoys, so real and decoys are indistinguishable by construction: every
  attacker must be at about 1/k. An attacker clearly above 1/k reveals an artifact
  of the pipeline (formatting, filtering, decoding, classifier leakage...).
  A_popular, which always picks the sweetword with the highest Q, measures the
  small bias due to decoys being required to differ from the real password.

  python -m experiments.sanity_checks --data phpbb=data/phpbb-withcount.txt

Output: console and <out>/sanity_summary.txt (no passwords from the datasets,
only sampled strings in check 1).
"""
import argparse
import collections
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from localhoney.data import read_accounts, split_for_attack
from localhoney.model import load_model, encode, check_char_level, nll_bits_all, sample_passwords
from localhoney.adaptation import train_prompt
from localhoney.generators import PoolGenerator
from localhoney.attackers import features, pick
from localhoney.markov import MarkovModel
from localhoney.stats import wilson


def check_sampling(model, tok, prompt, label, a, device, P):
    t0 = time.time()
    stats = {}
    samples = sample_passwords(model, tok, prompt, a.n_samples, a.max_chars, a.gen_batch, device, stats=stats)
    acc = stats["accepted"] / stats["drawn"]
    # select the most frequent strings on one half, count them on the other half:
    # selecting and counting on the same sample would inflate the counts of rare
    # strings that happened to come out several times (winner's curse)
    half = len(samples) // 2
    sel, cnt = collections.Counter(samples[:half]), collections.Counter(samples[half:])
    top = [w for w, _ in sel.most_common(a.top)]
    lq = -nll_bits_all(model, *encode(tok, top, a.max_chars), prompt, a.eval_batch, device)
    q = 2.0 ** lq / acc                          # Q restricted to valid passwords
    exp = q * (len(samples) - half)
    obs = np.array([cnt[w] for w in top])
    keep = exp >= 5                              # z-test only where it is meaningful
    z = (obs - exp) / np.sqrt(exp)
    P(f"--- check 1, {label}: {len(samples)} samples, acceptance {acc:.1%} ({time.time() - t0:.0f}s)")
    P(f"{'sample':<14}{'observed':>9}{'expected':>10}{'z':>7}")
    for w, o, e, zz in list(zip(top, obs, exp, z))[:15]:
        P(f"{w:<14}{o:>9}{e:>10.1f}{zz:>+7.2f}")
    if keep.sum() == 0:
        P("no string with expected count >= 5: distribution too flat for this check "
          "(increase --n-samples)\n")
        return dict(acceptance=acc, tested=0, ok=None)
    zk = z[keep]
    n_big = int((np.abs(zk) > 3).sum())
    ok = n_big <= max(1, round(0.02 * len(zk)))
    P(f"{len(zk)} strings tested (expected >= 5): max |z| = {np.abs(zk).max():.2f}, "
      f"|z| > 3 for {n_big}, mean z = {zk.mean():+.2f} -> {'OK' if ok else 'CHECK'}\n")
    return dict(acceptance=acc, tested=int(len(zk)), max_abs_z=float(np.abs(zk).max()),
                n_abs_z_gt3=n_big, ok=bool(ok))


def null_experiment(model, tok, prompt, label, psi_att, markov, a, device, rng, nrng, P):
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    k1 = a.k - 1
    gen = PoolGenerator(lambda n: sample_passwords(model, tok, prompt, n, a.max_chars, a.gen_batch, device))

    def build(n_users):
        reals = sample_passwords(model, tok, prompt, n_users, a.max_chars, a.gen_batch, device)
        sets = []
        for real in reals:
            sw = gen.decoys(real, k1, rng) + [real]
            rng.shuffle(sw)
            sets.append((sw, sw.index(real)))
        return sets

    def scores(sets):
        flat = [w for sw, _ in sets for w in sw]
        enc = encode(tok, flat, a.max_chars)
        sh = (len(sets), a.k)
        lu = (-nll_bits_all(model, *enc, None, a.eval_batch, device)).reshape(sh)
        la = (-nll_bits_all(model, *enc, psi_att, a.eval_batch, device)).reshape(sh)
        lq = (-nll_bits_all(model, *enc, prompt, a.eval_batch, device)).reshape(sh)
        lm = np.array(markov.log2probs(flat)).reshape(sh)
        return flat, lu, la, lq, lm

    def feats(flat, lu, la, lq, lm):
        L = lu.reshape(-1), la.reshape(-1), lq.reshape(-1), lm.reshape(-1)
        return np.array([features(w) + [u, s, q, m, s - q, u - q, m - q]
                         for w, u, s, q, m in zip(flat, *L)])

    test, train = build(a.n_users), build(a.n_users)
    T, C = scores(test), scores(train)
    truth = np.array([j for _, j in test])
    n = len(truth)
    _, LU, LA, LQ, LM = T
    succ = {
        "A_univ": sum(pick(LU[u] - LQ[u], nrng) == truth[u] for u in range(n)),
        "A_site": sum(pick(LA[u] - LQ[u], nrng) == truth[u] for u in range(n)),
        "A_markov": sum(pick(LM[u] - LQ[u], nrng) == truth[u] for u in range(n)),
        "A_popular": sum(pick(LQ[u], nrng) == truth[u] for u in range(n)),
    }
    y = np.array([1 if j == t else 0 for _, t in train for j in range(a.k)])
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=a.seed).fit(feats(*C), y)
    pt = clf.predict_proba(feats(*T))[:, 1].reshape(n, a.k)
    succ["A_clf"] = sum(pick(pt[u], nrng) == truth[u] for u in range(n))

    P(f"--- check 2, null experiment, {label}: {n} users, k = {a.k} ({time.time() - t0:.0f}s)")
    res = {}
    for att, s in succ.items():
        p, lo, hi = wilson(int(s), n)
        inside = lo <= 1 / a.k <= hi
        res[att] = dict(success=p, ci=[lo, hi], contains_1_over_k=bool(inside))
        P(f"  {att:<10} {p:6.1%} [{lo:5.1%}, {hi:5.1%}]  {'OK' if inside else 'ABOVE 1/k' if lo > 1 / a.k else 'below 1/k'}")
    P("")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="name=path; the first community is used")
    ap.add_argument("--model", default="javirandor/passgpt-10characters")
    ap.add_argument("--max-chars", type=int, default=10)
    ap.add_argument("--n-samples", type=int, default=100000)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-users", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--gen-batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results_sanity")
    a = ap.parse_args()

    if a.device == "auto":
        a.device = ("cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(a.device)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def P(x=""):
        print(x)
        lines.append(x)

    tok, model = load_model(a.model, device)
    check_char_level(tok, a.max_chars)
    name, path = a.data[0].split("=", 1)
    accounts, _ = read_accounts(path, a.max_chars)
    sp = split_for_attack(accounts, rng, a.n_users, a.n_train)
    targs = SimpleNamespace(mode="bos", prompt_len=1, epochs=a.epochs, lr=a.lr, batch=a.batch)
    print(f"training defender and attacker psi on '{name}'")
    psi_def = train_prompt(model, tok, *encode(tok, sp["defender"], a.max_chars), targs, device, f"defender psi_{name}")
    psi_att = train_prompt(model, tok, *encode(tok, sp["attacker"], a.max_chars), targs, device, f"attacker psi_{name}")
    markov = MarkovModel(order=4).fit(sp["attacker"])

    P(f"Sanity checks | model {a.model} | community {name} | seed {a.seed}\n")
    results = {}
    for label, prompt in [("universal", None), (f"psi_{name}", psi_def)]:
        results[label] = dict(
            sampling=check_sampling(model, tok, prompt, label, a, device, P),
            null=null_experiment(model, tok, prompt, label, psi_att, markov, a, device, rng, nrng, P))
    with open(os.path.join(a.out, "sanity_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "sanity.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved in {a.out}/")


if __name__ == "__main__":
    main()

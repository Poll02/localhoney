"""
Core experiment: do community-adapted decoys fool a site-aware attacker?
Generators: tweak, universal, wrong community, mix, online@n, oracle.
Attackers: A_univ, A_site (likelihood ratio), A_clf (PassFilter-style classifier).
Was attack_test.py.

Run from the repository root:
  python -m experiments.attack --data phpbb=data/phpbb-withcount.txt ... --seeds 0
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from localhoney.data import read_accounts, split_for_attack
from localhoney.model import load_model, encode, check_char_level, nll_bits_all, sample_passwords
from localhoney.adaptation import train_prompt, online_checkpoints
from localhoney.generators import PoolGenerator, tweak_decoys
from localhoney.attackers import features, pick
from localhoney.markov import MarkovModel

ATTACKERS = ("A_univ", "A_site", "A_markov", "A_clf")


def attackers_in(r):
    return [a for a in ATTACKERS if a in r]
from localhoney.stats import wilson


def run_seed(seed, comms_raw, tok, model, args, device):
    from sklearn.ensemble import HistGradientBoostingClassifier
    print(f"\n========== seed {seed} ==========")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    names = list(comms_raw)
    k1 = args.k - 1

    splits = {c: split_for_attack(comms_raw[c], rng, args.n_users, args.n_train) for c in names}
    for c in names:
        s = splits[c]
        print(f"  {c:>14}: test {len(s['test'])} | clf {len(s['clf'])} | "
              f"defender {len(s['defender'])} | attacker {len(s['attacker'])}")

    def train(pw, label):
        return train_prompt(model, tok, *encode(tok, pw, args.max_chars), args, device, label)

    def logq(pws, prompt):
        """log2 Q(w) for a list of passwords."""
        return -nll_bits_all(model, *encode(tok, pws, args.max_chars), prompt, args.eval_batch, device)

    print("  training soft prompts")
    psi_def = {c: train(splits[c]["defender"], f"defender psi_{c}") for c in names}
    psi_att = {c: train(splits[c]["attacker"], f"attacker psi_{c}") for c in names}
    markov = {c: MarkovModel(order=4).fit(splits[c]["attacker"]) for c in names}
    psi_mix = {}
    for c in names:
        others = [o for o in names if o != c]
        per = len(splits[c]["defender"]) // len(others)
        mix = []
        for o in others:
            pool = splits[o]["defender"]
            mix.extend(rng.sample(pool, min(per, len(pool))))
        rng.shuffle(mix)
        psi_mix[c] = train(mix, f"mix psi_not_{c}")

    results = {}
    for ci, c in enumerate(names):
        print(f"  --- community {c}")
        wrong = names[(ci + 1) % len(names)]
        online = online_checkpoints(model, tok, splits[c]["defender"], args.online_at, args, device)
        gens = {"tweak": None, "universal": None, f"wrong({wrong})": psi_def[wrong],
                "mix": psi_mix[c]}
        for n_u, p in sorted(online.items()):
            gens[f"online@{n_u}"] = p
        gens["oracle"] = psi_def[c]

        res_c = {}
        for gname, prompt in gens.items():
            t0 = time.time()
            is_tweak = gname == "tweak"
            if not is_tweak:
                gen = PoolGenerator(lambda n, p=prompt: sample_passwords(
                    model, tok, p, n, args.max_chars, args.gen_batch, device))

            def build_sets(reals):
                sets = []
                for real in reals:
                    dec = (tweak_decoys(real, k1, rng, args.max_chars) if is_tweak
                           else gen.decoys(real, k1, rng))
                    sw = dec + [real]
                    order = list(range(args.k))
                    rng.shuffle(order)
                    sw = [sw[i] for i in order]
                    sets.append((sw, sw.index(real)))
                return sets

            test_sets = build_sets(splits[c]["test"])
            clf_sets = build_sets(splits[c]["clf"])

            def score_sets(sets):
                flat = [w for sw, _ in sets for w in sw]
                lu = logq(flat, None)
                la = logq(flat, psi_att[c])
                lq = np.zeros_like(lu) if is_tweak else logq(flat, prompt)
                lm = np.array(markov[c].log2probs(flat))
                return (lu.reshape(len(sets), args.k), la.reshape(len(sets), args.k),
                        lq.reshape(len(sets), args.k), lm.reshape(len(sets), args.k), flat)

            LU, LA, LQ, LM, flat = score_sets(test_sets)
            cLU, cLA, cLQ, cLM, cflat = score_sets(clf_sets)
            truth = np.array([j for _, j in test_sets])

            succ = {}
            succ["A_univ"] = sum(pick(LU[u] - LQ[u], nrng) == truth[u] for u in range(len(truth)))
            succ["A_site"] = sum(pick(LA[u] - LQ[u], nrng) == truth[u] for u in range(len(truth)))
            # attacker from a different model family (Markov, trained on its own site data)
            succ["A_markov"] = sum(pick(LM[u] - LQ[u], nrng) == truth[u] for u in range(len(truth)))

            def feat_matrix(sets, lu, la, lq, lm):
                X = []
                for u, (sw, _) in enumerate(sets):
                    for j, w in enumerate(sw):
                        X.append(features(w) + [lu[u, j], la[u, j], lq[u, j], lm[u, j],
                                                la[u, j] - lq[u, j], lu[u, j] - lq[u, j],
                                                lm[u, j] - lq[u, j]])
                return np.array(X)

            Xc = feat_matrix(clf_sets, cLU, cLA, cLQ, cLM)
            yc = np.array([1 if j == t else 0 for _, t in clf_sets for j in range(args.k)])
            clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xc, yc)
            pt = clf.predict_proba(feat_matrix(test_sets, LU, LA, LQ, LM))[:, 1].reshape(len(truth), args.k)
            succ["A_clf"] = sum(pick(pt[u], nrng) == truth[u] for u in range(len(truth)))

            n = len(truth)
            ce = float("nan") if is_tweak else float(-LQ[np.arange(n), truth].mean())
            res_c[gname] = dict(residual_ce=ce,
                                **{a: wilson(int(s), n) for a, s in succ.items()},
                                example=test_sets[0][0])
            print(f"    {gname:<18} H(P,Q)={ce:6.2f}  " +
                  "  ".join(f"{a} {res_c[gname][a][0]:5.1%}" for a in ATTACKERS) +
                  f"   ({time.time() - t0:.0f}s)")
        results[c] = res_c
    return results


def report(all_res, names, k, out):
    L = []
    P = L.append
    P(f"First-guess success of the attacker (ideal 1/k = {1 / k:.0%}); [..] = 95% Wilson CI.")
    P("H(P,Q) = residual cross-entropy of the generator on the real test passwords (bits/pwd);\n"
      "-oracle = H(P,Q) minus the oracle's, i.e. the extra KL(P_c||Q) compared to the oracle.\n")
    for seed, res in all_res.items():
        for c in names:
            P(f"--- seed {seed} | {c}")
            ref = res[c]["oracle"]["residual_ce"]
            att = attackers_in(res[c]["universal"])
            P(f"{'generator':<20} {'H(P,Q)':>7} {'-oracle':>8} | " + " | ".join(f"{a:>20}" for a in att))
            for g, r in res[c].items():
                cells = [f"{r[a][0]:5.1%} [{r[a][1]:4.1%},{r[a][2]:4.1%}]" for a in att]
                P(f"{g:<20} {r['residual_ce']:7.2f} {r['residual_ce'] - ref:+8.2f} | " + " | ".join(f"{x:>20}" for x in cells))
            ex = res[c].get("oracle", {}).get("example")
            if ex:
                P(f"  example sweetwords (oracle): {ex}")
            P("")
        sane = [res[c]["universal"]["A_univ"][0] for c in names]
        P(f"sanity check (A_univ vs universal generator, should be ~{1 / k:.0%}): "
          + ", ".join(f"{c} {v:.1%}" for c, v in zip(names, sane)))
        P("")
    text = "\n".join(L)
    print("\n" + text)
    with open(os.path.join(out, "summary_attack.txt"), "w") as f:
        f.write(text + "\n")


def plot(all_res, names, k, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    markers = dict(zip(names, ["o", "s", "^", "D", "v", "P"]))

    # 1) excess cross-entropy over the oracle vs A_site success.
    #    Absolute cross-entropy is not comparable across communities (each has its own
    #    entropy H(P_c)); H(P_c,Q) - H(P_c,Q_oracle) = KL(P_c||Q) - KL(P_c||Q_oracle) is.
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for seed, res in all_res.items():
        for c in names:
            ref = res[c]["oracle"]["residual_ce"]
            xs, ys = [], []
            for g, r in res[c].items():
                if g == "tweak" or math.isnan(r["residual_ce"]):
                    continue
                xs.append(r["residual_ce"] - ref); ys.append(r["A_site"][0])
            ax.scatter(xs, ys, marker=markers[c], label=c if seed == list(all_res)[0] else None, alpha=0.8)
    ax.axhline(1 / k, ls=":", color="black", label=f"ideal 1/k = {1 / k:.0%}")
    ax.set_xlabel("excess cross-entropy over the oracle, H(P_c,Q) - H(P_c,Q_oracle) (bits/pwd)")
    ax.set_ylabel("A_site first-guess success")
    ax.set_title("Closer decoy distribution -> lower attacker success?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ce_vs_success.png"), dpi=150)
    plt.close(fig)

    # 2) per community: success by generator and attacker (first seed)
    seed0 = list(all_res)[0]
    res = all_res[seed0]
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.6 * len(names)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, names):
        gens = list(res[c])
        x = np.arange(len(gens))
        att = attackers_in(res[c]["universal"])
        w = 0.8 / len(att)
        for i, a in enumerate(att):
            v = [res[c][g][a][0] for g in gens]
            lo = [res[c][g][a][0] - res[c][g][a][1] for g in gens]
            hi = [res[c][g][a][2] - res[c][g][a][0] for g in gens]
            ax.bar(x + (i - (len(att) - 1) / 2) * w, v, w, yerr=[lo, hi], capsize=2, label=a)
        ax.axhline(1 / k, ls=":", color="black")
        ax.set_xticks(x, gens, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("success")
        ax.set_title(f"{c} (seed {seed0})", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success_by_generator.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model", default="javirandor/passgpt-10characters")
    ap.add_argument("--max-chars", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-users", type=int, default=1000, help="test users (and classifier users) per community")
    ap.add_argument("--n-train", type=int, default=10000, help="max size of defender and attacker splits")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--gen-batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--online-at", type=int, nargs="+", default=[1000, 2000, 5000, 10000])
    ap.add_argument("--online-batch", type=int, default=64)
    ap.add_argument("--online-lr", type=float, default=1e-2)
    ap.add_argument("--lr-t0", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results_attack")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.mode, args.prompt_len = "bos", 1

    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"device: {device} | model: {args.model} | k = {args.k} | seeds: {args.seeds}")
    tok, model = load_model(args.model, device)
    check_char_level(tok, args.max_chars)
    comms_raw = {}
    for entry in args.data:
        name, path = entry.split("=", 1)
        comms_raw[name], _ = read_accounts(path, args.max_chars)
    names = list(comms_raw)

    all_res, t_start = {}, time.time()
    for seed in args.seeds:
        path = os.path.join(args.out, f"attack_seed_{seed}.json")
        if args.resume and os.path.exists(path):
            with open(path) as f:
                all_res[seed] = json.load(f)
            print(f"seed {seed}: loaded from {path}")
            continue
        t0 = time.time()
        all_res[seed] = run_seed(seed, comms_raw, tok, model, args, device)
        with open(path, "w") as f:
            json.dump(all_res[seed], f, indent=2)
        print(f"  seed {seed} done in {(time.time() - t0) / 60:.1f} min")

    report(all_res, names, args.k, args.out)
    plot(all_res, names, args.k, args.out)
    print(f"\nall done in {(time.time() - t_start) / 60:.1f} min; results in {args.out}/")


if __name__ == "__main__":
    main()

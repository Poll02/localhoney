"""
Premise test: does a learned soft prompt psi bring PassGPT closer to a
community's password distribution? (3 seeds, paired bootstrap CIs, leave-one-out
mix baseline, online simulation). Was premise_test_v2.py.

Run from the repository root:
  python -m experiments.premise --data phpbb=data/phpbb-withcount.txt ... --seeds 0 1 2 --online phpbb
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from localhoney.data import read_accounts, split_accounts
from localhoney.model import load_model, encode, check_char_level, nll_bits_all
from localhoney.adaptation import train_prompt, online_run
from localhoney.stats import boot_ci, users_to_fraction


def run_seed(seed, comms_raw, tok, model, args, device):
    print(f"\n========== seed {seed} ==========")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    names = list(comms_raw)

    data = {}
    for c in names:
        train, test = split_accounts(comms_raw[c], rng, args.n_train, args.n_test)
        data[c] = dict(train_pw=train,
                       train=encode(tok, train, args.max_chars),
                       test=encode(tok, test, args.max_chars))
        print(f"  {c:>14}: {len(train)} train / {len(test)} test")

    nll = {}                                    # nll[(model, test_comm)] -> array of bits
    for c in names:
        nll[("universal", c)] = nll_bits_all(model, *data[c]["test"], None, args.eval_batch, device)

    print("  soft prompt per community (psi_c)")
    for p in names:
        prompt = train_prompt(model, tok, *data[p]["train"], args, device, f"psi_{p}")
        for c in names:
            nll[(p, c)] = nll_bits_all(model, *data[c]["test"], prompt, args.eval_batch, device)
        del prompt

    print("  leave-one-out mix (psi_not_c)")
    for c in names:
        others = [o for o in names if o != c]
        per = len(data[c]["train_pw"]) // len(others)          # same total size as psi_c
        mix = []
        for o in others:
            pool = data[o]["train_pw"]
            mix.extend(rng.sample(pool, min(per, len(pool))))
        rng.shuffle(mix)
        prompt = train_prompt(model, tok, *encode(tok, mix, args.max_chars), args, device,
                              f"psi_not_{c}")
        nll[("mix", c)] = nll_bits_all(model, *data[c]["test"], prompt, args.eval_batch, device)
        del prompt

    online = None
    if args.online:
        c = args.online
        print(f"  online adaptation on '{c}'")
        curve = online_run(model, tok, *data[c]["train"], *data[c]["test"], args, device)
        online = dict(community=c, curve=curve,
                      universal=float(nll[("universal", c)].mean()),
                      oracle=float(nll[(c, c)].mean()))
    return names, nll, online


def analyse_seed(seed, names, nll, online, args):
    brng = np.random.default_rng(seed + 1000)
    res = dict(seed=seed, matrix={}, decomposition={}, pairwise={}, online=online)
    rows = ["universal"] + names
    for r in rows:
        res["matrix"][r] = {c: float(nll[(r, c)].mean()) for c in names}
    res["matrix"]["mix"] = {c: float(nll[("mix", c)].mean()) for c in names}

    for c in names:
        U, M, O = nll[("universal", c)], nll[("mix", c)], nll[(c, c)]
        res["decomposition"][c] = dict(
            total=boot_ci(U - O, args.bootstrap, brng),
            generic=boot_ci(U - M, args.bootstrap, brng),
            specific=boot_ci(M - O, args.bootstrap, brng))
        # own psi vs each other community's psi, on c's test set
        res["pairwise"][c] = {p: boot_ci(nll[(p, c)] - O, args.bootstrap, brng)
                              for p in names if p != c}
    if online:
        online["users_to_fraction_of_oracle"] = users_to_fraction(
            online["curve"], online["universal"], online["oracle"])
    return res


def fmt(ci):
    m, lo, hi = ci
    star = "*" if (lo > 0 or hi < 0) else " "
    return f"{m:+.2f} [{lo:+.2f},{hi:+.2f}]{star}"


def report(results, names, out):
    seeds = [r["seed"] for r in results]
    lines = []
    P = lines.append
    P(f"Seeds: {seeds}.  Values in bits/password.  [..] = 95% paired bootstrap CI, * = excludes 0.\n")

    for r in results:
        P(f"--- seed {r['seed']}: decomposition of the gain (universal -> psi_c)")
        P(f"{'community':>14} | {'total':>22} | {'generic (U-mix)':>22} | {'specific (mix-psi_c)':>22}")
        for c in names:
            d = r["decomposition"][c]
            P(f"{c:>14} | {fmt(d['total']):>22} | {fmt(d['generic']):>22} | {fmt(d['specific']):>22}")
        P("")

    P("--- across seeds: mean +- std of the point estimates")
    P(f"{'community':>14} | {'total':>14} | {'generic':>14} | {'specific':>14} | specific CI excl. 0")
    agg = {}
    for c in names:
        vals = {k: np.array([r["decomposition"][c][k][0] for r in results])
                for k in ("total", "generic", "specific")}
        sig = sum(1 for r in results if r["decomposition"][c]["specific"][1] > 0)
        agg[c] = {k: (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
                  for k, v in vals.items()}
        agg[c]["specific_significant_seeds"] = sig
        P(f"{c:>14} | " + " | ".join(f"{agg[c][k][0]:+.2f} +- {agg[c][k][1]:.2f}"
                                    for k in ("total", "generic", "specific"))
          + f" | {sig}/{len(results)} seeds")
    P("")

    P("--- own psi_c vs other communities' psi_p on c's test set (H(psi_p) - H(psi_c), > 0 = own better)")
    for c in names:
        parts = []
        for p in names:
            if p == c:
                continue
            ms = [r["pairwise"][c][p][0] for r in results]
            sig = sum(1 for r in results if r["pairwise"][c][p][1] > 0)
            parts.append(f"vs psi_{p}: {np.mean(ms):+.2f} ({sig}/{len(results)} sig.)")
        P(f"{c:>14}: " + "; ".join(parts))
    P("")

    on = [r["online"] for r in results if r.get("online")]
    if on:
        P(f"--- online adaptation on '{on[0]['community']}' (EMA psi): users needed to reach a "
          f"fraction of the offline (oracle) gain")
        for r in results:
            if r.get("online"):
                P(f"  seed {r['seed']}: {r['online']['users_to_fraction_of_oracle']}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    return agg


def plot(results, names, agg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) decomposition: stacked generic + specific, error bars = std across seeds
    x = np.arange(len(names))
    gen = np.array([agg[c]["generic"][0] for c in names])
    spe = np.array([agg[c]["specific"][0] for c in names])
    gen_sd = np.array([agg[c]["generic"][1] for c in names])
    spe_sd = np.array([agg[c]["specific"][1] for c in names])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x, gen, color="#9db4d6", label="generic (universal -> mix of other sites)")
    ax.bar(x, spe, bottom=np.where(spe >= 0, gen, gen + spe), color="#1f4e8c",
           label="specific (mix -> own site)")
    ax.errorbar(x - 0.12, gen, yerr=gen_sd, fmt="none", ecolor="black", capsize=3)
    ax.errorbar(x + 0.12, gen + spe, yerr=spe_sd, fmt="none", ecolor="black", capsize=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, names)
    ax.set_ylabel("cross-entropy reduction (bits/password)")
    ax.set_title(f"Gain of psi_c over universal PassGPT ({len(results)} seeds, mean +- std)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "decomposition.png"), dpi=150)
    plt.close(fig)

    # 2) matrix averaged over seeds, rows: universal, mix (leave-one-out), psi_p
    rows = ["universal", "mix"] + names
    m = np.array([[np.mean([r["matrix"][row][c] for r in results]) for c in names] for row in rows])
    d = m - m[0:1]
    lim = np.abs(d).max() or 1.0
    fig, ax = plt.subplots(figsize=(1.6 * len(names) + 3, 0.7 * len(rows) + 1.8))
    im = ax.imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), ["universal", "mix (others)"] + [f"psi_{n}" for n in names])
    for i in range(len(rows)):
        for j in range(len(names)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xlabel("test community")
    ax.set_title("Test cross-entropy (bits/pwd), mean over seeds")
    fig.colorbar(im, ax=ax, label="bits vs universal (blue = better)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mismatch_matrix.png"), dpi=150)
    plt.close(fig)

    # 3) online curves as fraction of the oracle gain, per seed, then mean +- std.
    #    (Absolute cross-entropy differs between seeds because test sets differ;
    #     the fraction 0 = universal, 1 = offline psi makes seeds comparable.)
    on = [r["online"] for r in results if r.get("online")]
    if on:
        L = min(len(o["curve"]) for o in on)
        users = np.array([u for u, _, _ in on[0]["curve"][:L]])

        def frac(o, k):
            g = o["universal"] - o["oracle"]
            return [(o["universal"] - pt[k]) / g if g > 0 else np.nan for pt in o["curve"][:L]]

        raw = np.array([frac(o, 1) for o in on])
        ema = np.array([frac(o, 2) for o in on])
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for arr, lab, ls in [(ema, "online psi (EMA)", "-"), (raw, "online psi (raw)", "--")]:
            mu, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
            ax.plot(users, mu, ls, marker="o" if ls == "-" else None, label=lab)
            ax.fill_between(users, mu - sd, mu + sd, alpha=0.2)
        ax.axhline(0, ls=":", color="gray", label="universal")
        ax.axhline(1, ls=":", color="black", label="offline psi (oracle)")
        ax.set_xlabel("registered users")
        ax.set_ylabel("fraction of the oracle gain")
        ax.set_title(f"Online adaptation on {on[0]['community']} ({len(on)} seeds, mean +- std)")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "online_curve.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="name=path entries, one per community")
    ap.add_argument("--model", default="javirandor/passgpt-10characters")
    ap.add_argument("--max-chars", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--mode", choices=["bos", "prefix"], default="bos")
    ap.add_argument("--prompt-len", type=int, default=8, help="m, only for --mode prefix")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--online", default=None, help="community name for the online simulation")
    ap.add_argument("--online-users", type=int, default=10000)
    ap.add_argument("--online-batch", type=int, default=64)
    ap.add_argument("--online-lr", type=float, default=1e-2)
    ap.add_argument("--lr-t0", type=float, default=10.0, help="lr_t = lr / sqrt(1 + t/t0), t = updates")
    ap.add_argument("--ema", type=float, default=0.9, help="EMA decay of psi per update")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--resume", action="store_true", help="skip seeds already saved in --out")
    args = ap.parse_args()

    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"device: {device} | model: {args.model} | mode: {args.mode} | seeds: {args.seeds}")
    tok, model = load_model(args.model, device)
    check_char_level(tok, args.max_chars)

    comms_raw = {}
    for entry in args.data:
        name, path = entry.split("=", 1)
        comms_raw[name], cov = read_accounts(path, args.max_chars)
        print(f"{name:>14}: {len(comms_raw[name])} usable accounts ({cov:.0%} representable)")
    if args.online and args.online not in comms_raw:
        raise SystemExit(f"--online {args.online}: not among the communities")

    results = []
    t_start = time.time()
    for seed in args.seeds:
        path = os.path.join(args.out, f"seed_{seed}.json")
        if args.resume and os.path.exists(path):
            print(f"\nseed {seed}: found {path}, skipping")
            with open(path) as f:
                results.append(json.load(f))
            continue
        t0 = time.time()
        names, nll, online = run_seed(seed, comms_raw, tok, model, args, device)
        res = analyse_seed(seed, names, nll, online, args)
        np.savez_compressed(os.path.join(args.out, f"nll_seed_{seed}.npz"),
                            **{f"{m}__{c}": v for (m, c), v in nll.items()})
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        results.append(res)
        print(f"  seed {seed} done in {(time.time() - t0) / 60:.1f} min")

    names = list(comms_raw)
    agg = report(results, names, args.out)
    with open(os.path.join(args.out, "aggregate.json"), "w") as f:
        json.dump(agg, f, indent=2)
    plot(results, names, agg, args.out)
    print(f"\nall done in {(time.time() - t_start) / 60:.1f} min; results in {args.out}/")


if __name__ == "__main__":
    main()

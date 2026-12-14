"""
Figures of the proposal / report from saved results.

  python -m analysis.make_figures --premise results_v2 --attack results_attack --out proposal

Produces (PDF + PNG), for whatever results are available:
  fig_decomposition   generic vs specific gain per community (premise test)
  fig_online          online adaptation, fraction of the oracle gain (premise test)
  fig_ce_vs_success   excess cross-entropy over the oracle vs A_site success (attack)
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"phpbb": "phpBB", "myspace": "MySpace", "singles": "singles.org", "faithwriters": "FaithWriters"}
BLUE, LIGHT = "#1f4e8c", "#a9bcd9"


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=150)
    plt.close(fig)
    print("saved", os.path.join(out, name))


def fig_decomposition(seeds, out):
    names = list(seeds[0]["decomposition"])
    gen = np.array([[s["decomposition"][c]["generic"][0] for c in names] for s in seeds])
    spe = np.array([[s["decomposition"][c]["specific"][0] for c in names] for s in seeds])
    sd = (lambda a: a.std(0, ddof=1)) if len(seeds) > 1 else (lambda a: np.zeros(a.shape[1]))
    g, p, sg, sp = gen.mean(0), spe.mean(0), sd(gen), sd(spe)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(x, g, 0.6, color=LIGHT, label="generic (universal $\\to$ mix of other sites)")
    ax.bar(x, p, 0.6, bottom=g, color=BLUE, label="specific (mix $\\to$ own site)")
    ax.errorbar(x - 0.08, g, yerr=sg, fmt="none", ecolor="k", capsize=2.5, lw=0.8)
    ax.errorbar(x + 0.08, g + p, yerr=sp, fmt="none", ecolor="k", capsize=2.5, lw=0.8)
    for i in range(len(names)):
        ax.text(x[i] + 0.34, g[i] + p[i] - 0.05, f"{g[i] + p[i]:.2f}", ha="left", va="center", fontsize=8.5)
    ax.set_xticks(x, [LABELS.get(n, n) for n in names])
    ax.set_ylabel("cross-entropy reduction\n(bits/password)")
    ax.set_ylim(0, max(g + p) * 1.25)
    ax.set_xlim(-0.5, len(names) - 0.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, out, "fig_decomposition")


def fig_online(seeds, out):
    on = [s["online"] for s in seeds if s.get("online")]
    if not on:
        return
    L = min(len(o["curve"]) for o in on)
    users = np.array([pt[0] for pt in on[0]["curve"][:L]])
    fr = np.array([[(o["universal"] - pt[2]) / (o["universal"] - o["oracle"]) for pt in o["curve"][:L]] for o in on])
    m = fr.mean(0)
    sd = fr.std(0, ddof=1) if len(on) > 1 else np.zeros_like(m)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(users, m, "-o", color=BLUE, ms=3.5, label=f"online $\\psi$ (EMA), mean of {len(on)} seeds")
    ax.fill_between(users, m - sd, m + sd, color=BLUE, alpha=0.18, lw=0)
    ax.axhline(1, ls=":", color="k", lw=1)
    ax.text(users[-1], 1.02, "offline $\\psi_c$ (oracle)", ha="right", fontsize=8)
    ax.axhline(0, ls=":", color="gray", lw=1)
    ax.text(users[-1], 0.03, "universal PassGPT", ha="right", fontsize=8, color="gray")
    ax.set_xlabel("registered users")
    ax.set_ylabel("fraction of oracle gain")
    ax.set_ylim(-0.05, 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    save(fig, out, "fig_online")


def fig_ce_vs_success(attack, out, k=10):
    markers = ["o", "s", "^", "D", "v", "P"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    names = list(attack[0])
    for i, c in enumerate(names):
        xs, ys = [], []
        for res in attack:
            ref = res[c]["oracle"]["residual_ce"]
            for g, r in res[c].items():
                if g == "tweak" or r["residual_ce"] != r["residual_ce"]:      # skip NaN
                    continue
                xs.append(r["residual_ce"] - ref)
                ys.append(r["A_site"][0])
        ax.scatter(xs, ys, marker=markers[i % len(markers)], s=22, alpha=0.85, label=LABELS.get(c, c))
    ax.axhline(1 / k, ls=":", color="k", lw=1)
    ax.text(ax.get_xlim()[1], 1 / k + 0.01, f"ideal 1/k = {1 / k:.0%}", ha="right", fontsize=8)
    ax.set_xlabel("excess cross-entropy over the oracle (bits/password)")
    ax.set_ylabel("site-aware attacker success")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig_ce_vs_success")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--premise", default="results_v2")
    ap.add_argument("--attack", default="results_attack")
    ap.add_argument("--out", default="proposal")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})

    seeds = load(os.path.join(a.premise, "seed_*.json"))
    if seeds:
        fig_decomposition(seeds, a.out)
        fig_online(seeds, a.out)
    else:
        print(f"no premise results in {a.premise}")
    attack = load(os.path.join(a.attack, "attack_seed_*.json"))
    if attack:
        fig_ce_vs_success(attack, a.out)
    else:
        print(f"no attack results in {a.attack}")


if __name__ == "__main__":
    main()

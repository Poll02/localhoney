# LocalHoney

Neural honeywords that adapt to their community at registration time.
Project for *Machine Learning and Security* (Sapienza University of Rome).

Honeywords store, for each user, the real password together with k-1 decoys;
a login with a decoy reveals that the password database was stolen and cracked.
LocalHoney generates decoys with PassGPT (frozen) and adapts it to the site's
community through a single learned input vector psi, updated online from the
passwords the server sees at registration time, which are then discarded.
See `proposal/` for the idea, the formalisation and the preliminary results.

## Repository layout

```
localhoney/          library code
  data.py            reading password lists with counts, disjoint splits
  model.py           PassGPT loading, soft prompt psi, -log Q(x), sampling
  adaptation.py      psi offline (oracle, attacker, mix) and online
  generators.py      chaffing-by-tweaking, pools sampled from a model
  attackers.py       features and choice rule of the attackers
  markov.py          4-gram Witten-Bell model (attacker of a different family)
  stats.py           bootstrap and Wilson intervals
  crypto.py          Argon2id, HMAC-signed messages, AES-GCM
  honeychecker.py    stores the real index, raises alarms
  login_server.py    registration and login with honeywords
experiments/
  premise.py         does psi bring PassGPT closer to a community?
  attack.py          do adapted decoys fool a site-aware attacker?
  sanity_checks.py   is the pipeline itself correct? (run before attack.py)
analysis/
  by_password_class.py  where the gain comes from, by password type
  make_figures.py       figures of the proposal/report from saved results
scripts/download_data.py
tests/               fast tests with a tiny random model (CPU)
demo.py              registration -> theft -> login with a decoy -> alarm
proposal/            LaTeX source of the proposal and its figures
```

## Setup

1. Python 3.12 and a virtual environment:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1          # Windows PowerShell
   source .venv/bin/activate           # Linux / macOS
   ```
2. PyTorch for your hardware. For AMD Radeon on Windows, use the pip
   commands of AMD's "PyTorch via PIP installation" page (ROCm on Radeon
   docs). For NVIDIA or CPU, see pytorch.org.
3. The rest:
   ```
   pip install -r requirements.txt
   ```
4. Check the GPU (ROCm also uses the `cuda` API):
   ```
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Data

```
python scripts/download_data.py
```
Downloads four public password lists with counts (phpBB, MySpace,
singles.org, FaithWriters) from SecLists into `data/`.

**These are real leaked passwords.** `data/` and all experiment outputs are
in `.gitignore`: outputs contain real test passwords (example sweetwords,
per-password probabilities). Do not commit or publish them.

## Reproducing the results

Run from the repository root (commands on one line in PowerShell).

Premise test (about 35 minutes on an RX 9060 XT for 3 seeds):
```
python -m experiments.premise --data phpbb=data/phpbb-withcount.txt myspace=data/myspace-withcount.txt singles=data/singles.org-withcount.txt faithwriters=data/faithwriters-withcount.txt --seeds 0 1 2 --online phpbb
```

Correctness checks (a few minutes):
```
python -m experiments.sanity_checks --data phpbb=data/phpbb-withcount.txt
```
1. sampling vs probabilities: the observed frequency of the most common sampled
   passwords must match Q(x) (|z| <= 3 for almost all of them);
2. null experiment: real passwords also sampled from Q, so every attacker,
   classifier included, must stay at about 1/k = 10%.
Both lines must say OK before the attacker results mean anything.

Attacker experiment (KV-cache sampling, roughly 3-4x faster than before; the
first run took about 2 hours per seed without it):
```
python -m experiments.attack --data phpbb=data/phpbb-withcount.txt myspace=data/myspace-withcount.txt singles=data/singles.org-withcount.txt faithwriters=data/faithwriters-withcount.txt --seeds 0 1 2 --out results_attack_v2
```
Attackers: `A_univ` (universal PassGPT), `A_site` (psi trained on the
attacker's disjoint split), `A_markov` (4-gram model on the same split, a
different model family, so its errors do not cancel with the defender's), and
`A_clf` (classifier trained on simulated sweetword sets with all the above as
features).
Both accept `--resume` to skip seeds already saved in the output folder.

Analyses and figures from the saved results:
```
python -m analysis.by_password_class --results results_v2
python -m analysis.make_figures --premise results_v2 --attack results_attack_v2 --out proposal
```
`by_password_class` rebuilds the test splits, so it needs the same `data/`
files and is run from the repository root. Its output lists real test
passwords: keep it out of the repository.

## Tests and demo

```
python -m pytest -q
python demo.py
```
The tests use a tiny random model and run on CPU in a few seconds. The demo
uses the tweaking generator by default (`--model` to use PassGPT).

## Status

Done:
- premise test (3 seeds): psi reduces cross-entropy by 1.5-3.3 bits/password,
  with a significant site-specific part;
- attacker experiment (1 seed, first version): site-aware attacker success goes
  from 42-60% (universal PassGPT) to 13-16% (offline psi), 20-27% for the
  classifier;
- correctness checks (sampling vs probabilities, null experiment), KV-cache
  sampling, Markov attacker;
- prototype of login server, honeychecker and cryptography, with a demo.

To do:
- attacker experiment with 3 seeds and the Markov attacker;
- attacker knowledge sweep;
- membership attack on psi and DP updates;
- online adaptation wired into the login server (`generator.learn`).

The use of an LLM assistant in preparing parts of this project is stated in
the report.

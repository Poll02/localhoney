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
  stats.py           bootstrap and Wilson intervals
  crypto.py          Argon2id, HMAC-signed messages, AES-GCM
  honeychecker.py    stores the real index, raises alarms
  login_server.py    registration and login with honeywords
experiments/
  premise.py         does psi bring PassGPT closer to a community?
  attack.py          do adapted decoys fool a site-aware attacker?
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

Attacker experiment (about 2 hours per seed on the same GPU):
```
python -m experiments.attack --data phpbb=data/phpbb-withcount.txt myspace=data/myspace-withcount.txt singles=data/singles.org-withcount.txt faithwriters=data/faithwriters-withcount.txt --seeds 0
```
Both accept `--resume` to skip seeds already saved in the output folder.

Analyses and figures from the saved results:
```
python -m analysis.by_password_class --results results_v2
python -m analysis.make_figures --premise results_v2 --attack results_attack --out proposal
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
- attacker experiment (1 seed): site-aware attacker success goes from 42-60%
  (universal PassGPT) to 13-16% (offline psi), 20-27% for the classifier;
- prototype of login server, honeychecker and cryptography, with a demo.

To do:
- correctness checks: sampling vs probabilities consistency, attacker equal
  to the defender's model must give 1/k;
- attacker from a different model family; attacker knowledge sweep;
- faster sampling (KV cache) and more seeds;
- membership attack on psi and DP updates;
- online adaptation wired into the login server (`generator.learn`).

The use of an LLM assistant in preparing parts of this project is stated in
the report.

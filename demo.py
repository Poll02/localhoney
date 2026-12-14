"""
End-to-end demo: registration -> database theft -> login with a decoy -> alarm.

By default it uses the chaffing-by-tweaking generator (no model needed).
With --model it uses PassGPT (universal, or with a soft prompt saved via
--psi). Offline cracking is simulated: we assume the attacker has already
recovered the k sweetwords of each stolen account.

  python demo.py
  python demo.py --model javirandor/passgpt-10characters
"""
import argparse
import os
import random
import shutil
import tempfile

from localhoney import crypto
from localhoney.generators import tweak_decoys
from localhoney.honeychecker import Honeychecker
from localhoney.login_server import LoginServer

USERS = {"alice": "sunshine1", "bob": "phpbb2", "carol": "jesus777", "dave": "qwerty12"}


class TweakGenerator:
    def __init__(self):
        self.rng = random.Random()

    def decoys(self, real, n):
        return tweak_decoys(real, n, self.rng, max_chars=10)


class PassGPTGenerator:
    def __init__(self, model_name, device="cpu"):
        import torch
        from localhoney.model import load_model, sample_passwords
        from localhoney.generators import PoolGenerator
        tok, model = load_model(model_name, torch.device(device))
        self.pool = PoolGenerator(lambda n: sample_passwords(model, tok, None, n, 10, 512, torch.device(device)))
        self.rng = random.Random()

    def decoys(self, real, n):
        return self.pool.decoys(real, n, self.rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="localhoney_demo_")
    mac_key, enc_key = crypto.new_key(), crypto.new_key()
    hc = Honeychecker(os.path.join(work, "honeychecker.db"), mac_key, enc_key)
    gen = PassGPTGenerator(args.model, args.device) if args.model else TweakGenerator()
    cheap_argon2 = dict(time_cost=1, memory_cost=8 * 1024)   # demo speed only
    server = LoginServer(os.path.join(work, "login.db"), hc, mac_key, gen, k=10, argon2_params=cheap_argon2)

    print("== 1. registration")
    stolen = {}
    for u, pw in USERS.items():
        stolen[u] = server.register(u, pw, _simulation_return=True)
        print(f"  {u:<6} registered ({len(stolen[u])} sweetwords stored as Argon2id hashes)")

    print("\n== 2. legitimate login")
    print("  alice / sunshine1 ->", server.login("alice", "sunshine1"))
    print("  alice / wrongpass ->", server.login("alice", "wrongpass"))

    print("\n== 3. the database is stolen and cracked offline")
    shutil.copy(os.path.join(work, "login.db"), os.path.join(work, "stolen.db"))
    for u, sw in stolen.items():
        print(f"  {u:<6} sweetwords: {sw}")

    print("\n== 4. the attacker logs in with a guess")
    rng = random.Random(1)
    for u, sw in stolen.items():
        guess = rng.choice(sw)
        res = server.login(u, guess)
        print(f"  {u:<6} tries {guess!r:<14} -> {res}")

    print(f"\n== honeychecker alarms: {len(hc.alarms)}")
    for a in hc.alarms:
        print(f"  breach detected: honeyword used for user {a['user']!r}")
    server.close()
    hc.close()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()

"""Login server with honeywords.

Registration: generate k-1 decoys, shuffle, hash the k sweetwords with Argon2id
(one salt per user), send the index of the real password to the honeychecker,
then (optionally) let the generator learn from the password, and discard it.

The order "generate first, learn after" matters: a user's decoys come from the
generator state that has not seen their password (see the proposal).
"""
import json
import secrets
import sqlite3

from . import crypto


class LoginServer:
    def __init__(self, db_path, honeychecker, mac_key, generator, k=10, argon2_params=None):
        """`generator` must provide decoys(real, n) -> list[str]; it may provide
        learn(password) for online adaptation (LocalHoney)."""
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS users (user TEXT PRIMARY KEY, salt BLOB, hashes TEXT)")
        self.hc, self.mac_key = honeychecker, mac_key
        self.gen, self.k = generator, k
        self.argon2 = argon2_params
        self._rng = secrets.SystemRandom()

    def close(self):
        self.db.close()

    def _send(self, payload):
        return self.hc.handle(crypto.sign(self.mac_key, payload))

    def register(self, user: str, password: str, _simulation_return=False):
        decoys = self.gen.decoys(password, self.k - 1)                    # 1. generate
        sweetwords = decoys + [password]
        self._rng.shuffle(sweetwords)
        index = sweetwords.index(password)
        salt = crypto.new_salt()                                          # 2. store
        hashes = [crypto.hash_password(w, salt, self.argon2).hex() for w in sweetwords]
        self.db.execute("INSERT INTO users VALUES (?, ?, ?)", (user, salt, json.dumps(hashes)))
        self.db.commit()
        self._send({"op": "set", "user": user, "index": index})
        if hasattr(self.gen, "learn"):                                    # 3. learn
            self.gen.learn(password)
        out = list(sweetwords) if _simulation_return else None           # simulation only
        del password, sweetwords, decoys                                  # 4. discard
        return out

    def login(self, user: str, password: str) -> str:
        """'ok', 'wrong-password', 'unknown-user' or 'ALARM' (a honeyword was used)."""
        row = self.db.execute("SELECT salt, hashes FROM users WHERE user = ?", (user,)).fetchone()
        if row is None:
            return "unknown-user"
        salt, hashes = row[0], [bytes.fromhex(h) for h in json.loads(row[1])]
        j = crypto.matching_index(password, salt, hashes, self.argon2)
        if j is None:
            return "wrong-password"
        res = self._send({"op": "check", "user": user, "index": j})
        return "ok" if res.get("result") == "real" else "ALARM"

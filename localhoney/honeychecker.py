"""Honeychecker: the only component that knows which sweetword is the real one.

It stores `user -> index` (encrypted at rest with AES-GCM), accepts only
messages signed by the login server, and raises an alarm when a login uses a
honeyword. In the prototype it is a separate object with its own database file;
it can later be wrapped in a small local HTTP service.
"""
import sqlite3
import time

from . import crypto


class Honeychecker:
    def __init__(self, db_path: str, mac_key: bytes, enc_key: bytes):
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS idx (user TEXT PRIMARY KEY, blob BLOB)")
        self.mac_key, self.enc_key = mac_key, enc_key
        self.seen_nonces = set()
        self.alarms = []

    def close(self):
        self.db.close()

    def _store(self, user: str, index: int):
        blob = crypto.encrypt(self.enc_key, str(index).encode(), aad=user.encode())
        self.db.execute("INSERT OR REPLACE INTO idx VALUES (?, ?)", (user, blob))
        self.db.commit()

    def _load(self, user: str):
        row = self.db.execute("SELECT blob FROM idx WHERE user = ?", (user,)).fetchone()
        if row is None:
            return None
        return int(crypto.decrypt(self.enc_key, row[0], aad=user.encode()))

    def handle(self, message: dict) -> dict:
        """Entry point: a signed message {'op': 'set'|'check', 'user', 'index'}."""
        p = crypto.verify(self.mac_key, message, self.seen_nonces)
        if p["op"] == "set":
            self._store(p["user"], int(p["index"]))
            return {"ok": True}
        if p["op"] == "check":
            real = self._load(p["user"])
            if real is None:
                return {"ok": False, "result": "unknown-user"}
            if int(p["index"]) == real:
                return {"ok": True, "result": "real"}
            self.alarms.append(dict(user=p["user"], index=int(p["index"]), time=time.time()))
            return {"ok": True, "result": "honeyword"}
        raise ValueError(f"unknown op {p['op']}")

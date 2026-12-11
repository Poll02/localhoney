"""Cryptographic primitives (from standard libraries, nothing re-implemented).

* Argon2id for the sweetword hashes (one random salt per user).
* HMAC-SHA256 with nonce and timestamp for login server -> honeychecker messages.
* AES-256-GCM to encrypt data at rest (e.g. psi, honeychecker indices).
"""
import hmac
import json
import os
import secrets
import time
from hashlib import sha256

from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# Argon2id parameters. The defaults follow common recommendations for interactive
# logins; tests and the demo pass cheaper values to run fast.
ARGON2 = dict(time_cost=3, memory_cost=64 * 1024, parallelism=1, hash_len=32)


# --------------------------------------------------------------------------- hashing
def new_salt() -> bytes:
    return secrets.token_bytes(16)


def hash_password(password: str, salt: bytes, params: dict = None) -> bytes:
    p = dict(ARGON2, **(params or {}))
    return hash_secret_raw(password.encode("utf-8"), salt, type=Type.ID, **p)


def matching_index(password: str, salt: bytes, hashes: list, params: dict = None):
    """Index of the stored hash matching `password`, or None. All k hashes are
    always compared, so timing does not depend on the position of the match."""
    h = hash_password(password, salt, params)
    found = None
    for i, stored in enumerate(hashes):
        if hmac.compare_digest(h, stored):
            found = i
    return found


# --------------------------------------------------------------------------- signed messages
def sign(key: bytes, payload: dict) -> dict:
    """Attach nonce, timestamp and an HMAC-SHA256 tag to a JSON-serialisable payload."""
    msg = dict(payload, nonce=secrets.token_hex(16), ts=time.time())
    body = json.dumps(msg, sort_keys=True).encode()
    return dict(msg, tag=hmac.new(key, body, sha256).hexdigest())


class ReplayError(Exception):
    pass


def verify(key: bytes, message: dict, seen_nonces: set, max_age: float = 30.0) -> dict:
    """Check tag, freshness and nonce uniqueness; return the payload or raise."""
    msg = dict(message)
    tag = msg.pop("tag", None)
    if tag is None:
        raise ValueError("missing tag")
    body = json.dumps(msg, sort_keys=True).encode()
    if not hmac.compare_digest(tag, hmac.new(key, body, sha256).hexdigest()):
        raise ValueError("bad tag")
    if abs(time.time() - msg["ts"]) > max_age:
        raise ReplayError("stale message")
    if msg["nonce"] in seen_nonces:
        raise ReplayError("replayed nonce")
    seen_nonces.add(msg["nonce"])
    return {k: v for k, v in msg.items() if k not in ("nonce", "ts")}


# --------------------------------------------------------------------------- encryption at rest
def new_key() -> bytes:
    return AESGCM.generate_key(bit_length=256)


def encrypt(key: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def decrypt(key: bytes, blob: bytes, aad: bytes = b"") -> bytes:
    return AESGCM(key).decrypt(blob[:12], blob[12:], aad)

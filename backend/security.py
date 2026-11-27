"""Password hashing and JWT signing using only the Python standard library.

Keeping the crypto in the standard library means the API has no heavy or
platform-specific dependencies, which makes it reliable to install next to the
existing PyTorch/Ultralytics environment.

* Passwords are hashed with PBKDF2-HMAC-SHA256 (200k iterations, random salt).
* Tokens are signed JWTs (HS256) built and verified with ``hmac``.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any

# NOTE: override in production via the CBD_SECRET_KEY environment variable.
SECRET_KEY = os.getenv(
    "CBD_SECRET_KEY",
    "classroom-behaviour-detection-dev-secret-change-me",
)
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("CBD_ACCESS_TOKEN_MINUTES", "1440"))

_PBKDF2_ITERATIONS = 200_000
_HASH_PREFIX = "pbkdf2_sha256"


# --------------------------------------------------------------------------- #
# Password hashing
# --------------------------------------------------------------------------- #
def hash_password(password: str) -> str:
    """Return a salted, iterated hash string for ``password``."""
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    return f"{_HASH_PREFIX}${_PBKDF2_ITERATIONS}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    """Verify ``password`` against a stored hash produced by :func:`hash_password`."""
    if not stored:
        return False
    try:
        prefix, iterations, salt_hex, hash_hex = stored.split("$")
        if prefix != _HASH_PREFIX:
            return False
        derived = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(derived.hex(), hash_hex)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Minimal JWT (HS256)
# --------------------------------------------------------------------------- #
def _b64e(raw: bytes) -> bytes:
    return base64.urlsafe_b64encode(raw).rstrip(b"=")


def _b64d(raw: bytes) -> bytes:
    return base64.urlsafe_b64decode(raw + b"=" * (-len(raw) % 4))


def create_access_token(
    subject: str | int,
    role: str,
    expires_minutes: int | None = None,
) -> str:
    """Create a signed JWT for ``subject`` with the given ``role``."""
    now = int(time.time())
    expires = now + (expires_minutes or ACCESS_TOKEN_EXPIRE_MINUTES) * 60
    header = {"alg": ALGORITHM, "typ": "JWT"}
    payload: dict[str, Any] = {
        "sub": str(subject),
        "role": role,
        "iat": now,
        "exp": expires,
    }
    segments = b".".join(
        [
            _b64e(json.dumps(header, separators=(",", ":")).encode("utf-8")),
            _b64e(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
        ]
    )
    signature = hmac.new(SECRET_KEY.encode("utf-8"), segments, hashlib.sha256).digest()
    return (segments + b"." + _b64e(signature)).decode("ascii")


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Return the JWT payload if the signature and expiry are valid, else ``None``."""
    try:
        segments, signature = token.rsplit(".", 1)
        expected = hmac.new(
            SECRET_KEY.encode("utf-8"), segments.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(expected, _b64d(signature.encode("ascii"))):
            return None
        header_b64, payload_b64 = segments.split(".")
        payload = json.loads(_b64d(payload_b64.encode("ascii")))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def generate_api_key() -> str:
    """Return a URL-safe random API key (used for workstation identification)."""
    return "cls_" + secrets.token_hex(12)


def generate_reset_token() -> str:
    """Return a 6-digit numeric password reset token."""
    return f"{secrets.randbelow(900_000) + 100_000}"

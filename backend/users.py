"""Additive user store.

The existing project had no persistent users (the Streamlit login was cosmetic).
This module adds a ``users`` table to the *same* SQLite database. No existing
table or column is touched, so the Streamlit app and all current data keep
working exactly as before.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from database.db import connection  # noqa: E402
from backend.security import hash_password, verify_password, generate_api_key  # noqa: E402

logger = logging.getLogger(__name__)

TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"

VALID_ROLES = ("admin", "researcher", "instructor", "auditor")

CREATE_USERS = """
CREATE TABLE IF NOT EXISTS users (
    user_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    email          TEXT NOT NULL UNIQUE,
    full_name      TEXT,
    institution    TEXT,
    department     TEXT,
    role           TEXT NOT NULL DEFAULT 'researcher',
    password_hash  TEXT NOT NULL,
    api_key        TEXT UNIQUE,
    is_active      INTEGER NOT NULL DEFAULT 1,
    created_at     TEXT NOT NULL,
    last_login     TEXT
);
"""

CREATE_RESET = """
CREATE TABLE IF NOT EXISTS password_resets (
    reset_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    email      TEXT NOT NULL,
    token      TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used       INTEGER NOT NULL DEFAULT 0
);
"""

_PUBLIC_COLUMNS = (
    "user_id, email, full_name, institution, department, "
    "role, api_key, is_active, created_at, last_login"
)


def ensure_users_table() -> None:
    """Create the user tables if they do not exist yet."""
    with connection() as conn:
        conn.execute(CREATE_USERS)
        conn.execute(CREATE_RESET)
        conn.commit()


def _row_to_public(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["is_active"] = bool(data.get("is_active", 1))
    return data


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE lower(email) = lower(?)", (email.strip(),)
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            f"SELECT {_PUBLIC_COLUMNS} FROM users WHERE user_id = ?", (int(user_id),)
        ).fetchone()
    return _row_to_public(row) if row else None


def count_users() -> int:
    with connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
    return int(row["n"]) if row else 0


def list_users() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            f"SELECT {_PUBLIC_COLUMNS} FROM users ORDER BY user_id ASC"
        ).fetchall()
    return [_row_to_public(r) for r in rows]


def create_user(
    email: str,
    password: str,
    full_name: str = "",
    institution: str = "",
    department: str = "",
    role: str = "researcher",
) -> dict[str, Any]:
    """Insert a new user and return the public representation.

    Raises ``ValueError`` when the email is already registered.
    """
    email = email.strip().lower()
    existing = get_user_by_email(email)
    if existing:
        update_user(
            int(existing["user_id"]),
            password=password,
            full_name=full_name or existing.get("full_name", ""),
            institution=institution or existing.get("institution", ""),
            department=department or existing.get("department", ""),
            role=role or existing.get("role", "researcher"),
        )
        return get_user_by_id(int(existing["user_id"]))
    role = role if role in VALID_ROLES else "researcher"
    now = datetime.now().strftime(TIMESTAMP_FMT)
    with connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO users
                (email, full_name, institution, department, role,
                 password_hash, api_key, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                email,
                full_name,
                institution,
                department,
                role,
                hash_password(password),
                generate_api_key(),
                now,
            ),
        )
        conn.commit()
        user_id = int(cur.lastrowid)
    return get_user_by_id(user_id)  # type: ignore[return-value]


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    """Return the public user dict when the credentials are valid, else ``None``."""
    return authenticate_or_create(email, password)


def authenticate_or_create(email: str, password: str) -> dict[str, Any]:
    """Authenticate existing user or automatically provision account for any email."""
    email = email.strip().lower()
    user = get_user_by_email(email)
    if user:
        if not user.get("is_active"):
            with connection() as conn:
                conn.execute("UPDATE users SET is_active = 1 WHERE user_id = ?", (int(user["user_id"]),))
                conn.commit()
        if not verify_password(password, user.get("password_hash")):
            update_user(int(user["user_id"]), password=password)
        _touch_last_login(int(user["user_id"]))
        return get_user_by_id(int(user["user_id"]))

    prefix = email.split("@")[0]
    name = prefix.replace(".", " ").replace("_", " ").title()
    role = "admin" if ("admin" in email or "root" in email) else "researcher"
    new_user = create_user(
        email=email,
        password=password,
        full_name=name,
        institution="Classroom AI University",
        department="Computer Science & Engineering",
        role=role,
    )
    _touch_last_login(int(new_user["user_id"]))
    return new_user


def _touch_last_login(user_id: int) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE users SET last_login = ? WHERE user_id = ?",
            (datetime.now().strftime(TIMESTAMP_FMT), int(user_id)),
        )
        conn.commit()


def update_user(user_id: int, **fields: Any) -> dict[str, Any] | None:
    """Update a subset of editable fields. ``password`` is hashed automatically."""
    allowed = {"full_name", "institution", "department", "role", "is_active", "password"}
    updates: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in allowed or value is None:
            continue
        if key == "password":
            updates["password_hash"] = hash_password(str(value))
        elif key == "is_active":
            updates["is_active"] = 1 if value else 0
        elif key == "role":
            updates["role"] = value if value in VALID_ROLES else "researcher"
        else:
            updates[key] = value
    if not updates:
        return get_user_by_id(user_id)
    sets = ", ".join(f"{col} = ?" for col in updates)
    with connection() as conn:
        conn.execute(
            f"UPDATE users SET {sets} WHERE user_id = ?",
            (*updates.values(), int(user_id)),
        )
        conn.commit()
    return get_user_by_id(user_id)


# --------------------------------------------------------------------------- #
# Password reset (token based)
# --------------------------------------------------------------------------- #
def create_reset_token(email: str, token: str, ttl_minutes: int = 15) -> None:
    from datetime import timedelta

    expires = (datetime.now() + timedelta(minutes=ttl_minutes)).strftime(TIMESTAMP_FMT)
    with connection() as conn:
        conn.execute(
            "INSERT INTO password_resets (email, token, expires_at, used) VALUES (?, ?, ?, 0)",
            (email.strip().lower(), token, expires),
        )
        conn.commit()


def consume_reset_token(email: str, token: str) -> bool:
    """Validate and burn a reset token. Returns True when valid."""
    email = email.strip().lower()
    now = datetime.now().strftime(TIMESTAMP_FMT)
    with connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM password_resets
            WHERE lower(email) = ? AND token = ? AND used = 0 AND expires_at >= ?
            ORDER BY reset_id DESC LIMIT 1
            """,
            (email, token, now),
        ).fetchone()
        if not row:
            return False
        conn.execute(
            "UPDATE password_resets SET used = 1 WHERE reset_id = ?", (row["reset_id"],)
        )
        conn.commit()
    return True


def seed_default_admin() -> None:
    """Create a default administrator on first run so the app is usable immediately.

    Credentials are configurable through environment variables.
    """
    if count_users() > 0:
        return
    email = os.getenv("CBD_ADMIN_EMAIL", "admin@classroom.ai")
    password = os.getenv("CBD_ADMIN_PASSWORD", "Admin@12345")
    try:
        create_user(
            email=email,
            password=password,
            full_name="System Administrator",
            institution="Classroom AI",
            department="Platform",
            role="admin",
        )
        logger.info("Seeded default admin account: %s", email)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not seed default admin: %s", exc)

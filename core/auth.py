"""Username + password login. Passwords are stored only as bcrypt hashes."""
from __future__ import annotations

import re

import bcrypt

from core import db

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def register(username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if not USERNAME_RE.match(username):
        return False, "Username must be 3-32 letters, digits, dot, dash or underscore."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if db.query_one("SELECT id FROM users WHERE username=?", (username,)):
        return False, "That username is taken."
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    db.execute(
        "INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)",
        (username, hashed, db.now()),
    )
    return True, "Account created. You can sign in now."


def login(username: str, password: str) -> dict | None:
    user = db.query_one("SELECT * FROM users WHERE username=?", (username.strip(),))
    if not user:
        return None
    if bcrypt.checkpw(password.encode(), user["password_hash"].encode()):
        return {"id": user["id"], "username": user["username"]}
    return None

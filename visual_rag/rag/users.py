"""Examiner accounts, sign-in sessions and each user's generation history.

    python -m rag.users add <username> <password> [display name]
    python -m rag.users list
"""
import hashlib
import hmac
import secrets
import sys

import psycopg

from rag.retrieve import DSN

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    display_name  TEXT,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS user_generations (
    id          BIGSERIAL PRIMARY KEY,
    username    TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
    question_id UUID NOT NULL REFERENCES questions(question_id) ON DELETE CASCADE,
    origin      TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS user_generations_user_idx ON user_generations (username, created_at DESC);
"""

# ponytail: sessions live in server memory, so a restart signs everyone out; move to a table if that matters.
_sessions = {}


def ensure_schema():
    with psycopg.connect(DSN) as conn:
        conn.execute(SCHEMA)


def _hash(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _verify(password, stored):
    _, salt, digest = stored.split("$")
    return hmac.compare_digest(_hash(password, bytes.fromhex(salt)).split("$")[2], digest)


def add_user(username, password, display_name=None):
    with psycopg.connect(DSN) as conn:
        conn.execute("INSERT INTO users (username, display_name, password_hash) VALUES (%s, %s, %s) "
                     "ON CONFLICT (username) DO UPDATE SET display_name = EXCLUDED.display_name, "
                     "password_hash = EXCLUDED.password_hash", (username, display_name or username, _hash(password)))


def login(username, password):
    """A session token for valid credentials, else None."""
    with psycopg.connect(DSN) as conn:
        row = conn.execute("SELECT display_name, password_hash FROM users WHERE username = %s", (username,)).fetchone()
    if not row or not _verify(password, row[1]):
        return None
    token = secrets.token_urlsafe(32)
    _sessions[token] = username
    return {"token": token, "username": username, "display_name": row[0]}


def user_for(token):
    return _sessions.get(token or "")


def logout(token):
    _sessions.pop(token or "", None)


def record_generations(username, question_ids_with_origin):
    with psycopg.connect(DSN) as conn:
        for qid, origin in question_ids_with_origin:
            conn.execute("INSERT INTO user_generations (username, question_id, origin) VALUES (%s, %s, %s)",
                         (username, qid, origin))


def history(username):
    """[(question_id, origin, created_at, family, params)], newest first."""
    with psycopg.connect(DSN) as conn:
        return conn.execute(
            "SELECT g.question_id::text, g.origin, g.created_at, q.family, q.params FROM user_generations g "
            "JOIN questions q USING (question_id) WHERE g.username = %s ORDER BY g.created_at DESC",
            (username,)).fetchall()


if __name__ == "__main__":
    ensure_schema()
    if sys.argv[1:2] == ["add"] and len(sys.argv) >= 4:
        add_user(sys.argv[2], sys.argv[3], " ".join(sys.argv[4:]) or None)
        print("saved user", sys.argv[2])
    elif sys.argv[1:2] == ["list"]:
        with psycopg.connect(DSN) as conn:
            for row in conn.execute("SELECT u.username, u.display_name, count(g.id) FROM users u "
                                    "LEFT JOIN user_generations g USING (username) GROUP BY 1, 2 ORDER BY 1"):
                print(*row, sep="\t")
    else:
        print(__doc__)

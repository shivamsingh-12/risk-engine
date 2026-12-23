"""Phase 26: accounts, sessions and saved portfolios.

Passwords: scrypt (N = 2^14, r = 8, p = 1, 16-byte salt), stored as "scrypt$N$r$p$salt$hash" so the cost can rise
later without breaking old hashes; compared in constant time. Usernames are 3 to 32 of a-z 0-9 _ -; passwords 10
to 200 characters, and not one of the most common ones.

Sessions: a random 32-byte token in an HttpOnly cookie; the database keeps only its SHA-256, so reading the
sessions table does not let anyone sign in. Sessions last 30 days and end on sign-out, on deleting the account, and
when the password changes.
"""
import datetime as dt
import hashlib
import hmac
import json
import re
import secrets

from qre.web import db as dbm

SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
SESSION_DAYS = 30
USERNAME = re.compile(r"[a-z0-9_-]{3,32}")
COMMON = {"password12", "password123", "1234567890", "qwertyuiop", "12345678910", "iloveyou12", "password1234",
          "qwerty1234", "1q2w3e4r5t", "abcdefghij", "0123456789", "letmein123", "welcome123", "football12"}
MAX_PORTFOLIOS = 50


class AccountError(ValueError):
    """A request the user can fix: shown to them as it is."""


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT["n"], r=SCRYPT["r"], p=SCRYPT["p"], dklen=32)
    return f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}${salt.hex()}${h.hex()}"


def verify_password(password, stored):
    try:
        kind, n, r, p, salt, want = stored.split("$")
        if kind != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got.hex(), want)


_DUMMY = hash_password(secrets.token_hex(8))                 # so an unknown username costs as much as a wrong password


def check_credentials(username, password):
    if not isinstance(username, str) or not USERNAME.fullmatch(username):
        raise AccountError("usernames are 3 to 32 characters: lowercase letters, digits, - and _")
    if not isinstance(password, str) or not 10 <= len(password) <= 200:
        raise AccountError("passwords are 10 to 200 characters")
    if password.lower() in COMMON or len(set(password)) < 4:
        raise AccountError("that password is too easy to guess")


def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, database, clock=None):
        self.db = database
        self.clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))

    def _now(self):
        return self.clock().isoformat(timespec="milliseconds")

    # ---------------------------------------------------------------- users and sessions
    def sign_up(self, username, password):
        username = (username or "").strip().lower() if isinstance(username, str) else username
        check_credentials(username, password)
        uid = dbm.new_id()
        try:
            self.db.execute("INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
                            (uid, username, hash_password(password), self._now()))
        except dbm.IntegrityError:
            raise AccountError("that username is taken") from None
        return self.new_session(uid), {"id": uid, "username": username}

    def sign_in(self, username, password):
        username = username.strip().lower() if isinstance(username, str) else ""
        row = self.db.one("SELECT id, username, password_hash FROM users WHERE username = ?", (username,))
        ok = verify_password(password if isinstance(password, str) else "", row["password_hash"] if row else _DUMMY)
        if not (row and ok):
            raise AccountError("wrong username or password")
        return self.new_session(row["id"]), {"id": row["id"], "username": row["username"]}

    def new_session(self, user_id):
        token = secrets.token_urlsafe(32)
        t = self.clock()
        with self.db.transaction() as tx:
            tx.execute("DELETE FROM sessions WHERE user_id = ? AND expires_at < ?", (user_id, t.isoformat(timespec="milliseconds")))
            tx.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                       (_token_hash(token), user_id, t.isoformat(timespec="milliseconds"),
                        (t + dt.timedelta(days=SESSION_DAYS)).isoformat(timespec="milliseconds")))
        return token

    def user_for(self, token):
        """The signed-in user for a session token, or None."""
        if not token or not isinstance(token, str) or len(token) > 100:
            return None
        return self.db.one("SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
                           "WHERE s.token_hash = ? AND s.expires_at > ?", (_token_hash(token), self._now()))

    def sign_out(self, token):
        if token:
            self.db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    def change_password(self, user_id, old, new):
        row = self.db.one("SELECT username, password_hash FROM users WHERE id = ?", (user_id,))
        if not row or not verify_password(old, row["password_hash"]):
            raise AccountError("the current password is wrong")
        check_credentials(row["username"], new)
        with self.db.transaction() as tx:
            tx.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))
            tx.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))     # every device signs in again
        return self.new_session(user_id)

    def delete_user(self, user_id, password):
        row = self.db.one("SELECT password_hash FROM users WHERE id = ?", (user_id,))
        if not row or not verify_password(password or "", row["password_hash"]):
            raise AccountError("the password is wrong")
        self.db.execute("DELETE FROM users WHERE id = ?", (user_id,))         # sessions, portfolios, jobs cascade

    # ---------------------------------------------------------------- saved portfolios
    def save_portfolio(self, user_id, name, holdings, source, value):
        name = (name or "").strip() if isinstance(name, str) else ""
        if not 1 <= len(name) <= 60:
            raise AccountError("give the portfolio a name of 1 to 60 characters")
        t = self._now()
        body = json.dumps(holdings, separators=(",", ":"))
        with self.db.transaction() as tx:
            old = tx.one("SELECT id FROM portfolios WHERE user_id = ? AND name = ?", (user_id, name))
            if old:
                tx.execute("UPDATE portfolios SET holdings = ?, source = ?, value = ?, updated_at = ? WHERE id = ?",
                           (body, source, value, t, old["id"]))
                return old["id"]
            n = tx.one("SELECT COUNT(*) AS n FROM portfolios WHERE user_id = ?", (user_id,))["n"]
            if n >= MAX_PORTFOLIOS:
                raise AccountError(f"you can keep {MAX_PORTFOLIOS} portfolios; delete one first")
            pid = dbm.new_id()
            tx.execute("INSERT INTO portfolios (id, user_id, name, holdings, source, value, created_at, updated_at) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (pid, user_id, name, body, source, value, t, t))
            return pid

    def portfolios(self, user_id):
        rows = self.db.all("SELECT id, name, holdings, source, value, updated_at FROM portfolios WHERE user_id = ? "
                           "ORDER BY updated_at DESC", (user_id,))
        for r in rows:
            r["holdings"] = json.loads(r["holdings"])
        return rows

    def delete_portfolio(self, user_id, pid):
        if not self.db.execute("DELETE FROM portfolios WHERE id = ? AND user_id = ?", (pid, user_id)):
            raise AccountError("no such portfolio")

"""Phase 26: the database. Postgres in production, SQLite locally, the same SQL on both.

    db = Database.connect("postgresql://user:pw@host/db")     # or "sqlite:///runs/qre.db", or "sqlite://" (memory)
    db.migrate()                                               # apply migrations/NNNN_*.sql that have not run yet
    with db.transaction() as tx:
        tx.execute("INSERT INTO users (id, username) VALUES (?, ?)", (uid, name))
    row = db.one("SELECT * FROM users WHERE id = ?", (uid,))   # a dict, or None

SQL is written once with ? placeholders and portable types (TEXT, INTEGER, DOUBLE PRECISION; ids are random text and
times are ISO-8601 UTC text), so no dialect-specific SQL is needed. Migrations run in order, each in its own
transaction, and are recorded with a checksum: a migration that changed after it was applied stops the server rather
than leaving two databases with different schemas under the same version. On Postgres an advisory lock makes two
servers starting at once apply them one at a time.

Connections: SQLite opens one per thread; Postgres uses a small pool (psycopg_pool if installed, else one connection
per thread). Every statement runs inside `transaction()` or on its own with autocommit semantics.
"""
import contextlib
import datetime as dt
import hashlib
import os
import queue
import re
import secrets
import sqlite3
import threading
import time

MIGRATIONS = os.path.join(os.path.dirname(__file__), "migrations")
ADVISORY_LOCK = 72_026_001                      # any constant shared by all servers of this app


class MigrationError(RuntimeError):
    pass


class IntegrityError(Exception):
    """A unique or foreign-key constraint failed (either database)."""


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def new_id():
    return secrets.token_hex(12)


def migrations(folder=MIGRATIONS):
    """[(version, name, sql, checksum)] from NNNN_name.sql files, in version order."""
    out = []
    for f in sorted(os.listdir(folder)):
        m = re.fullmatch(r"(\d{4})_([a-z0-9_]+)\.sql", f)
        if not m:
            continue
        with open(os.path.join(folder, f), encoding="utf-8") as fh:
            sql = fh.read()
        out.append((int(m.group(1)), m.group(2), sql, hashlib.sha256(sql.encode()).hexdigest()))
    versions = [v for v, *_ in out]
    if versions != list(range(1, len(versions) + 1)):
        raise MigrationError(f"migrations must be numbered 0001, 0002, ... without gaps; found {versions}")
    return out


def _statements(sql):
    """Split a migration into statements (no semicolons inside strings in our migrations)."""
    body = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    return [s.strip() for s in body.split(";") if s.strip()]


class Database:
    def __init__(self, url, kind):
        self.url, self.kind = url, kind
        self._local = threading.local()

    @staticmethod
    def connect(url):
        if url.startswith(("postgres://", "postgresql://")):
            return PostgresDatabase(url)
        if url.startswith("sqlite://"):
            return SqliteDatabase(url)
        raise ValueError("database URL must start with postgresql:// or sqlite://")

    # ---------------------------------------------------------------- queries
    def execute(self, sql, params=()):
        with self.transaction() as tx:
            return tx.execute(sql, params)

    def one(self, sql, params=()):
        with self.transaction() as tx:
            return tx.one(sql, params)

    def all(self, sql, params=()):
        with self.transaction() as tx:
            return tx.all(sql, params)

    # ---------------------------------------------------------------- migrations
    def migrate(self, folder=MIGRATIONS):
        """Apply pending migrations; returns the versions applied now."""
        wanted = migrations(folder)
        applied_now = []
        with self._migration_lock():
            with self.transaction() as tx:
                tx.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                           "checksum TEXT NOT NULL, applied_at TEXT NOT NULL)")
            done = {r["version"]: r for r in self.all("SELECT version, name, checksum FROM schema_migrations")}
            for version, name, sql, checksum in wanted:
                if version in done:
                    if done[version]["checksum"] != checksum:
                        raise MigrationError(f"migration {version:04d}_{name} was changed after it was applied; "
                                             "add a new migration instead of editing an old one")
                    continue
                with self.transaction() as tx:
                    # check again inside the writing transaction: on SQLite nothing else serializes two processes
                    # migrating at once, and both may have read "not applied" above (a race CI caught now and then)
                    tx.execute("SELECT checksum FROM schema_migrations WHERE version = ?", (version,))
                    row = tx.cur.fetchone()
                    if row is not None:
                        if row[0] != checksum:
                            raise MigrationError(f"migration {version:04d}_{name} was changed after it was applied; "
                                                 "add a new migration instead of editing an old one")
                        continue
                    for stmt in _statements(sql):
                        tx.execute(stmt)
                    tx.execute("INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
                               (version, name, checksum, now()))
                applied_now.append(version)
            extra = sorted(set(done) - {v for v, *_ in wanted})
            if extra:
                raise MigrationError(f"the database has migrations this code does not know: {extra}; deploy newer code")
        return applied_now

    def version(self):
        r = self.one("SELECT MAX(version) AS v FROM schema_migrations")
        return (r or {}).get("v") or 0


class _Tx:
    def __init__(self, cur, placeholder):
        self.cur, self.ph = cur, placeholder

    def _sql(self, sql):
        return sql if self.ph == "?" else sql.replace("?", self.ph)

    def execute(self, sql, params=()):
        self.cur.execute(self._sql(sql), tuple(params))
        return self.cur.rowcount

    def one(self, sql, params=()):
        self.cur.execute(self._sql(sql), tuple(params))
        row = self.cur.fetchone()
        return None if row is None else dict(zip([d[0] for d in self.cur.description], row))

    def all(self, sql, params=()):
        self.cur.execute(self._sql(sql), tuple(params))
        names = [d[0] for d in self.cur.description]
        return [dict(zip(names, r)) for r in self.cur.fetchall()]


class SqliteDatabase(Database):
    def __init__(self, url):
        super().__init__(url, "sqlite")
        path = url[len("sqlite://"):].lstrip("/") if url != "sqlite://" else ""
        if url.startswith("sqlite:////"):
            path = "/" + path                                   # sqlite:////abs/path
        self.path = path or f"file:qre-{secrets.token_hex(6)}?mode=memory&cache=shared"
        self._keep = None
        if not path:                                            # an in-memory database lives while one connection does
            self._keep = sqlite3.connect(self.path, uri=True, check_same_thread=False)
        elif os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._write = threading.Lock()                          # SQLite takes one writer at a time anyway

    def _conn(self):
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, uri=self._keep is not None, timeout=30, isolation_level=None,
                                check_same_thread=False)
            c.execute("PRAGMA foreign_keys = ON")
            if self._keep is None:
                # switching to WAL needs a moment of exclusive access, and SQLite may answer "locked" at once instead
                # of waiting while another connection is mid-transaction: retry briefly (CI caught 1 run in 40)
                for attempt in range(100):
                    try:
                        c.execute("PRAGMA journal_mode = WAL")
                        break
                    except sqlite3.OperationalError as e:
                        if "locked" not in str(e) or attempt == 99:
                            raise
                        time.sleep(0.05)
            self._local.conn = c
        return c

    @contextlib.contextmanager
    def transaction(self):
        c = self._conn()
        with self._write:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield _Tx(c.cursor(), "?")
            except sqlite3.IntegrityError as e:
                c.execute("ROLLBACK")
                raise IntegrityError(str(e)) from None
            except BaseException:
                c.execute("ROLLBACK")
                raise
            else:
                c.execute("COMMIT")

    @contextlib.contextmanager
    def _migration_lock(self):
        yield                                                   # BEGIN IMMEDIATE already serializes writers


class PostgresDatabase(Database):
    def __init__(self, url, pool_size=4):
        super().__init__(url, "postgres")
        import psycopg
        self._psycopg = psycopg
        self._pool = queue.LifoQueue()
        self._size = pool_size
        self._made = 0
        self._made_lock = threading.Lock()

    def _get(self):
        try:
            c = self._pool.get_nowait()
        except queue.Empty:
            with self._made_lock:
                make = self._made < self._size
                if make:
                    self._made += 1
            c = self._psycopg.connect(self.url, connect_timeout=10) if make else self._pool.get(timeout=30)
        if c.closed or c.broken:
            c = self._psycopg.connect(self.url, connect_timeout=10)
        return c

    @contextlib.contextmanager
    def transaction(self):
        c = self._get()
        try:
            with c.transaction():
                with c.cursor() as cur:
                    yield _Tx(cur, "%s")
        except self._psycopg.errors.IntegrityError as e:
            raise IntegrityError(str(e).splitlines()[0]) from None
        finally:
            self._pool.put(c)

    @contextlib.contextmanager
    def _migration_lock(self):
        c = self._psycopg.connect(self.url, autocommit=True, connect_timeout=10)
        try:
            c.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK,))
            yield
        finally:
            c.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK,))
            c.close()

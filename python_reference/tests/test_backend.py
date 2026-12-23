"""Phase 26: database and migrations, accounts, the job store, queues and workers.

Runs on SQLite and the in-memory queue everywhere; on Postgres and Redis too when QRE_TEST_DATABASE_URL and
QRE_TEST_REDIS_URL are set (CI sets both, with service containers).
"""
import datetime as dt
import os
import secrets
import threading
import time

import pytest

from qre.web import accounts as acc
from qre.web import db as dbm
from qre.web import jobs as jb

PG = os.environ.get("QRE_TEST_DATABASE_URL")
REDIS = os.environ.get("QRE_TEST_REDIS_URL")


def _fresh_pg():
    d = dbm.Database.connect(PG)
    with d.transaction() as tx:
        for t in ("jobs", "portfolios", "sessions", "users", "schema_migrations", "extra"):
            tx.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    return d


@pytest.fixture(params=["sqlite"] + (["postgres"] if PG else []))
def db(request, tmp_path):
    d = dbm.Database.connect(f"sqlite:///{tmp_path}/qre.db") if request.param == "sqlite" else _fresh_pg()
    d.migrate()
    return d


@pytest.fixture(params=["memory"] + (["redis"] if REDIS else []))
def make_queue(request):
    made = []

    def make(lease_s=jb.LEASE_S):
        if request.param == "memory":
            q = jb.MemoryQueue(lease_s)
        else:
            q = jb.RedisQueue(REDIS, prefix=f"qre-test:{secrets.token_hex(4)}", lease_s=lease_s)
            made.append(q)
        return q
    yield make
    for q in made:
        q.r.delete(*q.k.values())


# ---------------------------------------------------------------- migrations
def test_migrations_apply_once_and_refuse_edits(db, tmp_path):
    assert db.version() == len(dbm.migrations()) and db.migrate() == []
    folder = tmp_path / "m"
    folder.mkdir()
    for v, name, sql, _ in dbm.migrations():
        (folder / f"{v:04d}_{name}.sql").write_text(sql)
    (folder / f"{len(dbm.migrations()) + 1:04d}_extra.sql").write_text("CREATE TABLE extra (id TEXT PRIMARY KEY);")
    assert db.migrate(str(folder)) == [len(dbm.migrations()) + 1]
    (folder / "0001_accounts.sql").write_text((folder / "0001_accounts.sql").read_text() + "\n-- edited")
    with pytest.raises(dbm.MigrationError, match="changed after it was applied"):
        db.migrate(str(folder))
    with pytest.raises(dbm.MigrationError, match="does not know"):
        db.migrate()                                         # the code is older than the database


def test_migration_numbering_and_failed_migration_rolls_back(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "0002_x.sql").write_text("SELECT 1;")
    with pytest.raises(dbm.MigrationError, match="without gaps"):
        dbm.migrations(str(bad))
    (bad / "0002_x.sql").unlink()
    (bad / "0001_x.sql").write_text("CREATE TABLE t1 (id TEXT); CREATE TABLE t1 (id TEXT);")   # fails half-way
    d = dbm.Database.connect(f"sqlite:///{tmp_path}/b.db")
    with pytest.raises(Exception):
        d.migrate(str(bad))
    assert d.version() == 0 and not d.all("SELECT name FROM sqlite_master WHERE name = 't1'")


def test_concurrent_migrations_apply_each_version_once(tmp_path):
    url = PG or f"sqlite:///{tmp_path}/c.db"
    if PG:
        _fresh_pg()
    applied, errors = [], []

    def go():
        try:
            applied.extend(dbm.Database.connect(url).migrate())
        except Exception as e:                               # pragma: no cover - reported below
            errors.append(e)
    ts = [threading.Thread(target=go) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors and sorted(applied) == list(range(1, len(dbm.migrations()) + 1))


# ---------------------------------------------------------------- accounts
def test_passwords_and_sessions(db):
    a = acc.Accounts(db)
    token, user = a.sign_up("Alice_1", "correct horse battery")
    assert user["username"] == "alice_1" and a.user_for(token)["id"] == user["id"]
    stored = db.one("SELECT password_hash, token_hash FROM users JOIN sessions ON sessions.user_id = users.id")
    assert stored["password_hash"].startswith("scrypt$16384$8$1$") and "correct" not in stored["password_hash"]
    assert stored["token_hash"] != token and len(stored["token_hash"]) == 64          # only the token's hash is kept
    with pytest.raises(acc.AccountError, match="taken"):
        a.sign_up("alice_1", "another good password")
    with pytest.raises(acc.AccountError, match="wrong username or password"):
        a.sign_in("alice_1", "wrong password here")
    with pytest.raises(acc.AccountError, match="wrong username or password"):
        a.sign_in("nobody", "correct horse battery")
    t2, _ = a.sign_in("ALICE_1", "correct horse battery")
    a.sign_out(token)
    assert a.user_for(token) is None and a.user_for(t2)["username"] == "alice_1"
    t3 = a.change_password(user["id"], "correct horse battery", "a newer long passphrase")
    assert a.user_for(t2) is None and a.user_for(t3)                                  # other sessions end
    for name, pw, msg in (("ab", "long enough pw", "3 to 32"), ("Bad Name", "long enough pw", "3 to 32"),
                          ("bob", "short", "10 to 200"), ("bob", "password123", "too easy"), ("bob", "aaaaaaaaaaaa", "too easy")):
        with pytest.raises(acc.AccountError, match=msg):
            a.sign_up(name, pw)


def test_sessions_expire(db):
    clock = [dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)]
    a = acc.Accounts(db, clock=lambda: clock[0])
    token, _ = a.sign_up("carol", "a fine long password")
    clock[0] += dt.timedelta(days=acc.SESSION_DAYS - 1)
    assert a.user_for(token)
    clock[0] += dt.timedelta(days=2)
    assert a.user_for(token) is None
    assert a.user_for("x" * 500) is None and a.user_for(None) is None


def test_portfolios_and_deleting_an_account(db):
    a = acc.Accounts(db)
    _, u = a.sign_up("dave", "a fine long password")
    _, v = a.sign_up("erin", "another long password")
    h = [{"ticker": "SPY", "weight": 60}, {"ticker": "IEF", "weight": 40}]
    pid = a.save_portfolio(u["id"], " 60/40 ", h, "stored", 100000)
    assert a.save_portfolio(u["id"], "60/40", h[:1], "stored", 5000) == pid          # same name: updated
    assert [p["holdings"] for p in a.portfolios(u["id"])] == [h[:1]] and a.portfolios(v["id"]) == []
    with pytest.raises(acc.AccountError, match="no such"):
        a.delete_portfolio(v["id"], pid)                                             # not erin's to delete
    with pytest.raises(acc.AccountError, match="name"):
        a.save_portfolio(u["id"], "", h, "stored", 1)
    jb.JobStore(db).submit(u["id"], "backtest", {"x": 1})
    with pytest.raises(acc.AccountError, match="password is wrong"):
        a.delete_user(u["id"], "not it at all")
    a.delete_user(u["id"], "a fine long password")
    for table in ("users", "sessions", "portfolios", "jobs"):
        n = db.one(f"SELECT COUNT(*) AS n FROM {table} WHERE {'id' if table == 'users' else 'user_id'} = ?", (u["id"],))["n"]
        assert n == 0, table


# ---------------------------------------------------------------- jobs
def _user(db, name="frank"):
    return acc.Accounts(db).sign_up(name, "a fine long password")[1]["id"]


def test_submit_is_idempotent_and_limited(db):
    s = jb.JobStore(db)
    uid = _user(db)
    j1, new1 = s.submit(uid, "backtest", {"a": 1, "b": [1, 2]})
    j2, new2 = s.submit(uid, "backtest", {"b": [1, 2], "a": 1})                     # same request, other key order
    assert new1 and not new2 and j1["id"] == j2["id"]
    assert s.submit(_user(db, "gina"), "backtest", {"a": 1, "b": [1, 2]})[1]          # per user
    s.submit(uid, "backtest", {"a": 2})
    s.submit(uid, "backtest", {"a": 3})
    with pytest.raises(jb.JobError, match="3 jobs"):
        s.submit(uid, "backtest", {"a": 4})
    assert [j["id"] for j in s.list(uid)][-1] == j1["id"] and s.get(j1["id"], "someone else") is None


def test_claims_fence_stale_workers(db):
    s = jb.JobStore(db)
    uid = _user(db)
    job, _ = s.submit(uid, "k", {})
    _, old = s.claim(job["id"])
    _, new = s.claim(job["id"])                                                       # the lease ran out: taken over
    with pytest.raises(jb.Superseded):
        s.progress(job["id"], old, 0.5)
    assert not s.finish(job["id"], old, {"stale": True})
    assert s.finish(job["id"], new, {"ok": True})
    assert s.claim(job["id"]) is None                                                 # finished: a late duplicate is skipped
    got = s.get(job["id"], uid)
    assert got["status"] == "done" and got["result"] == {"ok": True} and got["attempts"] == 2


def test_queue_semantics(make_queue):
    q = make_queue(lease_s=0.3)
    q.push("a"); q.push("b"); q.push("c", delay=0.4)
    d1 = q.pop(1.0); d2 = q.pop(1.0)
    assert [d1.job_id, d2.job_id] == ["a", "b"] and q.pop(0.1) is None
    q.ack(d1)
    time.sleep(0.5)
    q.recover()                                                                       # b's lease ran out; c is due
    got = {q.pop(1.0).job_id, q.pop(1.0).job_id}
    assert got == {"b", "c"} and q.pop(0.1) is None
    d = q.pop(0.05)
    assert d is None


def test_heartbeat_keeps_a_long_job(make_queue, db):
    q = make_queue(lease_s=0.4)
    s = jb.JobStore(db)
    uid = _user(db)
    job, _ = s.submit(uid, "slow", {})
    q.push(job["id"])
    w = jb.Workers(s, q, {"slow": lambda r, p: time.sleep(1.2) or {"ok": 1}}, pop_timeout=0.1, recover_every=0.05, heartbeat_s=0.1)
    d = q.pop(1.0)
    stop = threading.Event()

    def recovering():
        while not stop.is_set():
            q.recover(); time.sleep(0.05)
    t = threading.Thread(target=recovering); t.start()
    try:
        assert w.run_one(d) == "done"
    finally:
        stop.set(); t.join()
    assert q.pop(0.1) is None and s.get(job["id"], uid)["attempts"] == 1                # never redelivered


def test_workers_retry_then_give_up(make_queue, db):
    q = make_queue()
    s = jb.JobStore(db)
    uid = _user(db)
    calls = []

    def flaky(req, progress):
        calls.append(1)
        progress(0.5, "half")
        if req["fail_times"] >= len(calls):
            raise RuntimeError("boom")
        return {"n": len(calls)}
    w = jb.Workers(s, q, {"flaky": flaky, "bad": lambda r, p: (_ for _ in ()).throw(jb.JobError("bad input"))},
                   threads=2, pop_timeout=0.05, recover_every=0.05, backoff=lambda a: 0.05).start()
    try:
        ok, _ = s.submit(uid, "flaky", {"fail_times": 2}); q.push(ok["id"])
        user_error, _ = s.submit(uid, "bad", {}); q.push(user_error["id"])
        end = time.time() + 10
        while time.time() < end and (s.get(ok["id"], uid)["status"] != "done" or s.get(user_error["id"], uid)["status"] != "dead"):
            time.sleep(0.05)
        assert s.get(ok["id"], uid)["status"] == "done" and s.get(ok["id"], uid)["attempts"] == 3
        assert s.get(user_error["id"], uid)["attempts"] == 1 and "bad input" in s.get(user_error["id"], uid)["error"]
        calls.clear()
        dead, _ = s.submit(uid, "flaky", {"fail_times": 9}); q.push(dead["id"])
        while time.time() < end + 10 and s.get(dead["id"], uid)["status"] != "dead":
            time.sleep(0.05)
        assert s.get(dead["id"], uid)["attempts"] == jb.MAX_ATTEMPTS and len(calls) == jb.MAX_ATTEMPTS
        again, new = s.submit(uid, "flaky", {"fail_times": 9})                         # a dead job can be resubmitted
        assert new and again["id"] == dead["id"] and again["status"] == "queued"
    finally:
        w.stop()


def test_a_worker_that_dies_mid_job_loses_nothing(make_queue, db):
    q = make_queue(lease_s=0.3)
    s = jb.JobStore(db)
    uid = _user(db)
    job, _ = s.submit(uid, "k", {})
    q.push(job["id"])
    d = q.pop(1.0)
    s.claim(job["id"])                                     # ...and the worker dies here, without ack
    time.sleep(0.4)
    w = jb.Workers(s, q, {"k": lambda r, p: {"ok": True}}, pop_timeout=0.1, recover_every=0.0).start()
    try:
        end = time.time() + 5
        while time.time() < end and s.get(job["id"], uid)["status"] != "done":
            time.sleep(0.05)
    finally:
        w.stop()
    got = s.get(job["id"], uid)
    assert got["status"] == "done" and got["attempts"] == 2 and q.depth()["ready"] == 0 and d.job_id == job["id"]

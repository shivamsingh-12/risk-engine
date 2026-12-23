"""Phase 26: what the app needs beyond computing: accounts, saved portfolios, and long runs as jobs.

    backend = Backend.from_env(app)          # DATABASE_URL and REDIS_URL if set; otherwise SQLite and an in-memory queue

Local default: runs/qre.db (SQLite) and an in-memory queue, so `python -m qre.web` still needs nothing installed;
jobs that were waiting when the server stopped are queued again when it starts. The hosted demo sets DATABASE_URL
(Postgres) and REDIS_URL (Redis), so accounts survive redeploys and jobs survive restarts.

Job kinds:
    backtest   daily VaR forecasts over 2 to 10 years, tested against what happened, for the chosen methods
    analysis   the full analysis with every model (the demo's quick answer uses four for portfolios it has not seen)
"""
import logging
import os
import time

import numpy as np

from qre.risk import backtest as bt
from qre.web import accounts as acc
from qre.web import data
from qre.web import db as dbm
from qre.web import jobs as jb

log = logging.getLogger("qre.backend")
FAST_METHODS = ("historical", "parametric", "ewma", "fhs")
ALL_METHODS = FAST_METHODS + ("garch_t", "garch_evt")
JOB_TIMEOUT_S = 1800
JOB_NICE = 10


class Backend:
    def __init__(self, database, queue, app, threads=1, methods=ALL_METHODS, max_years=10, start_workers=True, demo=False):
        from qre.web.demo import RateLimiter               # here, not at import: demo imports the server
        self.db, self.queue, self.app = database, queue, app
        self.accounts = acc.Accounts(database)
        self.store = jb.JobStore(database)
        self.methods, self.max_years, self.demo = methods, max_years, demo
        self.handlers = {"backtest": self.run_backtest, "analysis": self.run_analysis}
        self.workers = jb.Workers(self.store, queue, self.handlers, threads=threads)
        self.login_ip = RateLimiter(10, 30.0)               # 10 at once, then one every 30 s per address
        self.login_name = RateLimiter(5, 60.0)              # and per username, against guessing one account
        if isinstance(queue, jb.MemoryQueue):              # a fresh in-memory queue: queue unfinished jobs again
            for jid in self.store.unfinished():
                queue.push(jid)
        if start_workers:
            self.workers.start()

    @classmethod
    def from_env(cls, app, demo=False, threads=None):
        url = os.environ.get("DATABASE_URL")
        if not url:
            folder = "/tmp/qre" if demo else os.path.join(data.REPO_ROOT, "runs")
            url = f"sqlite:///{os.path.join(folder, 'qre.db')}"
        database = dbm.Database.connect(url)
        applied = database.migrate()
        if applied:
            log.warning("applied database migrations %s", applied)
        redis_url = os.environ.get("REDIS_URL")
        queue = jb.RedisQueue(redis_url) if redis_url else jb.MemoryQueue()
        return cls(database, queue, app, threads=threads or (1 if demo else 2),
                   methods=FAST_METHODS if demo else ALL_METHODS, max_years=10, demo=demo)

    def status(self):
        return {"database": self.db.kind, "queue": "redis" if isinstance(self.queue, jb.RedisQueue) else "memory",
                "backtest_methods": list(self.methods), "max_years": self.max_years}

    def close(self):
        self.workers.stop(wait=1.0)

    # ---------------------------------------------------------------- requests
    def check(self, kind, req):
        """Validate a job request now, so mistakes are reported at once and not by a failed job."""
        if kind not in self.handlers:
            raise jb.JobError("kind must be backtest or analysis")
        if not isinstance(req, dict):
            raise jb.JobError("the request must be an object")
        tickers, weights = self.app._holdings(req)
        out = {"holdings": [{"ticker": t, "weight": round(w, 6)} for t, w in zip(tickers, weights)],
               "source": req.get("source", "yahoo"), "value": round(self.app._value(req), 2)}
        if self.demo:                                       # the demo's rules: stored prices, at most 10 holdings
            from qre.web.demo import MAX_HOLDINGS
            out["source"] = "stored"
            if len(tickers) > MAX_HOLDINGS:
                raise jb.JobError(f"the demo takes at most {MAX_HOLDINGS} holdings")
        if out["source"] not in self.app.fetchers:
            raise jb.JobError(f"unknown data source '{out['source']}'")
        if kind == "backtest":
            try:
                out["years"] = int(req.get("years", 5))
                out["confidence"] = float(req.get("confidence", 0.99))
            except (TypeError, ValueError):
                raise jb.JobError("years and confidence must be numbers") from None
            if not 2 <= out["years"] <= self.max_years:
                raise jb.JobError(f"a backtest covers 2 to {self.max_years} years")
            if out["confidence"] not in (0.95, 0.975, 0.99):
                raise jb.JobError("confidence must be 0.95, 0.975 or 0.99")
            methods = req.get("methods") or list(FAST_METHODS)
            if not isinstance(methods, list) or not methods or any(m not in self.methods for m in methods):
                raise jb.JobError(f"methods must be some of {', '.join(self.methods)}")
            out["methods"] = sorted(set(methods), key=list(ALL_METHODS).index)
        else:
            out["years"] = int(req.get("years", 3))
            out["confidence"] = [0.99, 0.975]
        return out

    # ---------------------------------------------------------------- job handlers (run by workers)
    def _prices(self, req, min_rows):
        tickers = [h["ticker"] for h in req["holdings"]]
        today = data.bundled_last_date() if req["source"] == "bundled" else self.app.clock().date()
        start, end = data.date_range(req["years"] + 1, today)          # one more year for the first window
        dates, ticks, prices, _ = self.app.cache.get(req["source"], tickers, start, end, self.app.fetchers[req["source"]])
        if list(ticks) != tickers:
            raise jb.JobError("data source returned different tickers than requested")
        dates, prices, notes = data.prepare(dates, tickers, prices, min_rows=min_rows)
        return dates, np.asarray(prices, float), notes

    def run_backtest(self, req, progress):
        try:
            dates, prices, notes = self._prices(req, min_rows=252 + 60)
        except data.DataError as e:
            raise jb.JobError(str(e)) from None
        w = np.array([h["weight"] for h in req["holdings"]])
        keep = max(0, len(dates) - (req["years"] * 252 + 251))          # the window plus the tested years
        dates, prices = dates[keep:], prices[keep:]
        methods, out = req["methods"], {"methods": {}, "notes": list(notes)}
        tested = len(dates) - 251
        if tested < 0.95 * req["years"] * 252:
            out["notes"].append(f"Only {tested / 252:.1f} of the {req['years']} years asked for have prices to test.")
        t0 = time.perf_counter()
        for k, m in enumerate(methods):
            s = bt.rolling_backtest(prices, w, 250, req["confidence"], m,
                                    progress=lambda f, k=k: progress((k + f) / len(methods), f"{m}: {f:.0%}"))
            sm = bt.summarize(s, req["confidence"])
            out["methods"][m] = {"var": s.var.tolist(), "es": s.es.tolist(), **sm.__dict__}
            if k == 0:
                out["dates"] = [dates[i] for i in s.rows]
                out["loss"] = s.loss.tolist()
            progress((k + 1) / len(methods), f"{m} done")
        out["input"] = req
        out["seconds"] = time.perf_counter() - t0
        return _finite(out)

    def run_analysis(self, req, progress):
        from qre.web.server import App                     # the plain analysis, without the demo's quick-answer limits
        progress(0.05, "running all eight models")
        try:
            return App.analyze(self.app, {**req, "models": "all"}, timeout=JOB_TIMEOUT_S, nice=JOB_NICE)
        except data.DataError as e:
            raise jb.JobError(str(e)) from None


def _finite(x):
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return _finite(float(x)) if isinstance(x, np.floating) else int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------------------------------------ HTTP routes
COOKIE = "qre_session"
PREFIXES = ("/api/me", "/api/auth/", "/api/portfolios", "/api/jobs")


def is_backend_path(path):
    return path == "/api/me" or path.startswith(PREFIXES)


def handle(backend, method, path, req, token, client):
    """One request to the account and job endpoints. Returns (status, body, cookie) where cookie is None, the new
    session token, or "" to clear it. Errors the user can fix are 400; not signed in is 401."""
    parts = path.strip("/").split("/")                       # e.g. ["api", "jobs", "<id>"]
    user = backend.accounts.user_for(token)
    if (method, path) == ("GET", "/api/me"):
        return 200, {"user": user and {"username": user["username"]}, "backend": backend.status()}, None
    if (method, path) in (("POST", "/api/auth/signup"), ("POST", "/api/auth/login")):
        backend.login_ip.take(client)
        name = req.get("username")
        backend.login_name.take(str(name).lower()[:40])
        new = path.endswith("signup")
        tok, u = (backend.accounts.sign_up if new else backend.accounts.sign_in)(name, req.get("password"))
        return 200, {"user": {"username": u["username"]}}, tok
    if (method, path) == ("POST", "/api/auth/logout"):
        backend.accounts.sign_out(token)
        return 200, {"user": None}, ""
    if user is None:
        return 401, {"error": "sign in first"}, None
    uid = user["id"]
    if (method, path) == ("POST", "/api/me/password"):
        backend.login_name.take(user["username"])
        return 200, {"user": {"username": user["username"]}}, backend.accounts.change_password(uid, req.get("old"), req.get("new"))
    if (method, path) == ("DELETE", "/api/me"):
        backend.login_name.take(user["username"])
        backend.accounts.delete_user(uid, req.get("password"))
        return 200, {"user": None, "deleted": True}, ""
    if parts[:2] == ["api", "portfolios"]:
        if method == "GET" and len(parts) == 2:
            return 200, {"portfolios": backend.accounts.portfolios(uid)}, None
        if method == "POST" and len(parts) == 2:
            tickers, weights = backend.app._holdings(req)
            raw = {h["ticker"].strip().upper(): h.get("weight") for h in req.get("holdings", []) if isinstance(h, dict)}
            holdings = [{"ticker": t, "weight": float(raw.get(t, w))} for t, w in zip(tickers, weights)]
            source = req.get("source", "yahoo")
            if source not in backend.app.fetchers:
                raise acc.AccountError(f"unknown data source '{source}'")
            pid = backend.accounts.save_portfolio(uid, req.get("name"), holdings, source, backend.app._value(req))
            return 200, {"id": pid, "portfolios": backend.accounts.portfolios(uid)}, None
        if method == "DELETE" and len(parts) == 3:
            backend.accounts.delete_portfolio(uid, parts[2])
            return 200, {"portfolios": backend.accounts.portfolios(uid)}, None
    if parts[:2] == ["api", "jobs"]:
        if method == "GET" and len(parts) == 2:
            return 200, {"jobs": backend.store.list(uid)}, None
        if method == "GET" and len(parts) == 3:
            job = backend.store.get(parts[2], uid)
            return (200, job, None) if job else (404, {"error": "no such job"}, None)
        if method == "POST" and len(parts) == 2:
            kind = req.get("kind")
            clean = backend.check(kind, req.get("request") or {})
            job, new = backend.store.submit(uid, kind, clean)
            if new:
                backend.queue.push(job["id"])
            return 200, {**job, "new": new}, None
    return 404, {"error": "not found"}, None

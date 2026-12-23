"""Phase 26: the account and job endpoints over HTTP, the way the page uses them."""
import http.cookiejar
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from qre.web import backend as bk
from qre.web import db as dbm
from qre.web import jobs as jb
from qre.web import runner, server

HOLD = [{"ticker": "AAPL", "weight": 1}, {"ticker": "XOM", "weight": 1}]


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "find_qre_run", lambda path=None: None)
    app = server.App(str(tmp_path / "cache"))
    d = dbm.Database.connect(f"sqlite:///{tmp_path}/qre.db")
    d.migrate()
    app.backend = bk.Backend(d, jb.MemoryQueue(), app, threads=1)
    app.backend.workers.pop_timeout = 0.1
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield app, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown(); httpd.server_close(); app.close()


class Browser:
    def __init__(self, base):
        self.base = base
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def call(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json", "Origin": self.base, **(headers or {})}
        req = urllib.request.Request(self.base + path, None if body is None and method == "GET" else json.dumps(body or {}).encode(),
                                     {k: v for k, v in h.items() if v is not None}, method=method)
        try:
            with self.opener.open(req, timeout=30) as r:
                return r.status, json.loads(r.read()), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read()), e.headers


def test_sign_up_save_run_a_job_and_leave(site):
    app, url = site
    b = Browser(url)
    assert b.call("GET", "/api/me")[1]["user"] is None
    assert b.call("GET", "/api/portfolios")[0] == 401
    code, body, h = b.call("POST", "/api/auth/signup", {"username": "Ana", "password": "a fine long password"})
    assert code == 200 and body["user"]["username"] == "ana"
    cookie = h["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" not in cookie       # local http
    assert b.call("GET", "/api/me")[1]["user"]["username"] == "ana"
    assert b.call("GET", "/api/status")[1]["accounts"]["database"] == "sqlite"

    code, body, _ = b.call("POST", "/api/portfolios", {"name": "Two stocks", "holdings": HOLD, "source": "bundled", "value": 50000})
    assert code == 200 and body["portfolios"][0]["holdings"] == [{"ticker": "AAPL", "weight": 1.0}, {"ticker": "XOM", "weight": 1.0}]

    req = {"holdings": HOLD, "source": "bundled", "value": 50000, "years": 2, "methods": ["historical", "ewma"]}
    code, job, _ = b.call("POST", "/api/jobs", {"kind": "backtest", "request": req})
    assert code == 200 and job["new"] and job["status"] == "queued"
    assert b.call("POST", "/api/jobs", {"kind": "backtest", "request": req})[1]["id"] == job["id"]   # the same job
    end = time.time() + 60
    while time.time() < end:
        code, got, _ = b.call("GET", f"/api/jobs/{job['id']}")
        if got["status"] in ("done", "dead"):
            break
        time.sleep(0.2)
    assert got["status"] == "done", got.get("error")
    res = got["result"]
    assert set(res["methods"]) == {"historical", "ewma"} and len(res["dates"]) == len(res["loss"]) == len(res["methods"]["ewma"]["var"])
    assert 0 < res["methods"]["historical"]["breach_rate"] < 0.1 and res["methods"]["ewma"]["traffic_light"] in ("green", "yellow", "red")
    assert [j["id"] for j in b.call("GET", "/api/jobs")[1]["jobs"]] == [job["id"]]

    for bad, msg in (({"kind": "backtest", "request": {**req, "years": 30}}, "2 to 10 years"),
                     ({"kind": "backtest", "request": {**req, "methods": ["magic"]}}, "methods must be"),
                     ({"kind": "mine", "request": req}, "kind must be")):
        code, body, _ = b.call("POST", "/api/jobs", bad)
        assert code == 400 and msg in body["error"]

    other = Browser(url)
    other.call("POST", "/api/auth/signup", {"username": "bob", "password": "another long password"})
    assert other.call("GET", f"/api/jobs/{job['id']}")[0] == 404                                  # not bob's job
    assert other.call("GET", "/api/portfolios")[1]["portfolios"] == []

    assert b.call("DELETE", "/api/me", {"password": "wrong password here"})[0] == 400
    code, body, h = b.call("DELETE", "/api/me", {"password": "a fine long password"})
    assert code == 200 and "Max-Age=0" in h["Set-Cookie"]
    assert b.call("POST", "/api/auth/login", {"username": "ana", "password": "a fine long password"})[0] == 400


def test_cross_site_requests_and_login_limits(site):
    app, url = site
    b = Browser(url)
    assert b.call("POST", "/api/auth/signup", {"username": "cy", "password": "a fine long password"},
                  headers={"Origin": "https://evil.example"})[0] == 403
    assert b.call("POST", "/api/auth/signup", {"username": "cy", "password": "a fine long password"},
                  headers={"Content-Type": "text/plain"})[0] == 403                   # what a plain HTML form can send
    b.call("POST", "/api/auth/signup", {"username": "cy", "password": "a fine long password"})
    assert b.call("POST", "/api/auth/logout")[0] == 200 and b.call("GET", "/api/me")[1]["user"] is None
    codes = [b.call("POST", "/api/auth/login", {"username": "cy", "password": f"wrong guess {i:04d}"})[0] for i in range(7)]
    first = codes.index(429)                                                          # guessing one account is slowed:
    assert 3 <= first <= 5 and set(codes[:first]) == {400} and set(codes[first:]) == {429}   # 5 tries, sign-up included
    assert b.call("DELETE", "/api/analyze", {})[0] == 405
    with urllib.request.urlopen(url + "/api/me") as r:                                 # no Origin, as from curl
        assert json.loads(r.read())["user"] is None


def test_jobs_survive_a_restart_with_an_in_memory_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "find_qre_run", lambda path=None: None)
    d = dbm.Database.connect(f"sqlite:///{tmp_path}/qre.db")
    d.migrate()
    app = server.App(str(tmp_path / "cache"))
    first = bk.Backend(d, jb.MemoryQueue(), app, start_workers=False)
    _, user = first.accounts.sign_up("dee", "a fine long password")
    job, _ = first.store.submit(user["id"], "backtest", first.check("backtest", {"holdings": HOLD, "source": "bundled", "years": 2,
                                                                                 "methods": ["historical"]}))
    # the server stops before any worker starts; a new one finds the job in the database and queues it again
    second = bk.Backend(d, jb.MemoryQueue(), app, threads=1)
    second.workers.pop_timeout = 0.1
    try:
        end = time.time() + 60
        while time.time() < end and second.store.get(job["id"], user["id"])["status"] != "done":
            time.sleep(0.2)
        assert second.store.get(job["id"], user["id"])["status"] == "done"
    finally:
        second.close()

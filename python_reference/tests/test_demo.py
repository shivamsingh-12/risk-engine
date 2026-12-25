"""Phase 23: the public demo's limits, cache, streams and HTTP behaviour (qre.web.demo)."""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from qre.web import data, demo, runner, server, streaming

SMOKE = os.path.join(data.REPO_ROOT, "deploy", "smoke.py")
HOLD = {"holdings": [{"ticker": "AAPL", "weight": 1}, {"ticker": "TLT", "weight": 1}]}


@pytest.fixture(scope="module")
def prices():
    return demo.StoredPrices()


@pytest.fixture
def python_engine(monkeypatch):
    monkeypatch.setattr(runner, "find_qre_run", lambda path=None: None)


@pytest.fixture
def app(prices, python_engine):
    a = demo.DemoApp(prices=prices, version="abc123")
    a.lines = []
    a.log = lambda **kw: a.lines.append(kw)
    yield a
    a.close()


@pytest.fixture
def url(app):
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None, headers=None):
    raw = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, raw, headers or {}), timeout=60) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


# ---------------------------------------------------------------- the parts
def test_stored_prices_slice_and_reject(prices):
    dates, ticks, p = prices(["SPY", "AAPL"], "2024-01-01", "2024-02-01")
    assert ticks == ["SPY", "AAPL"] and p.shape == (len(dates), 2)
    assert "2024-01-01" <= dates[0] and dates[-1] < "2024-02-01" and len(dates) == 21
    j = prices.table.tickers.index("SPY")
    assert p[0, 0] == prices.table.prices[prices.table.dates.index(dates[0]), j]
    with pytest.raises(data.DataError, match="ZZZZ not in the demo"):
        prices(["ZZZZ"], "2024-01-01", "2024-02-01")
    assert "PARA" in prices.table.tickers and "PARA" not in prices.tickers
    with pytest.raises(data.DataError, match="different security"):
        prices(["AAPL", "PARA"], "2024-01-01", "2024-02-01")
    for ex in demo.EXAMPLES:                                   # every example can be served
        assert all(t in prices.tickers for t, _ in ex["holdings"]), ex["name"]


def test_rate_limiter_refills_and_forgets():
    now = [0.0]
    lim = demo.RateLimiter(2, 10.0, clock=lambda: now[0], max_clients=2)
    lim.take("a")
    lim.take("a")
    with pytest.raises(demo.Rejected) as e:
        lim.take("a")
    assert e.value.code == 429 and e.value.retry_after == 11
    lim.take("b")                                              # others are not affected
    now[0] = 10.0
    lim.take("a")
    with pytest.raises(demo.Rejected):
        lim.take("a")
    lim.take("c")                                              # the table stays at two clients
    assert len(lim.state) == 2


def test_slot_runs_one_at_a_time_and_refuses_a_long_queue():
    slot = demo.Slot(waiting=1, wait_s=5)
    inside, peak, done = [0], [0], []
    release = threading.Event()

    def work():
        with slot:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
            release.wait(5)
            inside[0] -= 1
        done.append(1)
    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    while slot.inside < 2:
        time.sleep(0.001)
    with pytest.raises(demo.Rejected) as e:                    # one running, one waiting: the third is refused
        with slot:
            pass
    assert e.value.code == 503 and slot.inside == 2
    release.set()
    for t in threads:
        t.join()
    assert len(done) == 2 and peak[0] == 1 and slot.inside == 0
    with slot:                                                 # and it is usable again
        pass


def test_slot_gives_up_after_waiting():
    slot = demo.Slot(waiting=1, wait_s=0.05)
    with slot:
        with pytest.raises(demo.Rejected):
            slot.__enter__()
        assert slot.inside == 1
    assert slot.inside == 0


def test_result_cache_is_bounded_and_reads_baked_files(tmp_path):
    c = demo.ResultCache(str(tmp_path), max_bytes=10)
    for k in "abc":
        c.put(k, b"1234")
    assert c.get("a") is None and c.get("b") == b"1234" and c.bytes == 8
    c.put("d", b"1234")                                        # b was used last, so c goes
    assert c.get("c") is None and c.get("b") is not None
    c.put("huge", b"x" * 11)
    assert c.get("huge") is None and c.bytes == 8
    key = c.key("analyze", {"x": 1, "y": 2})
    assert key == c.key("analyze", {"y": 2, "x": 1}) != c.key("stress", {"x": 1, "y": 2})
    (tmp_path / f"{key}.json").write_bytes(b"baked")
    assert c.get(key) == b"baked"


# ---------------------------------------------------------------- the app
def test_only_known_fields_reach_the_engine(app):
    r = app._analysis_request({**HOLD, "source": "yahoo", "live": True, "refresh": True, "start": "1900-01-01",
                               "end": "2100-01-01", "years": "4"})
    assert set(r) == {"holdings", "source", "years", "value", "confidence", "models", "combination"}
    assert r["source"] == "stored" and r["years"] == 4
    a = app._analysis_request({"holdings": [{"ticker": "aapl ", "weight": 50}, {"ticker": "TLT", "weight": 50.0}]})
    assert a == app._analysis_request(HOLD)                    # same portfolio, same cache entry


@pytest.mark.parametrize("change, message", [
    ({"years": 6}, "2 to 5 years"), ({"years": "x"}, "whole number"), ({"value": 1e13}, "too large"),
    ({"value": None}, "must be a number"), ({"value": float("nan")}, "positive"), ({"confidence": 0.99}, "numbers"),
    ({"confidence": [0.99, 0.98, 0.97, 0.96]}, "one to three"), ({"confidence": [0.5]}, "between"),
    ({"holdings": "AAPL"}, "list of"), ({"holdings": [1]}, "list of"), ({"holdings": []}, "at least one"),
    ({"holdings": [{"ticker": "ZZZZ", "weight": 1}]}, "not in the demo"),
    ({"holdings": [{"ticker": t, "weight": 1} for t in "AAPL MSFT NVDA GOOGL AMZN META JPM XOM PG CAT JNJ".split()]},
     "at most 10"),
])
def test_demo_validation(app, change, message):
    with pytest.raises(data.DataError, match=message):
        app.analyze({**HOLD, **change})


def test_custom_portfolios_run_fast_models_once(app, monkeypatch):
    calls = []
    real = runner.run_risk
    monkeypatch.setattr(runner, "run_risk", lambda *a, **k: calls.append(k["timeout"]) or real(*a, **k))
    out = [None] * 3

    def go(i):
        out[i] = app.analyze(HOLD)
    threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == [demo.ENGINE_TIMEOUT_S]                    # three visitors asked, one calculation ran
    assert out[0] == out[1] == out[2]
    r = json.loads(out[0])
    assert len(r["risk"]["models"]) == 4 and any("four fast models" in n for n in r["data"]["notes"])
    assert r["data"]["end"] == app.prices.last_date.isoformat()


def test_engine_timeout_is_a_503(app, monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired("qre_run", 1)
    monkeypatch.setattr(runner, "run_risk", slow)
    with pytest.raises(demo.Rejected, match="too long"):
        app.analyze(HOLD)
    assert app.slot.inside == 0


def test_baked_examples_are_served_without_the_engine(prices, tmp_path, monkeypatch, python_engine):
    monkeypatch.setattr(demo, "EXAMPLES", demo.EXAMPLES[2:3])
    monkeypatch.setattr(server, "MODEL_SETS", {**server.MODEL_SETS, "all": server.MODEL_SETS["fast"]})   # faster test
    demo.DemoApp(prices=prices).bake(str(tmp_path))
    app = demo.DemoApp(str(tmp_path), prices=prices)
    monkeypatch.setattr(runner, "run_risk", None)              # calling the engine now would fail
    r = json.loads(app.analyze({"holdings": app.examples()[0]["holdings"], "value": 100000, "years": 3}))
    assert r["input"]["models"] == "all"
    monkeypatch.setattr(server.stress_app, "run_stress", None)
    s = app.stress({"holdings": [{"ticker": t, "weight": w} for t, w in zip(r["input"]["tickers"], r["input"]["weights"])],
                    "value": 100000, "shocks": [{"ticker": "SPY", "shock": -20 / 100}], "horizon_days": 10,
                    "reverse_loss": 20 / 100, "confidence": 0.99})     # exactly what the page sends when it opens
    assert json.loads(s)["scenarios"]


# ---------------------------------------------------------------- over HTTP
def test_options_use_the_vix_and_are_cached(app, monkeypatch):
    from qre.web import options_app
    req = {"holdings": [{"ticker": "SPY", "weight": 1}], "value": 50000, "extra": "ignored",
           "options": [{"underlying": "spy", "kind": "put", "strike_pct": 95, "days": 30, "contracts": 1, "junk": 1}]}
    out = json.loads(app.options(req))
    assert out["vol_factor"] == "VIX" and out["recommended"] == "fhs_full_vol"
    assert [m["key"] for m in out["methods"]][-3:] == ["hist_full_vol", "fhs_full_vol", "mc_full"]
    # Phase 41: a blank implied vol on SPY comes from the fitted surface, its level moved by the VIX
    expect = "surface (" if "SPY" in options_app.surfaces() else "VIX"
    assert out["positions"][1]["vol_source"].startswith(expect) and (expect == "VIX" or "VIX" in out["positions"][1]["vol_source"])
    calls = []
    monkeypatch.setattr(options_app, "run_options", lambda *a, **k: calls.append(1))
    assert json.loads(app.options(req)) == out and not calls               # the same request is answered from the cache
    with pytest.raises(data.DataError, match="one to eight"):
        app.options({**req, "options": [req["options"][0]] * 9})


def test_status_lists_offered_tickers_with_names(app, prices):
    st = app.status()
    symbols = [t["symbol"] for t in st["tickers"]]
    assert symbols == prices.tickers == st["demo"]["tickers"]
    assert {"symbol": "AAPL", "name": "Apple"} in st["tickers"] and all(t["name"] for t in st["tickers"])
    assert "WBD" not in symbols and "PARA" not in symbols            # one price, and another security's prices


def test_http_health_headers_and_hidden_paths(app, url):
    code, h, body = call(url + "/healthz")
    assert code == 200 and json.loads(body) == {"ok": True, "version": "abc123"}
    assert not app.lines                                       # health checks are not logged
    code, h, body = call(url + "/")
    assert "unpkg" not in body.decode() and "connect-src 'self';" in h["Content-Security-Policy"]
    assert h["X-Content-Type-Options"] == "nosniff" and h["Cache-Control"] == "no-store"
    assert "max-age" in call(url + "/vendor/react.production.min.js")[1]["Cache-Control"]
    assert call(url + "/../demo.py")[0] == 404 and call(url + "/vendor/../../demo.py")[0] == 404
    status = call(url + "/api/status")[2].decode()
    assert "qre_run\"" not in status and data.REPO_ROOT not in status


def test_http_errors_are_generic_and_logged(app, url, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret /path")
    monkeypatch.setattr(runner, "run_risk", boom)
    code, _, body = call(url + "/api/analyze", HOLD)
    assert code == 500 and b"secret" not in body
    assert any("secret /path" in line.get("error", "") for line in app.lines)
    assert call(url + "/api/analyze", b"[1]")[0] == 400 and call(url + "/api/analyze", b"{")[0] == 400
    assert call(url + "/api/nope", {})[0] == 404
    assert call(url + "/api/analyze", b" " * 100_001)[0] == 413


def test_http_rate_limit_is_per_forwarded_address(app, url):
    app.requests = demo.RateLimiter(2, 60.0)
    bad = {"holdings": []}
    a, b = {"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}, {"X-Forwarded-For": "2.2.2.2"}
    assert [call(url + "/api/analyze", bad, a)[0] for _ in range(3)] == [400, 400, 429]
    code, h, _ = call(url + "/api/analyze", bad, a)
    assert code == 429 and int(h["Retry-After"]) >= 1
    assert call(url + "/api/analyze", bad, b)[0] == 400


def test_server_drops_connections_over_the_limit(app):
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(app), max_connections=1)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        u = f"http://127.0.0.1:{httpd.server_address[1]}/healthz"
        import socket
        with socket.create_connection(httpd.server_address):       # a silent client holds the only thread
            time.sleep(0.1)
            with pytest.raises(OSError):
                urllib.request.urlopen(u, timeout=5)
        time.sleep(0.2)
        assert call(u)[0] == 200                                   # released when it leaves
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------- streams
needs_stream = pytest.mark.skipif(streaming.find_qre_stream() is None, reason="qre_stream not built")


def smoke():
    spec = importlib.util.spec_from_file_location("smoke", SMOKE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@needs_stream
def test_streams_are_private_capped_and_cleaned_up(app, url):
    sm = smoke()
    app.streams.max_streams = 2
    st = [json.loads(call(url + "/api/stream/start", HOLD)[2]) for _ in range(2)]
    assert st[0]["token"] != st[1]["token"] and "url" not in st[0]
    assert call(url + "/api/stream/start", HOLD)[0] == 503
    assert sm.first_messages(url, st[0]["path"], origin="https://evil.example")[0] == 403
    code, msgs = sm.first_messages(url, st[0]["path"], n=2)
    assert code == 101 and msgs[1]["ticks"] > 0
    end = time.monotonic() + 5
    while st[0]["token"] in app.streams.sessions and time.monotonic() < end:      # we hung up: its process is stopped
        time.sleep(0.05)
    assert list(app.streams.sessions) == [st[1]["token"]]
    call(url + "/api/stream/stop", {"token": "guess"})
    assert len(app.streams.sessions) == 1                      # someone else's stream cannot be stopped
    proc = app.streams.sessions[st[1]["token"]]["mgr"].proc
    call(url + "/api/stream/stop", {"token": st[1]["token"]})
    assert proc.poll() is not None and not app.streams.sessions
    assert call(url + "/stream/" + st[1]["token"])[0] == 400       # not a WebSocket request
    assert sm.first_messages(url, st[1]["path"])[0] == 404
    assert not any(s["token"] in json.dumps(app.lines) for s in st)


@needs_stream
def test_unused_streams_are_stopped(app):
    app.streams.connect_s = 0.2
    app.stream_start(HOLD)
    assert len(app.streams.sessions) == 1
    end = time.monotonic() + 5
    while app.streams.sessions and time.monotonic() < end:
        time.sleep(0.05)
    assert not app.streams.sessions


@pytest.mark.skipif(runner.find_qre_run() is None or streaming.find_qre_stream() is None, reason="C++ apps not built")
def test_smoke_script_passes_against_a_real_server_that_stops_on_sigterm(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "EXAMPLES", demo.EXAMPLES[2:3])
    demo.DemoApp().bake(str(tmp_path))
    boot = "from qre.web import demo, server; demo.EXAMPLES = demo.EXAMPLES[2:3]; server.serve(port=0, demo=True)"
    env = {**os.environ, "QRE_BAKED": str(tmp_path), "RENDER_GIT_COMMIT": "feedbeef",
           "PYTHONPATH": os.path.join(data.REPO_ROOT, "python_reference")}
    p = subprocess.Popen([sys.executable, "-c", boot], env=env, stdout=subprocess.PIPE, text=True)
    try:
        url = p.stdout.readline().split(" at ")[1].split()[0]
        threading.Thread(target=p.stdout.read, daemon=True).start()
        r = subprocess.run([sys.executable, SMOKE, url, "--version", "feedbeef"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run([sys.executable, SMOKE, url, "--version", "other", "--wait", "1"], capture_output=True, text=True)
        assert r.returncode == 1 and "expected other" in r.stdout
        p.terminate()
        assert p.wait(timeout=10) == 0
    finally:
        p.kill()


def test_deploy_files_agree_with_the_code():
    root = data.REPO_ROOT
    with open(os.path.join(root, "Dockerfile")) as fh:
        docker = fh.read()
    with open(os.path.join(root, "render.yaml")) as fh:
        render = fh.read()
    assert "healthCheckPath: /healthz" in render and "autoDeployTrigger: checksPass" in render
    assert "QRE_BAKED" in docker and "USER 10001" in docker and "--demo" in docker
    assert os.path.relpath(data.LONG_HISTORY, root) in docker.replace("COPY ", "") and np.__version__
    for path in render.split("paths:")[1].split():
        if path != "-":
            assert os.path.exists(os.path.join(root, path.replace("/**", ""))), path


def test_any_amount_shares_the_baked_example_and_is_scaled(prices, tmp_path, monkeypatch, python_engine):
    """Phase 28: the guided flow asks for the visitor's own amount; the stored example (computed for $100,000) is
    still used, with only the money fields scaled."""
    monkeypatch.setattr(demo, "EXAMPLES", demo.EXAMPLES[2:3])
    monkeypatch.setattr(server, "MODEL_SETS", {**server.MODEL_SETS, "all": server.MODEL_SETS["fast"]})
    demo.DemoApp(prices=prices).bake(str(tmp_path))
    app = demo.DemoApp(str(tmp_path), prices=prices)
    monkeypatch.setattr(runner, "run_risk", None)              # calling the engine now would fail
    h = app.examples()[0]["holdings"]
    base = json.loads(app.analyze({"holdings": h, "value": 100000, "confidence": list(demo.CONFIDENCE)}))
    small = app.analyze({"holdings": h, "value": 2500, "confidence": [0.99, 0.975, 0.95]})
    small = small if isinstance(small, dict) else json.loads(small)
    assert small["input"]["value"] == 2500 and base["input"]["value"] == 100000
    assert small["risk"] == base["risk"] and small["analytics"] == base["analytics"]
    assert small["latest"]["pnl"] == pytest.approx(base["latest"]["pnl"] * 0.025)


def test_stored_answers_do_not_use_up_the_rate_limit(prices, tmp_path, monkeypatch, python_engine):
    """Phase 29: the limit protects the CPU, so a request answered from stored results gives its token back."""
    monkeypatch.setattr(demo, "EXAMPLES", demo.EXAMPLES[2:3])
    monkeypatch.setattr(server, "MODEL_SETS", {**server.MODEL_SETS, "all": server.MODEL_SETS["fast"]})
    demo.DemoApp(prices=prices).bake(str(tmp_path))
    app = demo.DemoApp(str(tmp_path), prices=prices)
    app.requests = demo.RateLimiter(3, 3600.0)
    req = {"holdings": app.examples()[0]["holdings"]}
    for _ in range(10):                                         # far more than the burst of 3: all stored, all fine
        app.admit("/api/analyze", {}, "1.2.3.4")
        app.analyze(req)
    for years in (2, 4, 5):                                     # computed answers (each one new) still count
        app.admit("/api/analyze", {}, "1.2.3.4")
        app.analyze({**req, "years": years, "models": "fast"})
    with pytest.raises(demo.Rejected) as e:
        app.admit("/api/analyze", {}, "1.2.3.4")
    assert e.value.code == 429

"""Phase 15: the app's HTTP server (standard library only).

    GET  /                 the React front end (static/)
    GET  /api/status       which engine will run, whether yfinance is installed
    GET  /api/examples     preset portfolios
    GET  /api/scoreboard   the live track record and the 20-year replay (Phase 33)
    POST /api/analyze      {holdings: [{ticker, weight}], years, value, confidence, models, combination, source,
                            refresh, live}
                           -> data notes, engine report (next-day VaR/ES, backtests, forecast series), analytics and
                              the latest day's move
    POST /api/stress       {holdings, value, source, shocks: [{ticker, shock}], horizon_days, confidence,
                            reverse_loss, refresh} -> historical scenarios, hypothetical shock, reverse stress test
    POST /api/optimize     {holdings, source, years, method, min_weight, max_weight, gamma}
                           -> suggested weights and current vs suggested volatility, VaR and risk shares (Phase 21)
    POST /api/stream/start {holdings, value, source, mode: simulated|live, rate, speed} -> starts qre_stream and
                           returns its WebSocket URL (Phase 22);  POST /api/stream/stop  stops it

Weights are relative and scaled to sum to 100%; negative weights are short positions (Phase 21).

Binds to 127.0.0.1 by default: this is a local tool. Analyses run one at a time (the C++ engine already uses every
core). The public demo (Phase 23, qre.web.demo) serves the same routes with limits, and adds GET /stream/<token>, a
WebSocket passed through to that visitor's qre_stream. GET /healthz answers {"ok": true} in both.
"""
import base64
import contextlib
import json
import math
import mimetypes
import os
import signal
import threading
import datetime as dt
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from qre.web import analytics, data, runner, tickers
from qre.web import backend as backend_mod
from qre.web import optimize as optimize_app
from qre.web import liquidity_app
from qre.web import options_app
from qre.web import streaming
from qre.web import stress as stress_app

STATIC = os.path.join(os.path.dirname(__file__), "static")


def ocr_installed():
    """Phase 30: the screenshot reader is downloaded by tools/fetch_ocr.py (the Docker build runs it)."""
    return os.path.isfile(os.path.join(STATIC, "vendor", "ocr", "tesseract.min.js"))
EXAMPLES = [
    {"name": "Bundled six stocks (offline)", "source": "bundled",
     "holdings": [{"ticker": t, "weight": 1} for t in ("AAPL", "CAT", "JNJ", "JPM", "PG", "XOM")]},
    {"name": "Big tech", "source": "yahoo",
     "holdings": [{"ticker": t, "weight": 1} for t in ("AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META")]},
    {"name": "60/40 stocks and bonds", "source": "yahoo",
     "holdings": [{"ticker": "SPY", "weight": 60}, {"ticker": "AGG", "weight": 40}]},
    {"name": "Defensive consumer", "source": "yahoo",
     "holdings": [{"ticker": t, "weight": 1} for t in ("PG", "KO", "PEP", "WMT", "JNJ")]},
    {"name": "All-in on one stock", "source": "yahoo", "holdings": [{"ticker": "TSLA", "weight": 1}]},
]
MAX_GROSS = 5.0                    # longs plus shorts, as a multiple of capital
MAX_QUOTES = 100                   # Phase 30: an imported portfolio can be larger than what is analyzed
MODEL_SETS = {"all": runner.ALL_MODELS, "fast": runner.FAST_MODELS}


def _clean_json(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean_json(v) for v in x]
    return x


class App:
    public = False                 # True for the internet-facing demo: hides internal errors, logs requests
    engine_timeout = None
    backend = None                 # Phase 26: accounts and jobs (qre.web.backend), set by serve()

    def __init__(self, cache_dir, fetchers=None, qre_run=None, quotes=None, clock=None, qre_stream=None):
        self.cache = data.PriceCache(cache_dir) if cache_dir else None      # the demo brings its own
        self.fetchers = fetchers or {"yahoo": data.yfinance_fetcher, "bundled": data.bundled_fetcher}
        self.stress_fetchers = {"bundled": data.long_history_fetcher}
        if "yahoo" in self.fetchers:
            self.stress_fetchers["yahoo"] = self.fetchers["yahoo"]
        if fetchers and "stored" in fetchers:                  # tests plug in their own long history
            self.stress_fetchers["bundled"] = fetchers["stored"]
        self.quotes = quotes or data.yfinance_quotes          # live intraday quotes (Yahoo only)
        self.clock = clock or data.new_york_now
        self.qre_run = qre_run
        self.lock = threading.Lock()
        self.streams = streaming.StreamManager(qre_stream, quotes=self.quotes)

    def status(self):
        try:
            import yfinance  # noqa: F401
            yf = True
        except ImportError:
            yf = False
        exe = runner.find_qre_run(self.qre_run)
        known = [t for t in tickers.NAMES if t != "PARA"]           # suggestions; Yahoo takes any other ticker
        return {"engine": "C++ (qre_run)" if exe else "Python reference", "qre_run": exe, "yfinance": yf,
                "default_models": "all" if exe else "fast", "stream": self._stream_status(),
                "tickers": tickers.listing(sorted(known)), "accounts": self.backend.status() if self.backend else None,
                "ocr": ocr_installed()}

    def _stream_status(self):
        return self.streams.status()

    def examples(self):
        return EXAMPLES

    def stream_stop(self, req):
        return self.streams.stop()

    def close(self):
        self.streams.stop()
        if self.backend:
            self.backend.close()

    def admit(self, path, headers, peer):          # the demo limits requests here
        pass

    def log(self, **fields):                       # quiet locally; the demo writes one JSON line per request
        pass

    @staticmethod
    def _holdings(req):
        holdings = req.get("holdings") or []
        tickers = data.normalize_tickers([h.get("ticker", "") for h in holdings])
        try:
            raw_w = [float(h.get("weight", 0)) for h in holdings if str(h.get("ticker", "")).strip()]
        except (TypeError, ValueError):
            raise data.DataError("weights must be numbers") from None
        if any(not math.isfinite(x) for x in raw_w) or sum(raw_w) <= 0:
            raise data.DataError("weights must be numbers with a positive sum (negative weights are short positions)")
        total = sum(raw_w)
        w = [x / total for x in raw_w]
        if sum(abs(x) for x in w) > MAX_GROSS:
            raise data.DataError(f"gross exposure (longs plus shorts) is {sum(abs(x) for x in w):.0%} of capital; "
                                 f"the limit is {MAX_GROSS:.0%}")
        return tickers, w

    def latest_prices(self, req):
        """Phase 30: the latest close of each ticker, so an imported share count can be turned into an amount.
        Tickers without prices are listed under "missing" instead of failing the whole request."""
        raw = req.get("tickers")
        if not isinstance(raw, list) or not raw:
            raise data.DataError("send a list of tickers")
        if len(raw) > MAX_QUOTES:
            raise data.DataError(f"at most {MAX_QUOTES} tickers")
        seen, tickers = set(), []
        for t in raw:                                  # duplicates are fine here; invalid symbols are reported as missing
            t = str(t).strip().upper()
            if t and t not in seen:
                seen.add(t)
                tickers.append(t)
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        fetcher = self.fetchers[source]
        today = dt.date.today()
        start, end = (today - dt.timedelta(days=21)).isoformat(), (today + dt.timedelta(days=1)).isoformat()
        valid = [t for t in tickers if data.TICKER_RE.match(t)]
        found = {}

        def take(ts):
            dates, ticks, prices = fetcher(ts, start, end)
            prices = np.asarray(prices, dtype=float)
            for j, t in enumerate(ticks):
                col = prices[:, j] if prices.ndim == 2 and len(prices) else np.array([])
                ok = np.flatnonzero(np.isfinite(col) & (col > 0))
                if len(ok):
                    found[t] = {"price": float(col[ok[-1]]), "date": dates[ok[-1]]}
        if valid:
            try:
                take(valid)
            except data.DataError:
                for t in valid:                        # one by one, to tell which ones have no prices
                    try:
                        take([t])
                    except data.DataError:
                        pass
        return {"prices": found, "missing": [t for t in tickers if t not in found], "source": source}

    def _factors(self, dates):
        """Phase 34: the factor returns for these dates, from the stored ETF prices; None if they are not stored."""
        from qre.web import factors
        try:
            d, n, v = factors.factor_returns(start=dates[0], end=dates[-1])
        except Exception:                                     # noqa: BLE001 - no stored file, or an ETF missing
            return None
        return (d, n, v) if len(d) >= 60 else None

    def scoreboard(self):
        """Phase 33: the live track record (data/ledger/forecasts.csv, checked link by link) and the 20-year replay."""
        from qre.web import ledger
        stamp = tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (ledger.LEDGER, ledger.REPLAY))
        cached = getattr(self, "_scoreboard", None)
        if cached is None or cached[0] != stamp:
            cached = self._scoreboard = (stamp, _clean_json(ledger.summary()))
        return cached[1]

    def scenarios(self, req):
        """Phase 31: the daily returns behind a portfolio, for the scenario engine that runs in the browser
        (static/engine.js). Weights are not needed: the sliders change them on the visitor's device. The returns are
        float32, little-endian, row-major (days x holdings), base64: half the size of float64 and still far below the
        precision of a price."""
        tickers = data.normalize_tickers([h.get("ticker", "") for h in (req.get("holdings") or [])])
        if not tickers:
            raise data.DataError("add at least one holding")
        years = int(req.get("years", 3))
        if not 2 <= years <= 15:
            raise data.DataError("history must be between 2 and 15 years")
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        today = data.bundled_last_date() if source == "bundled" else self.clock().date()
        start, end = data.date_range(years, today)
        dates, ticks, prices, cached = self.cache.get(source, tickers, start, end, self.fetchers[source])
        if list(ticks) != tickers:
            raise data.DataError("data source returned different tickers than requested")
        dates, prices, notes = data.prepare(dates, tickers, prices, min_rows=250 + 100 + 30)
        p = np.asarray(prices, dtype=float)
        r = (p[1:] / p[:-1] - 1.0).astype("<f4")
        return {"tickers": tickers, "dates": list(dates[1:]), "rows": int(r.shape[0]), "cols": int(r.shape[1]),
                "returns": base64.b64encode(r.tobytes()).decode("ascii"), "encoding": "float32-le-rowmajor-base64",
                "source": source, "cached": cached, "notes": notes}

    def _long_value(self, source, tickers, weights, dates, years, long_years=15):
        """Phase 37: the portfolio over the longest history the app allows (15 years, or since the youngest holding
        started), for the holding-period figures (Experiment 42: 3 years hold too few separate years). A bonus: on
        any failure the analysis window is used instead."""
        if years >= long_years:
            return None
        try:
            end = dt.date.fromisoformat(dates[-1])
            start, stop = data.date_range(long_years, end)
            d, ticks, p, _ = self.cache.get(source, tickers, start, stop, self.fetchers[source])
            if list(ticks) != tickers:
                return None
            d, p, _ = data.prepare(d, tickers, p, min_rows=len(dates))
            return analytics.long_value(d, p, weights)
        except Exception:                               # noqa: BLE001 - only an extra; never fail the analysis
            return None

    @staticmethod
    def _value(req):
        value = float(req.get("value", 100000))
        if not (math.isfinite(value) and value > 0):
            raise data.DataError("portfolio value must be positive")
        return value

    def analyze(self, req, timeout=None, nice=0):
        tickers, weights = self._holdings(req)
        years = int(req.get("years", 3))
        if not 2 <= years <= 15:
            raise data.DataError("history must be between 2 and 15 years")
        value = self._value(req)
        conf = [float(c) for c in req.get("confidence", [0.99, 0.975])]
        if not conf or any(not 0.9 <= c < 1.0 for c in conf) or len(set(conf)) != len(conf):
            raise data.DataError("confidence levels must be distinct and between 0.90 and 0.999")
        combination = req.get("combination", "equal")
        if combination not in ("equal", "select", "exp"):
            raise data.DataError("combination must be equal, select or exp")
        mset = req.get("models") or self.status()["default_models"]
        if mset not in MODEL_SETS:
            raise data.DataError("models must be 'all' or 'fast'")
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        live = bool(req.get("live", False))
        if live and source == "bundled":
            raise data.DataError("live mode needs Yahoo Finance as the data source (the bundled file ends in 2023)")
        refresh = bool(req.get("refresh", False)) or live

        t0 = time.perf_counter()
        start, end = req.get("start"), req.get("end")
        now = self.clock()
        if not (start and end):
            today = data.bundled_last_date() if source == "bundled" else now.date()   # the bundled file ends in 2023
            start, end = data.date_range(years, today)
        dates, ticks, prices, cached = self.cache.get(source, tickers, start, end, self.fetchers[source],
                                                      refresh=refresh)
        if list(ticks) != tickers:
            raise data.DataError("data source returned different tickers than requested")
        live_info = None
        if live:
            is_open = data.market_open(now)
            live_info = {"market_open": is_open, "checked": now.strftime("%Y-%m-%d %H:%M:%S"), "action": "none",
                         "asof": None}
            if is_open:
                try:
                    q = self.quotes(tickers)
                except Exception as e:                  # quotes are a bonus: keep the daily data if they fail
                    live_info["error"] = f"{type(e).__name__}: {e}"
                else:
                    dates, prices, info = data.apply_live(dates, tickers, prices, q, now.date())
                    live_info.update(info)
        dates, prices, notes = data.prepare(dates, tickers, prices, min_rows=250 + 100 + 30)
        if live_info is not None:
            live_info["provisional"] = bool(live_info["market_open"] and dates[-1] == now.date().isoformat())
        t1 = time.perf_counter()
        # interactive runs take turns (the engine uses every core); a job runs beside them at a lower priority
        with (contextlib.nullcontext() if nice else self.lock):
            risk = runner.run_risk(dates, tickers, prices, weights, conf, MODEL_SETS[mset], combination,
                                   qre_run=self.qre_run, timeout=timeout or self.engine_timeout, nice=nice,
                                   factors=self._factors(dates))
        t2 = time.perf_counter()
        stats = analytics.analyze(dates, tickers, prices, weights,
                                  long=self._long_value(source, tickers, weights, dates, years))
        p_arr = np.asarray(prices, float)
        liquidity = liquidity_app.for_portfolio(tickers, weights, value, p_arr[1:] / p_arr[:-1] - 1.0)
        t3 = time.perf_counter()
        last = np.asarray(prices[-1]) / np.asarray(prices[-2]) - 1.0
        latest = {"date": dates[-1], "previous": dates[-2], "return": float(np.dot(weights, last)),
                  "pnl": float(np.dot(weights, last)) * value,
                  "holdings": [{"ticker": t, "return": float(x)} for t, x in zip(tickers, last)]}
        return _clean_json({
            "input": {"tickers": tickers, "weights": weights, "value": value, "confidence": conf,
                      "combination": combination, "models": mset, "source": source, "years": years, "live": live},
            "data": {"start": dates[0], "end": dates[-1], "rows": len(dates), "cached": cached, "notes": notes},
            "latest": latest, "live": live_info,
            "risk": risk, "analytics": stats, "liquidity": liquidity,
            "timing_s": {"data": t1 - t0, "engine": t2 - t1, "analytics": t3 - t2},
        })


    def optimize(self, req):
        tickers, weights = self._holdings(req)
        years = int(req.get("years", 3))
        if not 2 <= years <= 15:
            raise data.DataError("history must be between 2 and 15 years")
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        try:
            min_w = float(req.get("min_weight", 0.0))
            max_w = float(req.get("max_weight", 1.0))
            gamma = float(req.get("gamma", 5.0))
        except (TypeError, ValueError):
            raise data.DataError("weight limits and risk aversion must be numbers") from None
        if not gamma > 0:
            raise data.DataError("risk aversion must be positive")
        start, end = req.get("start"), req.get("end")
        if not (start and end):
            today = data.bundled_last_date() if source == "bundled" else self.clock().date()
            start, end = data.date_range(years, today)
        dates, ticks, prices, cached = self.cache.get(source, tickers, start, end, self.fetchers[source])
        if list(ticks) != tickers:
            raise data.DataError("data source returned different tickers than requested")
        dates, prices, notes = data.prepare(dates, tickers, prices, min_rows=120)
        p = np.asarray(prices, dtype=float)
        rets = p[1:] / p[:-1] - 1.0
        try:
            out = optimize_app.suggest(rets, weights, req.get("method", "min_variance"), min_w, max_w, gamma)
        except ValueError as e:
            raise data.DataError(str(e)) from None
        out["tickers"] = tickers
        out["data"] = {"start": dates[0], "end": dates[-1], "notes": notes, "cached": cached}
        return _clean_json(out)

    def stream_start(self, req):
        tickers, weights = self._holdings(req)
        value = self._value(req)
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        mode = req.get("mode", "simulated")
        if mode == "live" and source != "yahoo":
            raise data.DataError("live quotes need Yahoo Finance as the data source")
        today = data.bundled_last_date() if source == "bundled" else self.clock().date()
        start, end = data.date_range(2, today)
        dates, ticks, prices, _ = self.cache.get(source, tickers, start, end, self.fetchers[source])
        if list(ticks) != tickers:
            raise data.DataError("data source returned different tickers than requested")
        dates, prices, _ = data.prepare(dates, tickers, prices, min_rows=251)
        try:
            rate, speed = float(req.get("rate", 1000)), float(req.get("speed", 0.02))
        except (TypeError, ValueError):
            raise data.DataError("rate and speed must be numbers") from None
        return _clean_json(self.streams.start(dates, tickers, prices, weights, value, mode, rate, speed))

    def options(self, req):
        """Phase 25: the holdings as shares, plus options on them (qre.web.options_app)."""
        tickers, weights = self._holdings(req)
        value = self._value(req)
        try:
            rows = options_app.parse_options(req.get("options"), tickers)
            confidence = float(req.get("confidence", 0.99))
        except (TypeError, ValueError) as e:
            raise data.DataError(str(e)) from None
        if confidence not in (0.95, 0.975, 0.99):
            raise data.DataError("confidence must be 0.95, 0.975 or 0.99")
        years = int(req.get("years", 3))
        if not 2 <= years <= 15:
            raise data.DataError("history must be between 2 and 15 years")
        source = req.get("source", "yahoo")
        if source not in self.fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        today = data.bundled_last_date() if source == "bundled" else self.clock().date()
        start, end = data.date_range(years, today)
        t0 = time.perf_counter()
        dates, ticks, prices, cached = self.cache.get(source, tickers, start, end, self.fetchers[source])
        if list(ticks) != tickers:
            raise data.DataError("data source returned different tickers than requested")
        dates, prices, notes = data.prepare(dates, tickers, prices, min_rows=options_app.WINDOW + 2)
        vix = None
        try:                                    # the volatility factor, where the source has the VIX
            vd, _, vp, _ = self.cache.get(source, ["^VIX"], start, end, self.fetchers[source])
            by_date = {d: float(x) for d, x in zip(vd, np.asarray(vp, float)[:, 0])}
            vix = np.array([by_date.get(d, np.nan) for d in dates])
        except (data.DataError, KeyError, ValueError, IndexError):
            vix = None
        try:
            out = options_app.run_options(dates, tickers, prices, weights, value, rows, vix)
        except ValueError as e:
            raise data.DataError(str(e)) from None
        out["notes"] = notes + out["notes"]
        out["data"] = {"start": dates[0], "end": dates[-1], "cached": cached}
        out["timing_s"] = time.perf_counter() - t0
        out["input"] = {"tickers": tickers, "weights": weights, "value": value, "source": source}
        return _clean_json(out)

    def stress(self, req):
        tickers, weights = self._holdings(req)
        value = self._value(req)
        source = req.get("source", "yahoo")
        if source not in self.stress_fetchers:
            raise data.DataError(f"unknown data source '{source}'")
        shocks = []
        for sh in req.get("shocks") or []:
            t = data.normalize_tickers([sh.get("ticker", "")])[0]
            try:
                x = float(sh.get("shock"))
            except (TypeError, ValueError):
                raise data.DataError(f"the shock for {t} must be a number") from None
            if not (math.isfinite(x) and -1.0 < x <= 5.0):
                raise data.DataError(f"the shock for {t} must be a return between -100% and +500%")
            if t in [s for s, _ in shocks]:
                raise data.DataError(f"{t} is shocked twice")
            shocks.append((t, x))
        horizon = float(req.get("horizon_days", 10))
        if not 1 <= horizon <= 250:
            raise data.DataError("the shock horizon must be between 1 and 250 days")
        confidence = float(req.get("confidence", 0.99))
        if not 0.9 <= confidence < 1.0:
            raise data.DataError("confidence must be between 0.90 and 0.999")
        reverse = float(req.get("reverse_loss", 0.2))
        if not 0 < reverse < 1:
            raise data.DataError("the reverse stress loss must be between 0% and 100%")
        universe = list(tickers)
        for t in [stress_app.PROXY] + [t for t, _ in shocks]:
            if t not in universe:
                universe.append(t)
        if len(universe) > data.MAX_TICKERS + 5:
            raise data.DataError("too many tickers")
        today = self.clock().date() if source == "yahoo" else None
        end = (today + dt.timedelta(days=1)).isoformat() if today else "9999-12-31"
        t0 = time.perf_counter()
        dates, ticks, prices, cached = self.cache.get(source, universe, data.STRESS_START, end,
                                                      self.stress_fetchers[source], refresh=bool(req.get("refresh")))
        if list(ticks) != universe:
            raise data.DataError("data source returned different tickers than requested")
        prices = np.asarray(prices, dtype=float)
        empty = [t for j, t in enumerate(universe) if not np.isfinite(prices[:, j]).any()]
        if empty:
            raise data.DataError(f"no prices found for {', '.join(empty)}; check the symbol")
        try:
            out = stress_app.run_stress(dates, universe, prices, weights, value, shocks, horizon, confidence, reverse)
        except ValueError as e:
            raise data.DataError(str(e)) from None
        out["timing_s"] = time.perf_counter() - t0
        out["cached"] = cached
        out["input"] = {"tickers": tickers, "weights": weights, "value": value, "source": source}
        return _clean_json(out)


#'wasm-unsafe-eval' lets the screenshot reader (Phase 30) compile its WebAssembly; it does not allow eval() of scripts
CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'{ws}; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def make_handler(app):
    # locally the page talks to qre_stream directly on its own localhost port; the demo's stream is same-origin
    headers = {"X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin", "X-Frame-Options": "DENY",
               "Content-Security-Policy": CSP.format(ws="" if app.public else " ws://127.0.0.1:*")}
    routes = {"/api/analyze": app.analyze, "/api/stress": app.stress, "/api/optimize": app.optimize, "/api/options": app.options,
              "/api/quotes": app.latest_prices,
              "/api/scenarios": app.scenarios,
              "/api/stream/start": app.stream_start, "/api/stream/stop": app.stream_stop}

    class Handler(BaseHTTPRequestHandler):
        server_version = "qre-web/1.0"
        sys_version = ""
        timeout = 30                           # seconds to wait for a slow or silent client

        def log_message(self, fmt, *args):     # quiet; errors are returned to the browser
            pass

        def _send(self, code, body, ctype="application/json", extra=None):
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.code = code
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in {"Cache-Control": "no-store", **headers, **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def _logged(self, serve):
            t0 = time.perf_counter()
            self.code = 0
            path = self.path.split("?", 1)[0]
            try:
                serve(path)
            except (ConnectionError, TimeoutError):
                self.code = self.code or 499                    # the visitor went away
            finally:
                if path != "/healthz":
                    shown = "/stream/…" if path.startswith("/stream/") else path[:80]     # tokens stay out of logs
                    app.log(method=self.command, path=shown, status=self.code,
                            ms=round(1000 * (time.perf_counter() - t0), 1))

        def do_GET(self):
            self._logged(self._get)

        do_HEAD = do_GET

        def do_POST(self):
            self._logged(self._post)

        do_DELETE = do_POST

        def _get(self, path):
            if path == "/healthz":
                return self._send(200, {"ok": True, "version": getattr(app, "version", "local")})
            if path == "/api/status":
                return self._send(200, app.status())
            if path == "/api/examples":
                return self._send(200, app.examples())
            if path == "/api/scoreboard":
                return self._send(200, app.scoreboard())
            if backend_mod.is_backend_path(path):
                return self._backend(path, {})
            if app.public and path.startswith("/stream/"):
                return self._stream(path[len("/stream/"):])
            name = "index.html" if path in ("/", "") else path.lstrip("/")
            full = os.path.normpath(os.path.join(STATIC, name))
            if not full.startswith(STATIC + os.sep) or not os.path.isfile(full):
                return self._send(404, {"error": "not found"})
            with open(full, "rb") as fh:
                body = fh.read()
            cache = {"Cache-Control": "public, max-age=604800"} if name.startswith("vendor/") else None
            self._send(200, body, mimetypes.guess_type(full)[0] or "application/octet-stream", cache)

        def _stream(self, token):
            from qre.web import demo
            if (self.headers.get("Upgrade") or "").lower() != "websocket":
                return self._send(400, {"error": "this address is a WebSocket"})
            if not demo.same_origin(self.headers):
                return self._send(403, {"error": "origin not allowed"})
            port = app.streams.connect(token)
            if port is None:
                return self._send(404, {"error": "no such stream"})
            self.close_connection = True
            self.code = 101
            try:
                demo.relay_websocket(self.connection, self.headers, port, app.streams.life_s + 10)
            except (OSError, ValueError):
                pass                                             # either side closed, or a malformed handshake
            finally:
                app.streams.stop(token)

        def _backend(self, path, req):
            """Phase 26: the cookie-authenticated endpoints, with protection against cross-site requests."""
            if app.backend is None:
                return self._send(404, {"error": "accounts are not enabled on this server"})
            if self.command != "GET":
                from qre.web import demo
                if not (self.headers.get("Content-Type") or "").startswith("application/json") or not demo.same_origin(self.headers):
                    return self._send(403, {"error": "cross-site requests are not allowed"})
            jar = SimpleCookie()
            try:
                jar.load(self.headers.get("Cookie") or "")
            except Exception:
                pass
            token = jar[backend_mod.COOKIE].value if backend_mod.COOKIE in jar else None
            try:
                code, body, cookie = backend_mod.handle(app.backend, self.command, path, req, token, self._client())
            except (backend_mod.acc.AccountError, backend_mod.jb.JobError, data.DataError) as e:
                return self._send(400, {"error": str(e)})
            extra = None
            if cookie is not None:
                attrs = "; Path=/; HttpOnly; SameSite=Lax" + ("; Secure" if app.public else "")
                extra = {"Set-Cookie": f"{backend_mod.COOKIE}={cookie}{attrs}; Max-Age={backend_mod.acc.SESSION_DAYS * 86400 if cookie else 0}"}
            return self._send(code, body, extra=extra)

        def _client(self):
            forwarded = self.headers.get("X-Forwarded-For") if app.public else None
            return (forwarded or self.client_address[0]).split(",")[0].strip()[:64]

        def _post(self, path):
            if path not in routes and not backend_mod.is_backend_path(path):
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n < 0:
                    raise data.DataError("bad Content-Length")
                if n > 100_000:
                    # Read and drop the body (up to 1 MB) before answering: closing with unread data makes the
                    # kernel reset the connection, and on macOS the client then sees a reset instead of the 413.
                    left = min(n, 1_000_000)
                    while left > 0 and (chunk := self.rfile.read(min(left, 65536))):
                        left -= len(chunk)
                    self.close_connection = True
                    return self._send(413, {"error": "request too large"}, extra={"Connection": "close"})
                app.admit(path, self.headers, self.client_address[0])
                req = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(req, dict):
                    raise data.DataError("request must be a JSON object")
                if backend_mod.is_backend_path(path):
                    return self._backend(path, req)
                if self.command != "POST":
                    return self._send(405, {"error": "method not allowed"})
                return self._send(200, routes[path](req))
            except (data.DataError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})
            except (ConnectionError, TimeoutError):
                raise
            except Exception as e:                  # engine or unexpected failure: report, keep serving
                if hasattr(e, "retry_after"):       # demo.Rejected: busy or over a limit
                    return self._send(e.code, {"error": str(e)}, extra={"Retry-After": str(e.retry_after)})
                app.log(error=f"{type(e).__name__}: {e}"[:500], path=path)
                msg = "something went wrong on the server" if app.public else f"{type(e).__name__}: {e}"
                return self._send(500, {"error": msg})
    return Handler


class Server(ThreadingHTTPServer):
    """One thread per connection, up to max_connections; further ones are closed at once."""
    daemon_threads = True

    def __init__(self, address, handler, max_connections=64):
        self.slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        pass                                       # a dropped connection is not news


def serve(host="127.0.0.1", port=8000, cache_dir=None, qre_run=None, open_browser=False, qre_stream=None, demo=False,
          accounts=True):
    if demo:
        from qre.web.demo import DemoApp
        app = DemoApp(os.environ.get("QRE_BAKED"), qre_run, qre_stream, version=os.environ.get("RENDER_GIT_COMMIT"))
    else:
        cache_dir = cache_dir or os.path.join(data.REPO_ROOT, "runs", "cache")
        app = App(cache_dir, qre_run=qre_run, qre_stream=qre_stream)
    if accounts:
        try:                                       # the app works without accounts; say why they are off
            app.backend = backend_mod.Backend.from_env(app, demo=demo)
        except Exception as e:
            print(f"accounts and jobs are off: {type(e).__name__}: {e}", flush=True)
    httpd = Server((host, port), make_handler(app))
    url = f"http://{host}:{httpd.server_address[1]}/"
    st = app.status()
    print(f"qre portfolio risk app at {url}  (engine: {st['engine']}, "
          + ("public demo)" if demo else f"yfinance: {'yes' if st['yfinance'] else 'no'})"), flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)

    def terminate(*_):                             # docker stop and the host's deploys send SIGTERM
        raise KeyboardInterrupt
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, terminate)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        httpd.server_close()

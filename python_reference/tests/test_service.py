"""Phase 27: the C++ risk service (qre_serve) from the outside.

Starts the real binary on a free port, then checks:
- the OpenAPI document is valid OpenAPI 3.1, and live answers validate against its schemas
- every method's VaR and ES match the Python reference implementation
- /metrics parses with Prometheus's own parser and counts what was asked
- SIGTERM drains and exits 0

Needs the binary (build/apps/qre_serve, or QRE_SERVE=path); skipped without it. The schema and Prometheus checks also
need jsonschema, openapi-spec-validator and prometheus-client (pip install -e "python_reference[test]").
"""
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from qre.risk import backtest as bt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def find_binary():
    for p in (os.environ.get("QRE_SERVE"), os.path.join(ROOT, "build", "apps", "qre_serve")):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


pytestmark = pytest.mark.skipif(find_binary() is None, reason="qre_serve is not built (cmake --build build)")


@pytest.fixture(scope="module")
def serve():
    p = subprocess.Popen([find_binary(), "--port", "0", "--threads", "2", "--no-access-log"], stderr=subprocess.PIPE, text=True)
    line = p.stderr.readline()
    m = re.search(r"http://127\.0\.0\.1:(\d+)", line)
    assert m, line
    yield p, f"http://127.0.0.1:{m.group(1)}"
    if p.poll() is None:
        p.kill()
        p.wait()


def call(url, path, body=None, headers=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    h = {"Content-Type": "application/json", **(headers or {})} if data is not None else (headers or {})
    req = urllib.request.Request(url + path, data=data, headers=h, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def portfolio(rows=320, assets=3, seed=5):
    rng = np.random.default_rng(seed)
    cov = 0.0001 * (0.5 * np.eye(assets) + 0.5)
    rets = rng.multivariate_normal(np.zeros(assets), cov, size=rows) + 0.002 * rng.standard_t(4, size=(rows, assets))
    w = np.array([0.5, 0.3, 0.2][:assets]) if assets <= 3 else np.full(assets, 1 / assets)
    return rets, w


def test_openapi_document_is_valid(serve):
    openapi_spec_validator = pytest.importorskip("openapi_spec_validator")
    _, url = serve
    code, _, body = call(url, "/openapi.json")
    assert code == 200
    spec = json.loads(body)
    openapi_spec_validator.validate(spec)
    assert spec["openapi"] == "3.1.0"


def _schema(spec, ref_or_schema):
    """A schema with its $refs resolvable: embed the components next to it."""
    return {**ref_or_schema, "components": spec["components"]}


def test_answers_match_their_schemas(serve):
    jsonschema = pytest.importorskip("jsonschema")
    _, url = serve
    spec = json.loads(call(url, "/openapi.json")[2])
    rets, w = portfolio()
    cases = [
        ("/v1/var", {"returns": rets.tolist(), "weights": w.tolist(), "confidence": [0.99, 0.975], "value": 1e6}),
        ("/v1/backtest", {"returns": rets.tolist(), "weights": w.tolist(), "methods": ["historical", "fhs"], "include_series": True}),
        ("/v1/options/price", spec["paths"]["/v1/options/price"]["post"]["requestBody"]["content"]["application/json"]["example"]),
        ("/v1/var", spec["paths"]["/v1/var"]["post"]["requestBody"]["content"]["application/json"]["example"]),
    ]
    for path, req in cases:
        op = spec["paths"][path]["post"]
        req_schema = op["requestBody"]["content"]["application/json"]["schema"]
        jsonschema.validate(req, _schema(spec, req_schema), cls=jsonschema.Draft202012Validator)
        code, headers, body = call(url, path, req)
        assert code == 200, body
        jsonschema.validate(json.loads(body), _schema(spec, op["responses"]["200"]["content"]["application/json"]["schema"]),
                            cls=jsonschema.Draft202012Validator)
    # errors have the documented shape
    code, _, body = call(url, "/v1/var", {"weights": [1]})
    assert code == 422
    err = json.loads(body)
    jsonschema.validate(err, _schema(spec, {"$ref": "#/components/schemas/Error"}), cls=jsonschema.Draft202012Validator)
    assert err["path"] == "/prices"
    code, _, body = call(url, "/v1/var", b"{not json")
    assert code == 400 and json.loads(body)["offset"] == 1


def test_var_matches_the_python_reference(serve):
    _, url = serve
    rets, w = portfolio()
    code, _, body = call(url, "/v1/var", {"returns": rets.tolist(), "weights": w.tolist(), "methods": list(bt.METHODS),
                                          "confidence": [0.99, 0.975], "n_paths": 50000})
    assert code == 200, body
    res = json.loads(body)
    prices = np.vstack([np.ones(rets.shape[1]), np.cumprod(1 + rets, axis=0)])
    for r in res["results"]:
        ref = bt.forecast_var_es(prices, w, len(prices), 250, r["confidence"], r["method"], n_paths=50000)
        if r["method"] == "monte_carlo":
            tol = 0.03            # different random number generators: sampling error only
        elif r["method"].startswith("garch") or r["method"] == "fhs_garch":
            tol = 1e-4            # two optimizers on an almost flat likelihood (Experiment 19)
        else:
            tol = 1e-10
        assert r["var"] == pytest.approx(ref[0], rel=tol), (r, ref)
        assert r["es"] == pytest.approx(ref[1], rel=tol), (r, ref)


def test_backtest_matches_the_python_reference(serve):
    _, url = serve
    rets, w = portfolio(rows=400)
    code, _, body = call(url, "/v1/backtest", {"returns": rets.tolist(), "weights": w.tolist(), "methods": ["historical", "parametric", "ewma"],
                                               "confidence": 0.99, "include_series": True})
    assert code == 200, body
    prices = np.vstack([np.ones(rets.shape[1]), np.cumprod(1 + rets, axis=0)])
    for r in json.loads(body)["results"]:
        s = bt.rolling_backtest(prices, w, 250, 0.99, r["method"])
        sm = bt.summarize(s, 0.99)
        np.testing.assert_allclose(r["var"], s.var, rtol=1e-10)
        np.testing.assert_allclose(r["loss"], s.loss, rtol=1e-10, atol=1e-15)
        assert r["breaches"] == sm.n_breaches and r["forecasts"] == sm.n_obs
        assert r["kupiec"]["p_value"] == pytest.approx(sm.kupiec_p, rel=1e-9, abs=1e-12)
        assert r["traffic_light"] == sm.traffic_light


def test_metrics_parse_and_count(serve):
    parser = pytest.importorskip("prometheus_client.parser")
    _, url = serve
    for _ in range(3):
        call(url, "/v1/options/price", {"options": [{"type": "call", "spot": 1, "strike": 1, "vol": 0.2, "time": 1}]})
    call(url, "/v1/options/price", {"options": []})
    text = call(url, "/metrics")[2].decode()
    fams = {f.name: f for f in parser.text_string_to_metric_families(text)}
    reqs = {(s.labels["route"], s.labels["code"]): s.value for s in fams["qre_http_requests"].samples if s.name == "qre_http_requests_total"}
    assert reqs[("options_price", "200")] >= 3
    assert reqs[("options_price", "422")] >= 1
    hist = [s for s in fams["qre_http_request_duration_seconds"].samples
            if s.labels.get("route") == "options_price" and s.name.endswith("_count")]
    assert hist and hist[0].value >= 4
    assert "qre_cache_hits_total" in text and "qre_connections_open" in fams


def test_dashboard_and_alerts_use_real_metrics(serve):
    """Every metric the Grafana dashboard queries is one the service exports."""
    _, url = serve
    exported = set(re.findall(r"^# TYPE (\w+) (\w+)", call(url, "/metrics")[2].decode(), re.M))
    names = {n for n, _ in exported} | {n + "_bucket" for n, t in exported if t == "histogram"}
    dash = json.load(open(os.path.join(ROOT, "deploy", "observability", "grafana", "dashboards", "qre-service.json")))
    used = {m for p in dash["panels"] for t in p["targets"] for m in re.findall(r"\bqre_\w+", t["expr"])}
    assert used and used <= names, used - names
    # rate() only makes sense on counters and histogram buckets
    types = dict(exported)
    for p in dash["panels"]:
        for t in p["targets"]:
            for m in re.findall(r"rate\((qre_\w+)", t["expr"]):
                assert m.endswith("_bucket") or types.get(m) == "counter", m


def test_trace_context_is_continued(serve):
    _, url = serve
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    code, headers, _ = call(url, "/v1/methods", headers={"traceparent": parent})
    tp = {k.lower(): v for k, v in headers.items()}["traceparent"]
    assert code == 200 and tp.startswith("00-0af7651916cd43dd8448eb211c80319c-") and "b7ad6b7169203331" not in tp


def test_sigterm_drains_and_exits_cleanly(serve):
    p, url = serve
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 0
    rest = p.stderr.read()
    assert "SIGTERM, draining" in rest and "stopped after" in rest

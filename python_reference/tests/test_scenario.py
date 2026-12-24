"""Phase 31: the scenario kernel. The Python reference against the engine's existing functions, and the browser's
WebAssembly module (and its JavaScript copy) against the Python reference, run through Node when it is installed."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from qre.risk.component import historical_components
from qre.risk.scenario import scenario_risk, window_loss
from qre.risk.var_es import historical_var_es

HERE = os.path.dirname(__file__)


def _cases(n=40, seed=31):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        t, m = int(rng.integers(30, 1500)), int(rng.integers(1, 25))
        r = rng.standard_t(4, size=(t, m)) * 0.01
        if k % 5 == 0:
            r = np.round(r, 3)                         # ties
        w = rng.normal(size=m) if k % 2 else rng.random(m)
        w = w / np.abs(w).sum()
        s = int(rng.integers(0, t))
        out.append({"returns": r.tolist(), "weights": w.tolist(), "confidence": [0.95, 0.975, 0.99][k % 3],
                    "horizon": [1, 10][k % 2], "window": [s, int(rng.integers(s, t))]})
    return out


def test_reference_agrees_with_the_engine_functions():
    for c in _cases(15):
        r, w = np.array(c["returns"]), np.array(c["weights"])
        s = scenario_risk(r, w, c["confidence"], c["horizon"])
        var, es = historical_var_es(r @ w, c["confidence"], c["horizon"])
        assert s.var == pytest.approx(var, abs=1e-15) and s.es == pytest.approx(es, abs=1e-15)
        comp = historical_components(r, w, c["confidence"]).component_es * np.sqrt(c["horizon"])
        assert np.allclose(s.contrib, comp, atol=1e-15) and s.contrib.sum() == pytest.approx(s.es, abs=1e-14)
        a, b = c["window"]
        direct = -float(np.dot(w, np.prod(1 + r[a:b + 1], axis=0) - 1))
        assert window_loss(r, w, a, b) == pytest.approx(direct, abs=1e-15)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_engine_matches_the_reference():
    cases = _cases()
    out = subprocess.run(["node", os.path.join(HERE, "js", "scenario_run.cjs")], input=json.dumps(cases),
                         capture_output=True, text=True, check=True, timeout=120)
    got = json.loads(out.stdout)
    assert got[0]["wasm"]["kind"] == "webassembly"
    for c, g in zip(cases, got):
        r, w = np.array(c["returns"]), np.array(c["weights"])
        ref = scenario_risk(r, w, c["confidence"], c["horizon"])
        for name in ("wasm", "js"):
            x = g[name]
            # same algorithm, same order of operations, except numpy's row sums: equal to rounding
            assert x["var"] == pytest.approx(ref.var, abs=1e-15)
            assert x["es"] == pytest.approx(ref.es, abs=1e-15)
            assert x["tail_days"] == ref.tail_days and x["worst_day"] == ref.worst_day
            assert x["vol"] == pytest.approx(ref.vol_annual, rel=1e-12)
            assert np.allclose(x["contrib"], ref.contrib, atol=1e-15)
            assert x["window"] == pytest.approx(window_loss(r, w, *c["window"]), abs=1e-15)
        assert g["wasm"]["var"] == g["js"]["var"] and g["wasm"]["es"] == g["js"]["es"]

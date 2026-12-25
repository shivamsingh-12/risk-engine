"""Phase 37: holding-period outcomes (qre.web.analytics.ride_out), checked against hand counts."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from qre.web import analytics as an

HERE = os.path.dirname(os.path.abspath(__file__))


def _dates(n):
    return [f"d{i:05d}" for i in range(n)]


def test_window_returns_are_compound_and_overlapping():
    v = np.array([100.0, 110.0, 99.0, 121.0])
    assert np.allclose(an.window_returns(v, 1), [0.1, -0.1, 121 / 99 - 1])
    assert np.allclose(an.window_returns(v, 2), [-0.01, 0.1])
    assert an.window_returns(v, 4).size == 0


def test_down_share_and_month_quantile_match_a_direct_count():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0003, 0.012, 2000)
    v = 100 * np.concatenate([[1.0], np.cumprod(1 + r)])
    out = an.ride_out(v, _dates(v.size))
    m = v[21:] / v[:-21] - 1
    assert abs(out["month"]["hist_q"] - (-np.quantile(m, 0.05))) < 1e-12
    rr = v[1:] / v[:-1] - 1
    from qre.risk import ewma
    sig = ewma.ewma_vol_path(rr)[-1]
    assert abs(out["month"]["loss_q"] - 1.6448536269514722 * sig * np.sqrt(21)) < 1e-15
    assert 0.5 < out["month"]["loss_q"] / (0.012 * np.sqrt(21) * 1.645) < 1.5
    assert out["month"]["worst"] == -m.min()
    assert out["month"]["windows"] == v.size - 21
    year = [h for h in out["holds"] if h["days"] == 252][0]
    y = v[252:] / v[:-252] - 1
    assert year["down_share"] == (y < 0).mean() and year["windows"] == y.size
    assert year["separate"] == y.size // 252 + 1


def test_the_deepest_fall_its_length_and_recovery():
    v = np.array([100, 120, 90, 60, 80, 121, 130.0])        # peak 120 (day 1), trough 60 (day 3), back above on day 5
    f = an.ride_out(v, _dates(v.size))["fall"]
    assert f["depth"] == 0.5 and f["peak"] == "d00001" and f["trough"] == "d00003"
    assert f["fall_days"] == 2 and f["recover_days"] == 2 and f["recovered"] == "d00005" and f["now_below_peak"] == 0


def test_a_fall_not_yet_recovered():
    v = np.array([100, 150, 90, 100.0])
    f = an.ride_out(v, _dates(v.size))["fall"]
    assert f["recovered"] is None and f["recover_days"] is None and abs(f["now_below_peak"] - (1 - 100 / 150)) < 1e-15


def test_short_histories_leave_out_what_they_cannot_show():
    v = 100 * np.cumprod(np.full(60, 1.001))
    out = an.ride_out(v, _dates(v.size))
    assert out["month"] is None and [h["days"] for h in out["holds"]] == [21] and out["fall"] is None


def test_holds_and_the_fall_use_the_long_history_when_given():
    short = np.array([100, 101, 102, 103.0] * 40)
    lv = np.array([100, 50, 100] + [120.0 + i for i in range(30)])
    ld = ["a", "b", "c"] + _dates(30)
    out = an.ride_out(short, _dates(short.size), long_value=lv, long_dates=ld, holds=((1, "1 day"),))
    assert out["fall"]["depth"] == 0.5 and out["fall"]["recovered"] == "c" and out["long_start"] == "a"
    assert out["holds"][0]["windows"] == 32 and abs(out["holds"][0]["down_share"] - 1 / 32) < 1e-15


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_browser_statistics_match_the_python_ones():
    """The comfort slider and the watch list compute in the page (static/engine.js); same numbers as the engine's."""
    from qre.risk import ewma
    rng = np.random.default_rng(37)
    cases = []
    for n, k, c in ((400, 3, 0.99), (750, 1, 0.95), (1200, 5, 0.975)):
        r = rng.standard_t(4, size=(n, k)) * 0.01
        w = rng.dirichlet(np.ones(k))
        cases.append({"returns": r.tolist(), "weights": w.tolist(), "confidence": c})
    out = json.loads(subprocess.run(["node", os.path.join(HERE, "js", "stats_run.cjs")], input=json.dumps(cases),
                                    capture_output=True, text=True, check=True).stdout)
    for case, got in zip(cases, out):
        rp = np.asarray(case["returns"]) @ np.asarray(case["weights"])
        assert np.allclose(got["rp"], rp, rtol=0, atol=1e-15)
        assert np.allclose(got["ewma"], ewma.ewma_vol_path(rp), rtol=1e-12, atol=0)
        v, e = ewma.fhs_var_es(rp, case["confidence"])
        assert abs(got["fhs"]["var"] - v) < 1e-14 and abs(got["fhs"]["es"] - e) < 1e-14
        value = np.cumprod(1 + rp)
        assert abs(got["growth"]["annual"] - (value[-1] ** (252 / rp.size) - 1)) < 1e-12
        peak = np.maximum.accumulate(np.concatenate([[1.0], value]))
        assert abs(got["growth"]["fall"] - (1 - np.concatenate([[1.0], value]) / peak).max()) < 1e-14

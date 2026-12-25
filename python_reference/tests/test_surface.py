"""Phase 41: implied-volatility surfaces by SVI (qre.models.surface) and their use in the options tab."""
import datetime as dt
import math

import numpy as np

from qre.models import surface as sf

TRUTH = [sf.SVI(0.002, 0.04, -0.7, 0.0, 0.08), sf.SVI(0.008, 0.08, -0.6, 0.01, 0.15), sf.SVI(0.03, 0.12, -0.5, 0.02, 0.25)]
DAYS = [30, 91, 365]


def synthetic_chain(spot=100.0, rate=0.04, div=0.01, asof="2026-01-02", half_spread=0.002):
    """Calls and puts priced off TRUTH, with bid/ask half a vol point... around the mid."""
    t0 = dt.date.fromisoformat(asof)
    rows = []
    for svi, d in zip(TRUTH, DAYS):
        T = d / 365
        F, D = spot * math.exp((rate - div) * T), math.exp(-rate * T)
        exp = (t0 + dt.timedelta(days=d)).isoformat()
        for K in np.arange(60, 141, 2.5):
            v = math.sqrt(svi.w(math.log(K / F)) / T)
            for kind, call in (("call", True), ("put", False)):
                mid = D * sf.black(F, K, v, T, call)
                lo = D * sf.black(F, K, max(v - half_spread, 1e-3), T, call)
                hi = D * sf.black(F, K, v + half_spread, T, call)
                rows.append({"expiry": exp, "type": kind, "strike": K, "bid": lo, "ask": hi, "mid": mid})
    return rows, spot, asof, ("2026-01-02", [math.log(1 + 0.0) + rate] * len(sf.YIELD_TENORS))


def test_black_vol_inverts_black():
    for call in (True, False):
        p = sf.black(100.0, 90.0, 0.25, 0.5, call)
        assert abs(sf.black_vol(p, 100.0, 90.0, 0.5, call) - 0.25) < 1e-10
    assert sf.black_vol(0.0, 100.0, 90.0, 0.5, True) is None          # below intrinsic


def test_parity_gives_forward_and_discount():
    F, D = 103.0, 0.97
    K = np.arange(90, 111, 2.0)
    calls = np.array([D * sf.black(F, k, 0.2, 1.0, True) for k in K])
    puts = np.array([D * sf.black(F, k, 0.2, 1.0, False) for k in K])
    f, d = sf.forward_discount(K, calls, puts, 100.0)
    assert abs(f - F) < 1e-9 and abs(d - D) < 1e-12
    assert abs(sf.forward_given_discount(K, calls, puts, 100.0, D) - F) < 1e-9


def test_svi_recovers_an_exact_slice():
    k = np.linspace(-0.5, 0.4, 40)
    p, rmse = sf.fit_svi(k, TRUTH[1].w(k))
    assert rmse < 1e-9
    assert np.allclose(p.w(k), TRUTH[1].w(k), atol=1e-9)


def test_surface_from_a_synthetic_chain():
    rows, spot, asof, curve = synthetic_chain()
    surf, stats, slices = sf.fit_surface("TEST", rows, spot, asof, curve=curve)
    assert len(slices) == 3 and all(s["used"] for s in stats)
    assert all(s["rmse_vol"] < 2e-4 for s in stats) and all(s["inside_spread"] > 0.99 for s in stats)
    for d, svi in zip(DAYS, TRUTH):
        T = d / 365
        F = spot * math.exp(0.03 * T)
        assert abs(surf.forward(T) - F) < 1e-6
        for K in (80.0, 100.0, 120.0):
            assert abs(surf.vol(K, T) - math.sqrt(svi.w(math.log(K / F)) / T)) < 3e-4
    assert sf.check(surf)["butterfly_points"] == 0 and sf.check(surf)["calendar_points"] == 0
    # between expiries, total variance is linear in T at fixed k
    T = 0.5 * (DAYS[0] + DAYS[1]) / 365
    k = 0.05
    assert abs(surf.total_variance(k, T) - 0.5 * (surf.svi[0].w(k) + surf.svi[1].w(k))) < 1e-12
    back = sf.Surface.from_json(surf.to_json())
    assert abs(back.vol(95.0, 0.4) - surf.vol(95.0, 0.4)) < 1e-15


def test_the_options_tab_reads_blank_vols_from_the_surface(monkeypatch):
    from qre.web import options_app
    rows, spot, asof, curve = synthetic_chain()
    surf, _, _ = sf.fit_surface("AAA", rows, spot, asof, curve=curve)
    monkeypatch.setattr(options_app, "_surfaces", {"AAA": surf})
    rng = np.random.default_rng(41)
    n = 400
    dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(n)]
    i0 = dates.index(asof)
    p = 100 * np.cumprod(1 + rng.normal(0, 0.01, (n, 2)), axis=0)
    opts = options_app.parse_options([{"underlying": "AAA", "kind": "put", "strike_pct": 90, "days": 91, "contracts": 1},
                                      {"underlying": "BBB", "kind": "call", "strike_pct": 100, "days": 30, "contracts": 1}], ["AAA", "BBB"])
    out = options_app.run_options(dates, ["AAA", "BBB"], p, [0.5, 0.5], 100000, opts)
    put, call = out["positions"][-2], out["positions"][-1]
    assert put["vol_source"].startswith("surface") and call["vol_source"] == "EWMA"
    sm = out["smiles"][0]
    level = sm["level"]
    assert sm["ticker"] == "AAA" and sm["asof"] == asof and level > 0
    assert abs(put["vol"] - surf.vol_moneyness(0.9, 91 / 365) * level) < 1e-12
    # a smile: lower strikes, higher vol
    assert sm["vols"][0][0] > sm["vols"][0][len(sm["moneyness"]) // 2]
    assert i0 > 0


def test_no_surface_when_the_data_does_not_reach_its_date(monkeypatch):
    from qre.web import options_app
    rows, spot, asof, curve = synthetic_chain(asof="2026-06-01")
    surf, _, _ = sf.fit_surface("AAA", rows, spot, asof, curve=curve)
    monkeypatch.setattr(options_app, "_surfaces", {"AAA": surf})
    rng = np.random.default_rng(42)
    dates = [(dt.date(2024, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(400)]     # ends before June 2026
    p = 100 * np.cumprod(1 + rng.normal(0, 0.01, (400, 1)), axis=0)
    opts = options_app.parse_options([{"underlying": "AAA", "kind": "put", "strike_pct": 90, "days": 91, "contracts": 1}], ["AAA"])
    out = options_app.run_options(dates, ["AAA"], p, [1.0], 100000, opts)
    assert out["positions"][-1]["vol_source"] == "EWMA" and out["smiles"] == []

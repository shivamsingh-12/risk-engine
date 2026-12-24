"""Phase 34: the factor breakdown (qre.risk.factors), the app's ETF factors and the engine's factor report."""
import numpy as np
import pytest

from qre.risk import factors


def _sim(T, seed):
    rng = np.random.default_rng(seed)
    F = np.column_stack([rng.normal(0, .01, T), np.zeros(T), rng.normal(0, .004, T)])
    F[:, 1] = 0.3 * F[:, 0] + rng.normal(0, .006, T)
    B = np.array([[1.1, 0.2, 0.0], [0.9, -0.3, 0.5], [0.2, 0.0, 1.0]])
    return F, F @ B.T + rng.normal(0, .005, (T, 3))


def test_recovers_betas_and_splits_the_variance_exactly():
    F, A = _sim(4000, 34)
    w = np.array([0.5, 0.3, 0.2])
    f = factors.fit(A @ w, F, ["m", "s", "r"], A)
    assert f.beta == pytest.approx([0.86, 0.01, 0.35], abs=0.03)
    assert f.contrib.sum() + f.specific_var == pytest.approx(f.total_var, abs=1e-15)
    assert f.shares.sum() + f.specific_share == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(w @ f.asset_beta, f.beta, atol=1e-12)
    # against a plain least-squares solve
    X = np.column_stack([np.ones(len(F)), F])
    assert np.allclose(np.linalg.lstsq(X, A @ w, rcond=None)[0][1:], f.beta, atol=1e-12)


def test_bad_inputs():
    F, A = _sim(200, 1)
    with pytest.raises(ValueError):
        factors.fit(A[:, 0], np.column_stack([F[:, 0], 2 * F[:, 0]]))
    with pytest.raises(ValueError):
        factors.fit(A[:12, 0], F[:12])


def test_the_apps_factors_and_the_engine_report():
    import os
    from qre.web import data, factors as wf, runner
    d, n, v = wf.factor_returns(start="2024-01-01", end="2026-12-31")
    assert n[0] == "market" and v.shape == (len(d), len(wf.FACTORS)) and np.all(np.isfinite(v))
    dates, tickers, prices = data.long_history_fetcher(["XLK", "JNJ", "TLT"], "2024-01-01", "2026-12-31")
    dates, prices, _ = data.prepare(dates, tickers, prices, min_rows=380)
    out = runner.run_risk(dates, tickers, prices, [0.5, 0.3, 0.2], confidence=(0.99,), models=["historical"],
                          qre_run=os.environ.get("QRE_RUN") or "/nonexistent", factors=(d, n, v))
    fr = out["factors"]
    by = {x["factor"]: x for x in fr["factors"]}
    assert 0.5 < fr["r2"] <= 1 and abs(sum(x["share"] for x in fr["factors"]) + fr["specific_share"] - 1) < 1e-9
    assert by["market"]["beta"] > 0.3 and by["tech"]["beta"] > 0.2 and by["rates"]["beta"] > 0.1
    xlk = next(a for a in fr["assets"] if a["asset"] == "XLK")["beta"]
    # the app splits sequentially: XLK's market beta is its one-factor beta, its tech beta what tech adds beyond it
    assert 0.8 < xlk["market"] < 1.8 and xlk["tech"] > 0.5 and all(x["share"] >= -1e-12 for x in fr["factors"])


def test_the_sequential_split():
    """Orthogonalized in order: same fit, non-negative shares, and the first beta is the one-factor beta."""
    F, A = _sim(3000, 5)
    y = A @ np.array([0.5, 0.3, 0.2])
    e = factors.fit(y, F, ["m", "s", "r"])
    s = factors.fit(y, F, ["m", "s", "r"], sequential=True)
    assert s.r2 == pytest.approx(e.r2, abs=1e-12) and s.specific_var == pytest.approx(e.specific_var, rel=1e-10)
    assert np.all(s.contrib >= 0) and s.contrib.sum() + s.specific_var == pytest.approx(s.total_var, abs=1e-15)
    capm = factors.fit(y, F[:, :1], ["m"])
    assert s.beta[0] == pytest.approx(capm.beta[0], rel=1e-10)
    G = factors.orthogonalize(F)
    assert abs(np.corrcoef(G.T)[0, 1]) < 1e-10 and abs(np.corrcoef(G.T)[1, 2]) < 1e-10

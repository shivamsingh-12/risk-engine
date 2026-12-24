"""Phase 32: the Gaussian hidden Markov model (market regimes), its mixture VaR/ES, and the engine's regime report."""
import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from qre.models import hmm
from qre.risk import backtest as bt
from qre.risk.var_es import parametric_var_es


def _simulate(T, seed):
    A = np.array([[0.98, 0.02, 0.0], [0.03, 0.95, 0.02], [0.0, 0.05, 0.95]])
    mu, sd = np.array([0.0008, 0.0, -0.002]), np.array([0.006, 0.012, 0.03])
    rng = np.random.default_rng(seed)
    s, xs, ss = 0, [], []
    for _ in range(T):
        s = rng.choice(3, p=A[s])
        ss.append(s)
        xs.append(rng.normal(mu[s], sd[s]))
    return np.array(xs), np.array(ss)


def test_recovers_known_regimes():
    x, s = _simulate(3000, 32)
    f = hmm.fit(x, 3)
    assert f.converged
    assert f.sigma == pytest.approx([0.006, 0.012, 0.03], abs=0.004)
    assert (hmm.viterbi(x, f) == s).mean() > 0.85
    assert np.allclose(f.filtered.sum(axis=1), 1) and np.allclose(f.smoothed.sum(axis=1), 1)
    assert np.allclose(f.A.sum(axis=1), 1)
    assert hmm.choose(x).k == 3
    p = f.next_probs(5)
    assert np.allclose(p.sum(axis=1), 1) and np.allclose(p[0], f.filtered[-1] @ f.A)


def test_em_never_lowers_the_likelihood():
    x, _ = _simulate(800, 7)
    lls = [hmm.fit(x, 3, max_iter=i, tol=0.0).loglik for i in (1, 2, 5, 20, 100)]
    assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:]))


def test_mixture_reduces_to_the_normal_and_hits_its_tail():
    for c in (0.95, 0.975, 0.99):
        v, e = hmm.mixture_var_es([1.0], [0.0004], [0.013], c)
        pv, pe = parametric_var_es(0.0004, 0.013, c)
        assert v == pytest.approx(pv, abs=1e-12) and e == pytest.approx(pe, abs=1e-12)
    w, mu, sd = np.array([0.6, 0.3, 0.1]), np.array([0.001, 0.0, -0.003]), np.array([0.007, 0.013, 0.035])
    v, e = hmm.mixture_var_es(w, mu, sd, 0.99)
    assert sum(w[k] * norm.sf(v, -mu[k], sd[k]) for k in range(3)) == pytest.approx(0.01, abs=1e-12)
    dens = lambda y: sum(w[k] * norm.pdf(y, -mu[k], sd[k]) for k in range(3))
    assert e == pytest.approx(integrate.quad(lambda y: y * dens(y), v, 1.0)[0] / 0.01, rel=1e-8)


def test_the_engine_model_and_bad_inputs():
    x, _ = _simulate(400, 3)
    prices = 100 * np.cumprod(1 + np.column_stack([x, 0.5 * x + 0.001]), axis=0)
    v, e = bt.forecast_var_es(prices, np.array([0.5, 0.5]), len(prices), 250, 0.99, "hmm")
    assert 0 < v < e < 0.2
    with pytest.raises(ValueError):
        hmm.fit(np.full(100, 0.01), 2)
    with pytest.raises(ValueError):
        hmm.fit(np.ones(5), 3)
    with pytest.raises(ValueError):
        hmm.fit(x, 4)


def test_config_and_report(tmp_path):
    from qre.engine.config import canonical, parse_config
    c = parse_config("data = x.csv\nregimes = auto\nmodels = historical, hmm\n")
    assert c.regimes == -1 and "regimes = auto" in canonical(c)
    assert "regimes" not in canonical(parse_config("data = x.csv\n"))
    with pytest.raises(ValueError):
        parse_config("data = x.csv\nregimes = 4\n")


def test_the_web_runner_reads_the_regime_report():
    """Both engines write regime.csv and regime_path.csv; the app reads them into risk.regime."""
    import os
    from qre.web import data, runner
    dates, tickers, prices = data.bundled_fetcher(["AAPL", "JNJ"], "2015-01-01", "2030-01-01")
    out = runner.run_risk(dates[-500:], tickers, prices[-500:], [0.5, 0.5], confidence=(0.99,), models=["historical"],
                          qre_run=os.environ.get("QRE_RUN") or "/nonexistent")
    reg = out["regime"]
    assert reg["k"] in (2, 3) and len(reg["states"]) == reg["k"]
    assert reg["states"][0]["name"] == "Calm" and reg["states"][-1]["name"] == "Stormy"
    assert reg["states"][0]["vol"] < reg["states"][-1]["vol"]
    assert abs(sum(s["prob_now"] for s in reg["states"]) - 1) < 1e-9
    assert len(reg["path"]["dates"]) == 499 and len(reg["path"]["probs"][0]) == reg["k"]

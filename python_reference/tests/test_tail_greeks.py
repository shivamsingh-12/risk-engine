"""Phase 40: VaR/ES sensitivities of an option book by AAD (qre.risk.tail_greeks)."""
import numpy as np
import pytest

from qre.risk import options as op
from qre.risk import tail_greeks as tg
from qre.risk.var_es import var_es_from_losses


def fixture(seed=1):
    rng = np.random.default_rng(seed)
    spots = np.array([100.0, 50.0])
    R = rng.standard_t(4, (250, 2)) * np.array([0.012, 0.015])
    vr = np.exp(rng.normal(0, 0.05, 250))
    book = [op.Position(0, "stock", 100), op.Position(0, "put", -300, 95, 30 / 365, 0.25),
            op.Position(1, "call", 200, 52, 60 / 365, 0.3), op.Position(1, "stock", -50)]
    return book, spots, R, vr


@pytest.mark.parametrize("c", [0.95, 0.975, 0.99])
@pytest.mark.parametrize("with_vol", [False, True])
def test_matches_central_differences(c, with_vol):
    book, spots, R, vr = fixture()
    vr = vr if with_vol else None
    a = tg.tail_greeks(book, spots, 0.03, R, c, vr)
    b = tg.bumped(book, spots, 0.03, R, c, vr)
    losses = -op.pnl_full(book, spots, 0.03, R, vr)
    var, es = var_es_from_losses(losses, c)
    assert abs(a.var - var) < 1e-9 and abs(a.es - es) < 1e-9
    for k in ("var_spot", "es_spot", "var_vol", "es_vol", "var_qty", "es_qty"):
        assert np.allclose(getattr(a, k), b[k], rtol=1e-4, atol=1e-4), k
    assert abs(a.es_rate - b["es_rate"]) < 1e-3 * (1 + abs(a.es_rate))


def test_euler_allocation_adds_up():
    book, spots, R, vr = fixture(2)
    a = tg.tail_greeks(book, spots, 0.0, R, 0.99, vr)
    q = np.array([p.quantity for p in book])
    assert abs(q @ a.es_qty - a.es) < 1e-9 * a.es and abs(q @ a.var_qty - a.var) < 1e-9 * a.var


def test_shares_only_is_the_tail_mean():
    _, spots, R, _ = fixture(3)
    book = [op.Position(0, "stock", 10), op.Position(1, "stock", 20)]
    a = tg.tail_greeks(book, spots, 0.0, R, 0.95)
    L = -op.pnl_full(book, spots, 0.0, R)
    tail = L >= a.var
    assert np.allclose(a.es_qty, (-spots * np.expm1(R))[tail].mean(axis=0), atol=1e-12)
    assert np.all(a.es_vol == 0)


def test_the_options_tab_reports_it(monkeypatch):
    from qre.web import options_app
    rng = np.random.default_rng(4)
    p = 100 * np.cumprod(1 + rng.normal(0, 0.01, (400, 2)), axis=0)
    rows = options_app.parse_options([{"underlying": "AAA", "kind": "put", "strike_pct": 95, "days": 30, "contracts": 2}], ["AAA", "BBB"])
    out = options_app.run_options([f"d{i}" for i in range(400)], ["AAA", "BBB"], p, [0.6, 0.4], 100000, rows)
    t = out["tail"]
    best = [m for m in out["methods"] if m["key"] == out["recommended"]][0]
    assert abs(t["es"] - best["es"]) < 1e-6
    assert abs(sum(r["es_share"] for r in out["positions"]) - 1) < 1e-9
    assert out["positions"][-1]["es_per_vol_point"] is not None and out["positions"][0]["es_per_vol_point"] is None
    assert out["positions"][-1]["es_share"] < 0                 # a bought put is a hedge


def test_bad_input():
    book, spots, R, _ = fixture()
    with pytest.raises(ValueError):
        tg.tail_greeks(book, spots, 0.0, R, 1.0)
    with pytest.raises(ValueError):
        tg.tail_greeks([], spots, 0.0, R, 0.99)
    with pytest.raises(ValueError):
        tg.tail_greeks(book, spots, 0.0, R[:1], 0.99)

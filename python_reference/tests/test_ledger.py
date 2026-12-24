"""Phase 33: the live track record (qre.web.ledger): written before the outcome, settled once, never rewritten."""
import datetime as dt

import numpy as np
import pytest

from qre.web import ledger
from qre.web.demo import StoredPrices


@pytest.fixture(scope="module")
def walked(tmp_path_factory):
    sp = StoredPrices()
    path = str(tmp_path_factory.mktemp("ledger") / "forecasts.csv")
    # four fixed evenings on which every sample portfolio has every close: the newest stored rows can be missing a
    # ticker (CI failed when META had no close for 23 Dec), and on such an evening the ledger rightly skips that one
    days = [d for d in sp.table.dates if "2026-12-15" <= d <= "2026-12-18"]
    assert len(days) == 4
    for d in days:
        ledger.update(sp, path, as_of=d)
    return sp, path, days


def test_forecasts_settle_on_the_next_trading_day(walked):
    sp, path, days = walked
    rows = ledger.read(path)
    assert ledger.verify(rows) == (True, len(rows))
    fc = [r for r in rows if r["kind"] == "forecast"]
    oc = [r for r in rows if r["kind"] == "outcome"]
    assert len(fc) == 4 * 5 * 3 and len(oc) == 3 * 5 * 3          # the last evening's forecasts are still open
    for r in oc:
        assert r["day"] == days[days.index(r["data_to"]) + 1]
        f = next(x for x in fc if (x["data_to"], x["portfolio"], x["confidence"]) == (r["data_to"], r["portfolio"], r["confidence"]))
        assert (r["breach"] == "1") == (float(r["loss"]) > float(f["var"]))
    for r in fc:
        assert 0 < float(r["var"]) < float(r["es"])
    # running again the same evening writes nothing
    assert ledger.update(sp, path, as_of=days[-1]) == []
    s = ledger.score(ledger.read(path))
    pooled = [x for x in s if x["portfolio"] == "all samples"]
    assert {x["confidence"] for x in pooled} == {0.99, 0.975, 0.95} and all(x["days"] == 15 for x in pooled)


def test_any_edit_breaks_the_chain(walked):
    _, path, _ = walked
    rows = ledger.read(path)
    edited = [dict(r) for r in rows]
    edited[3]["var"] = str(float(edited[3]["var"]) * 1.01)
    assert not ledger.verify(edited)[0]
    assert not ledger.verify(rows[:5] + rows[6:])[0]
    assert not ledger.verify(rows[:4] + [rows[5], rows[4]] + rows[6:])[0]
    flipped = [dict(r) for r in rows]
    k = next(i for i, r in enumerate(flipped) if r["kind"] == "outcome")
    flipped[k]["breach"] = "0" if flipped[k]["breach"] == "1" else "1"
    assert not ledger.verify(flipped)[0]


def test_a_broken_ledger_is_never_written_to(walked, tmp_path):
    sp, path, days = walked
    text = open(path).read().replace(",forecast,", ",forecast ,", 1)
    bad = tmp_path / "bad.csv"
    bad.write_text(text)
    with pytest.raises(RuntimeError):
        ledger.update(sp, str(bad), as_of=days[-1])


def test_forecasts_are_only_written_while_the_next_day_is_unknown():
    u = lambda s: dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)
    assert ledger.fresh("2026-12-21", u("2026-12-21T23:17"))            # Monday evening, after the close
    assert ledger.fresh("2026-12-21", u("2026-12-22T03:17"))            # the late run, still Monday in New York
    assert not ledger.fresh("2026-12-21", u("2026-12-22T23:17"))        # Tuesday's close exists by then
    assert ledger.fresh("2026-12-18", u("2026-12-20T15:00"))            # a weekend: Friday's close is the latest
    assert not ledger.fresh("2026-12-18", u("2026-12-21T23:30"))        # Monday after the close
    assert not ledger.fresh("2026-12-21", u("2026-12-24T10:00"))        # stale prices: no forecast


def test_the_forecast_is_the_apps(walked):
    """The nightly forecast is the eight models averaged with equal weights on the app's three-year window."""
    sp, _, days = walked
    name, tickers, w = ledger.portfolios()[2]
    d, p = ledger.history(sp, tickers, dt.date.fromisoformat(days[-1]))
    f = ledger.forecast(p, w / w.sum(), levels=(0.99,), models=("historical", "parametric"))
    from qre.risk import backtest as bt
    ref = np.mean([bt.forecast_var_es(p, w / w.sum(), len(p), 250, 0.99, m) for m in ("historical", "parametric")], axis=0)
    assert f[0.99] == pytest.approx(tuple(ref), rel=1e-15)
    assert d[-1] == days[-1]


def test_the_scoreboard_endpoint(walked, monkeypatch, tmp_path):
    from qre.web import server
    _, path, days = walked
    monkeypatch.setattr(ledger, "LEDGER", path)
    monkeypatch.setattr(ledger, "REPLAY", str(tmp_path / "none.json"))
    app = server.App(str(tmp_path))
    sb = app.scoreboard()
    assert sb["chain"]["ok"] and sb["started"] == days[0] and sb["latest_forecast"] == days[-1]
    assert len(sb["pending"]) == 15 and sb["replay"] is None
    pooled = [x for x in sb["live"] if x["portfolio"] == "all samples" and x["confidence"] == 0.95][0]
    assert pooled["days"] == 15 and pooled["traffic_light"] in ("green", "yellow", "red")

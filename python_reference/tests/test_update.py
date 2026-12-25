"""The daily price update (qre.data.update): append new closes, refuse downloads that disagree with the stored file."""
import math

import numpy as np
import pytest

from qre.data import hardening as hd
from qre.data import update as up

TICKERS = ["AAA", "SPY", "NEW", "^VIX"]


def history(n=30, seed=4):
    rng = np.random.default_rng(seed)
    r = 0.01 * rng.standard_normal((n, len(TICKERS)))
    p = 100.0 * np.cumprod(1.0 + r, axis=0)
    p[:, 2] = np.nan                                          # NEW is not listed yet
    dates = [str(np.datetime64("2026-01-05") + np.timedelta64(i, "D")) for i in range(n)]
    return dates, p


def source(dates, p, stored_upto, scale=(0.5, 3.0, 1.0, 1.0)):
    """The same prices as a source would give them: rescaled (a later dividend adjustment) per ticker."""
    return dates, list(TICKERS), p * np.array(scale)


def test_appends_with_the_sources_returns_and_ignores_rescaling():
    dates, p = history()
    s_dates, s_tick, s = source(dates, p, 25)
    s[26:, 2] = [10, 11, 12, 13]                              # NEW starts trading after the stored history ends
    rows, notes = up.extend(dates[:26], TICKERS, p[:26], s_dates[15:], s_tick, s[15:])
    assert [d for d, _ in rows] == dates[26:]
    got = np.array([v for _, v in rows])
    assert np.allclose(got[:, [0, 1, 3]], p[26:, [0, 1, 3]], rtol=1e-12)     # the stored levels continue exactly
    assert np.isnan(got[:, 2]).all() and any("NEW" in n for n in notes)


def test_index_only_rows_are_skipped_and_nothing_new_is_fine():
    dates, p = history()
    s = p.copy()
    s[27, :3] = np.nan                                        # a stock-market holiday: only ^VIX has a price
    rows, _ = up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, s[15:])
    assert [d for d, _ in rows] == [dates[26], dates[28], dates[29]]
    rows, notes = up.extend(dates, TICKERS, p, dates[15:], TICKERS, p[15:])
    assert rows == [] and "nothing new" in notes[0]


def test_a_blank_last_close_anchors_on_the_last_shared_price():
    dates, p = history()
    stored = p[:26].copy()
    stored[25, 0] = np.nan
    rows, _ = up.extend(dates[:26], TICKERS, stored, dates[15:], TICKERS, p[15:])
    assert rows[0][1][0] == pytest.approx(p[26, 0], rel=1e-12)


@pytest.mark.parametrize("change, message", [
    (lambda s: s.__setitem__((slice(20, None), 0), s[20:, 0] / 2), "AAA: on .* differs"),   # a split, unadjusted
    (lambda s: s.__setitem__((27, 0), s[26, 0] * 2.0), "AAA: \\+.*too large"),
])
def test_a_ticker_that_disagrees_is_left_blank(change, message):
    dates, p = history()
    s = p.copy()
    change(s)
    rows, notes = up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, s[15:])
    got = np.array([v for _, v in rows])
    assert np.isnan(got[:, 0]).all() and np.allclose(got[:, 1], p[26:, 1])
    assert any(__import__("re").search(message, n) for n in notes), notes


def test_refuses_when_the_calendar_or_many_tickers_disagree():
    dates, p = history()
    s = p.copy()
    s[20:, 1] /= 2
    with pytest.raises(up.UpdateError, match="SPY: on"):
        up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, s[15:])
    s = p.copy()
    s[20:, 0] /= 2
    with pytest.raises(up.UpdateError, match="1 tickers disagree"):
        up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, s[15:], max_skipped=0)


def test_refuses_without_the_calendar_or_enough_overlap():
    dates, p = history()
    with pytest.raises(up.UpdateError, match="no SPY"):
        up.extend(dates[:26], TICKERS, p[:26], dates[15:], ["AAA"], p[15:, :1])
    with pytest.raises(up.UpdateError, match="no prices for SPY"):
        up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, np.full_like(p[15:], np.nan))
    with pytest.raises(up.UpdateError, match="overlaps .* on 2 days"):
        up.extend(dates[:26], TICKERS, p[:26], dates[24:], TICKERS, p[24:])


def test_rows_round_trip_through_the_file(tmp_path):
    dates, p = history()
    path = tmp_path / "prices.csv"
    path.write_text("date," + ",".join(TICKERS) + "\n" + "\n".join(up.format_row(d, v) for d, v in zip(dates[:26], p[:26])))
    rows, _ = up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, p[15:])
    up.append_rows(str(path), rows)
    t = hd.load_price_csv(str(path))
    assert t.dates == dates and np.allclose(t.prices, p.round(6), equal_nan=True)
    assert up.format_row("2026-01-01", [1.5, math.nan, 2.0000004]) == "2026-01-01,1.5,,2.0"


def test_the_update_script_appends_only_finished_days(tmp_path, monkeypatch):
    import datetime as dt
    import importlib.util
    import os
    from qre.web import data
    spec = importlib.util.spec_from_file_location("update_prices", os.path.join(data.REPO_ROOT, "tools", "update_prices.py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    dates, p = history()
    today = dt.date.today()
    dates = [str(np.datetime64(today) - np.timedelta64(len(dates) - 1 - i, "D")) for i in range(len(dates))]
    path = tmp_path / "prices.csv"
    path.write_text("date," + ",".join(TICKERS) + "\n" + "\n".join(up.format_row(d, v) for d, v in zip(dates[:26], p[:26])) + "\n")
    monkeypatch.setattr(tool, "PATH", str(path))
    vol = np.full_like(p, 1e6)
    monkeypatch.setattr(tool, "download", lambda tickers, start: (dates[5:], list(TICKERS), p[5:], vol[5:]))
    liq = tmp_path / "liquidity.json"
    monkeypatch.setattr(tool, "LIQUIDITY", str(liq))
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr("sys.argv", ["update_prices.py"])
    assert tool.main() == 0
    got = hd.load_price_csv(str(path))
    expect_last = dates[-1] if tool.dt.datetime.now(tool.ZoneInfo("America/New_York")).time() >= tool.dt.time(16, 30) \
        else dates[-2]                                  # the row dated today counts only after the close
    assert got.dates[-1] <= expect_last and got.dates[:26] == dates[:26]
    assert f"last={got.dates[-1]}" in out.read_text() and "updated=true" in out.read_text()
    import json
    j = json.loads(liq.read_text())                     # Phase 42: daily dollar volumes from the same download
    assert set(j["adv_usd"]) == {"AAA", "SPY"} and j["window"] == 20     # not NEW (no prices yet) or the VIX index
    assert tool.main() == 0 and "updated=false" in out.read_text().splitlines()[-2]


def test_skipped_tickers_stay_blank():
    dates, p = history()
    rows, notes = up.extend(dates[:26], TICKERS, p[:26], dates[15:], TICKERS, p[15:], skip=("AAA",))
    got = np.array([v for _, v in rows])
    assert np.isnan(got[:, 0]).all() and np.allclose(got[:, 1], p[26:, 1])

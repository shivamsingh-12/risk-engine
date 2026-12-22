"""Keep the stored price history current (the hosted demo's daily update, tools/update_prices.py).

The stored file holds adjusted closes from 2005. Downloading all of it again every day would rewrite old rows whenever a
dividend changes Yahoo's adjustment, so the file would churn and the old history would silently move. Instead, new days
are appended: each new close is the last stored close times the source's own return since that day,

    P_new(d) = P_stored(a) * S(d) / S(a)        a = the last day both have a price, S = the source's adjusted close

Returns computed from adjusted closes do not depend on when the adjustment was made, so the stored series stays one
consistent total-return series. Before appending, the source's returns on the days both cover must match the stored
returns; a mismatch means a different instrument, a split the source has not applied yet, or a bad download. Such a
ticker gets blanks for the new days (the next update picks it up again once it agrees). If the calendar ticker fails, or
more than `max_skipped` tickers do, the whole update is refused rather than written.
"""
import math

import numpy as np


class UpdateError(ValueError):
    """The download cannot be appended safely; the stored file is left as it was."""


def extend(dates, tickers, prices, src_dates, src_tickers, src_prices, proxy="SPY", max_return_gap=0.005,
           max_move=0.5, min_overlap=3, max_skipped=5, unbounded=("^VIX",), skip=()):
    """dates/tickers/prices: the stored history (T x N, NaN for no price). src_*: a recent window from the source,
    starting before the last stored date. Returns (rows, notes): rows = [(date, [one value per stored ticker])] to
    append after the last stored date, only for days on which `proxy` traded. notes: one line per ticker left blank.
    A day's move above `max_move` leaves the ticker blank, except for `unbounded` ones (the VIX can rise 100% in a day).
    Tickers in `skip` always get blanks."""
    prices = np.asarray(prices, dtype=float)
    src = np.asarray(src_prices, dtype=float)
    if proxy not in src_tickers or proxy not in tickers:
        raise UpdateError(f"the download has no {proxy}, which defines the trading calendar")
    if list(src_dates) != sorted(set(src_dates)):
        raise UpdateError("the download's dates are not strictly increasing")
    col = {t: j for j, t in enumerate(src_tickers)}
    p = src[:, col[proxy]]
    keep = [i for i in range(len(src_dates)) if np.isfinite(p[i])]       # drop index-only rows (holidays for stocks)
    if not keep:
        raise UpdateError(f"the download has no prices for {proxy}; the source may be down or blocking requests")
    s_dates = [src_dates[i] for i in keep]
    src = src[keep]
    last = dates[-1]
    new = [d for d in s_dates if d > last]
    notes = []
    if not new:
        return [], ["nothing new: the download ends on " + (s_dates[-1] if s_dates else "no trading day")]
    row = {d: i for i, d in enumerate(dates)}
    shared = [d for d in s_dates if d in row]
    if len(shared) < min_overlap + 1:
        raise UpdateError(f"the download overlaps the stored history on {len(shared)} days; "
                          f"at least {min_overlap + 1} are needed to check it")

    out = np.full((len(new), len(tickers)), np.nan)
    srow = {d: i for i, d in enumerate(s_dates)}
    skipped = []
    for j, t in enumerate(tickers):
        if t in skip:
            continue
        if t not in col:
            notes.append(f"{t}: not in the download, left blank")
            continue
        try:
            out[:, j] = _one(t, t == proxy, prices[:, j], src[:, col[t]], shared, new, row, srow, max_return_gap,
                             math.inf if t in unbounded else max_move, min_overlap, notes)
        except UpdateError as e:
            if t == proxy:
                raise
            skipped.append(t)
            notes.append(f"{e}; left blank")
    if len(skipped) > max_skipped:
        raise UpdateError(f"{len(skipped)} tickers disagree with the stored history ({', '.join(skipped)}); "
                          "the download looks wrong")
    return [(d, list(out[i])) for i, d in enumerate(new)], notes


def _one(t, is_proxy, stored_col, s, shared, new, row, srow, max_return_gap, max_move, min_overlap, notes):
    """The new values for one ticker, or UpdateError if its download disagrees with the stored history."""
    out = np.full(len(new), np.nan)
    stored = np.array([stored_col[row[d]] for d in shared])
    theirs = np.array([s[srow[d]] for d in shared])
    both = np.isfinite(stored) & np.isfinite(theirs)
    pairs = [(k - 1, k) for k in range(1, len(shared)) if both[k - 1] and both[k]]
    for a, b in pairs:
        gap = abs(stored[b] / stored[a] - theirs[b] / theirs[a])
        if gap > max_return_gap:
            raise UpdateError(f"{t}: on {shared[b]} the download's return differs from the stored one by "
                              f"{gap:.2%}; check for a split or a changed ticker before updating")
    if is_proxy and len(pairs) < min_overlap:
        raise UpdateError(f"{t}: only {len(pairs)} overlapping returns to check the download against")
    anchors = [k for k in range(len(shared)) if both[k]]
    if not anchors:
        if np.isfinite(s[[srow[d] for d in new]]).any():
            notes.append(f"{t}: no day with a price in both, new prices left blank")
        return out
    a = anchors[-1]
    base, ref = stored[a], theirs[a]
    prev = base
    for i, d in enumerate(new):
        v = s[srow[d]]
        if not np.isfinite(v):
            continue
        out[i] = base * v / ref
        if abs(out[i] / prev - 1.0) > max_move:
            raise UpdateError(f"{t}: {out[i] / prev - 1.0:+.0%} on {d}, too large to store unchecked")
        prev = out[i]
    return out


def format_row(date, values):
    """One CSV line in the stored file's format: blank for no price, at most 6 decimals."""
    return date + "," + ",".join("" if not math.isfinite(v) else repr(round(float(v), 6)) for v in values)


def append_rows(path, rows):
    with open(path, "rb") as fh:
        fh.seek(-1, 2)
        newline = fh.read(1) != b"\n"
    with open(path, "a") as fh:
        if newline:
            fh.write("\n")
        for d, v in rows:
            fh.write(format_row(d, v) + "\n")

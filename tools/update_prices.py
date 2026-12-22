"""Append the latest daily closes to data/market_data/long_history_close.csv (run each trading evening by
.github/workflows/update-prices.yml, which then rebuilds and redeploys the public demo).

    pip install yfinance
    PYTHONPATH=python_reference python3 tools/update_prices.py [--dry-run]

Downloads the last few weeks for every ticker in the file and appends the days after its last date (qre.data.update
explains how, and what it refuses). Today's row is added only after 16:30 New York time, so an intraday price is never
stored as a close. Exit code 0 if the file was updated or was already current, 1 if the download was refused.
With GITHUB_OUTPUT set, writes updated=true|false and last=<date> for the workflow.
"""
import argparse
import datetime as dt
import os
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))

from qre.data import hardening as hd          # noqa: E402
from qre.data import update as up             # noqa: E402

PATH = os.path.join(ROOT, "data", "market_data", "long_history_close.csv")
#Never updated. PARA: since late October 2026 the symbol returns another security's prices (from $0.42 to $0.02);
#Paramount's history before then stays in the file.
SKIP = ("PARA",)


def download(tickers, start):
    import yfinance as yf
    df = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="column", threads=True)
    close = df["Close"]
    dates = [d.strftime("%Y-%m-%d") for d in close.index]
    cols = [t for t in tickers if t in close.columns]
    return dates, cols, close[cols].to_numpy(dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report what would be appended, change nothing")
    a = ap.parse_args()
    table = hd.load_price_csv(PATH)
    last = dt.date.fromisoformat(table.dates[-1])
    start = (last - dt.timedelta(days=21)).isoformat()                  # about two weeks of overlap to check against
    dates, cols, prices = download(table.tickers, start)
    now = dt.datetime.now(ZoneInfo("America/New_York"))
    if now.time() < dt.time(16, 30):                                     # today's close is not final yet
        cut = [i for i, d in enumerate(dates) if d < now.date().isoformat()]
        dates, prices = [dates[i] for i in cut], prices[cut]
    try:
        rows, notes = up.extend(table.dates, table.tickers, table.prices, dates, cols, prices, skip=SKIP)
    except up.UpdateError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    for n in notes:
        print("note:", n)
    if rows and not a.dry_run:
        up.append_rows(PATH, rows)
        hd.load_price_csv(PATH)                                          # the file still parses
    newest = rows[-1][0] if rows else table.dates[-1]
    print(f"{'would append' if a.dry_run else 'appended'} {len(rows)} day(s); prices now end on {newest}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"updated={'true' if rows and not a.dry_run else 'false'}\nlast={newest}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 41: fit implied-volatility surfaces to the stored option chains and save them for the app.

    python3 tools/fit_surfaces.py            # data/options/<T>_chain.csv + data/rates -> data/surfaces/<T>.json

The chains come from tools/fetch_data.py (Yahoo Finance) and stay out of git; the fitted surfaces (a few numbers
per expiry) are small and committed, so the hosted demo has them. Prints each slice's fit.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python_reference"))
from qre.models import surface as sf  # noqa: E402

TICKERS = ("SPY", "QQQ", "AAPL")


def main():
    out_dir = os.path.join(ROOT, "data", "surfaces")
    os.makedirs(out_dir, exist_ok=True)
    rates = os.path.join(ROOT, "data", "rates", "treasury_par_yields.csv")
    for t in TICKERS:
        path = os.path.join(ROOT, "data", "options", f"{t}_chain.csv")
        if not os.path.exists(path):
            print(f"{t}: no chain at {path}; run tools/fetch_data.py", file=sys.stderr)
            continue
        rows = list(csv.DictReader(open(path)))
        spot, asof = float(rows[0]["spot"]), rows[0]["asof"]
        curve = sf.treasury_curve(rates, asof) if os.path.exists(rates) else None
        surf, stats, _ = sf.fit_surface(t, rows, spot, asof, curve=curve)
        j = surf.to_json()
        j["k_range"] = surf.k_range
        j["fit"] = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()} for s in stats]
        j["arbitrage"] = sf.check(surf)
        j["rates_from"] = curve[0] if curve else "put-call parity"
        with open(os.path.join(out_dir, f"{t}.json"), "w") as fh:
            json.dump(j, fh, indent=1)
            fh.write("\n")
        used = [s for s in stats if s["used"]]
        print(f"{t}: {len(used)} of {len(stats)} expiries, as of {asof}; median error "
              f"{100 * sorted(s['rmse_vol'] for s in used)[len(used) // 2]:.2f} vol points; arbitrage {j['arbitrage']}")


if __name__ == "__main__":
    main()

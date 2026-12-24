"""Phase 15: run the Phase 14 engine on a portfolio and read its report back as plain data.

The C++ qre_run is used when it is built (seconds for all eight models); otherwise the Python engine runs in-process
(minutes for the GARCH family, so the app defaults to the fast models in that case). Either way the engine writes the
standard report files into a scratch directory, and this module parses them, so the app shows exactly what qre_run
would write to disk.
"""
import csv
import os
import shutil
import subprocess
import tempfile

from qre.engine import config as cf
from qre.engine import engine as en
from qre.engine import report as rp
from qre.web.data import REPO_ROOT, write_price_csv

ALL_MODELS = ["historical", "parametric", "ewma", "fhs", "garch", "fhs_garch", "garch_t", "garch_evt"]
FAST_MODELS = ["historical", "parametric", "ewma", "fhs"]
DEFAULT_QRE_RUN = os.path.join(REPO_ROOT, "build", "apps", "qre_run")


def find_qre_run(path=None):
    for p in (path, os.environ.get("QRE_RUN"), DEFAULT_QRE_RUN):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _f(x):
    return None if x in ("", None) else float(x)


def run_risk(dates, tickers, prices, weights, confidence=(0.99, 0.975), models=None, combination="equal",
             window=250, burn=100, qre_run=None, keep_dir=None, timeout=None, nice=0, regimes="auto", factors=None):
    """Returns a dict with next_day, backtest and forecast series, plus which engine ran. nice > 0 runs the C++
    engine at a lower CPU priority (Phase 26 jobs, so interactive requests stay quick)."""
    models = list(models or ALL_MODELS)
    work = keep_dir or tempfile.mkdtemp(prefix="qre_web_")
    os.makedirs(work, exist_ok=True)
    try:
        data = os.path.join(work, "prices.csv")
        write_price_csv(data, dates, tickers, prices)
        weights_txt = ", ".join(f"{t}={w!r}" for t, w in zip(tickers, weights))
        out = os.path.join(work, "report")
        fpath = None
        if factors is not None:                      # Phase 34: (dates, names, T x K returns)
            from qre.web.factors import write_csv
            fpath = os.path.join(work, "factors.csv")
            write_csv(fpath, *factors)
        text = (f"data = {data}\nweights = {weights_txt}\nconfidence = {', '.join(repr(c) for c in confidence)}\n"
                f"window = {window}\nmodels = {', '.join(models)}\ncombination = {combination}\n"
                f"burn = {burn}\n" + (f"regimes = {regimes}\n" if regimes else "")
                + (f"factors = {fpath}\nfactor_split = sequential\n" if fpath else "")
                + ("dependence = on\n" if len(tickers) > 1 else "") + f"output = {out}\n")
        conf_path = os.path.join(work, "run.conf")
        with open(conf_path, "w") as fh:
            fh.write(text)
        exe = find_qre_run(qre_run)
        if exe:
            lower = (lambda: os.nice(nice)) if nice and hasattr(os, "nice") else None
            proc = subprocess.run([exe, "--config", conf_path], capture_output=True, text=True, timeout=timeout,
                                  preexec_fn=lower)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or "qre_run failed")
            engine = "C++ (qre_run)"
        else:
            cfg = cf.parse_config(text)
            rp.write_report(en.run_engine(cfg, 1), out)
            engine = "Python reference"
        return {"engine": engine, "models": models, **read_report(out, confidence)}
    finally:
        if keep_dir is None:
            shutil.rmtree(work, ignore_errors=True)


def read_report(out, confidence):
    nxt = _rows(os.path.join(out, "next_day.csv"))
    summ = _rows(os.path.join(out, "backtest_summary.csv"))
    res = {"next_day": [], "backtest": [], "forecasts": {}}
    for r in nxt:
        res["next_day"].append({"confidence": float(r["confidence"]), "model": r["model"], "var": float(r["var"]),
                                "es": float(r["es"]), "weight": float(r["weight"])})
    for r in summ:
        res["backtest"].append({"confidence": float(r["confidence"]), "model": r["model"], "n_obs": int(r["n_obs"]),
                                "breaches": int(r["breaches"]), "expected": float(r["expected"]),
                                "kupiec_p": float(r["kupiec_p"]), "christoffersen_p": float(r["christoffersen_p"]),
                                "traffic_light": r["traffic_light"], "z2": float(r["z2"]),
                                "mean_fz0": float(r["mean_fz0"])})
    res["regime"] = read_regime(out)
    res["factors"] = read_factors(out)
    res["dependence"] = read_dependence(out)
    for c in confidence:
        tag = "%g" % (100 * c)
        rows = _rows(os.path.join(out, f"forecasts_{tag}.csv"))
        res["forecasts"][tag] = {"dates": [r["date"] for r in rows], "loss": [float(r["loss"]) for r in rows],
                                 "combined_var": [_f(r["combined_var"]) for r in rows],
                                 "combined_es": [_f(r["combined_es"]) for r in rows]}
    return res


def read_regime(out):
    """Phase 32: the regime report (regime.csv, regime_path.csv), or None when the run had no regimes."""
    if not os.path.exists(os.path.join(out, "regime.csv")):
        return None
    from qre.models.hmm import NAMES
    rows = _rows(os.path.join(out, "regime.csv"))
    k = len(rows)
    states = [{"name": NAMES[k][i], "mean": float(r["mean"]), "vol": float(r["vol"]), "vol_annual": float(r["vol_annual"]),
               "prob_now": float(r["prob_now"]), "expected_days": _f(r["expected_days"]),
               "ahead": [float(r[f"p{h}"]) for h in range(1, 6)], "to": [float(r[f"to_{j}"]) for j in range(k)]}
              for i, r in enumerate(rows)]
    path = _rows(os.path.join(out, "regime_path.csv"))
    return {"k": k, "states": states, "loglik": float(rows[0]["loglik"]), "bic": float(rows[0]["bic"]),
            "iterations": int(rows[0]["iterations"]),
            "path": {"dates": [r["date"] for r in path], "probs": [[float(r[f"p{j}"]) for j in range(k)] for r in path],
                     "viterbi": [int(r["viterbi"]) for r in path]}}


def read_factors(out):
    """Phase 34: the factor report (factors.csv, factor_betas.csv), or None when the run had no factors."""
    if not os.path.exists(os.path.join(out, "factors.csv")):
        return None
    from qre.web.factors import NAMES
    rows = {r["factor"]: r for r in _rows(os.path.join(out, "factors.csv"))}
    meta = ("specific", "total", "alpha", "r2", "days")
    facs = [{"factor": k, "label": NAMES.get(k, k), "beta": float(r["beta"]), "t_stat": float(r["t_stat"]),
             "contribution": float(r["contribution"]), "share": float(r["share"])}
            for k, r in rows.items() if k not in meta]
    betas = _rows(os.path.join(out, "factor_betas.csv"))
    return {"factors": facs, "specific_share": float(rows["specific"]["share"]), "total_var": float(rows["total"]["contribution"]),
            "alpha": float(rows["alpha"]["beta"]), "r2": float(rows["r2"]["beta"]), "days": int(rows["days"]["beta"]),
            "assets": [{"asset": b["asset"], "beta": {k["factor"]: float(b[k["factor"]]) for k in facs}} for b in betas]}


def read_dependence(out):
    """Phase 35: dependence.csv (pairs of holdings, the weighted portfolio row, the day counts), or None."""
    path = os.path.join(out, "dependence.csv")
    if not os.path.exists(path):
        return None
    keys = ["corr_all", "corr_calm", "corr_stress", "tau", "lambda_05", "lambda_10"]
    pairs, avg, days = [], None, {}
    for r in _rows(path):
        if r["a"] == "days":
            days = dict(x.split("=") for x in (r["b"], r["corr_all"], r["corr_calm"]))
        elif r["a"] == "portfolio":
            avg = {k: float(r[k]) for k in keys}
        else:
            pairs.append({"a": r["a"], "b": r["b"], **{k: float(r[k]) for k in keys}})
    return {"pairs": pairs, "avg": avg, "stress_days": int(days.get("stress", 0)), "calm_days": int(days.get("calm", 0))}

"""Phase 14 reference: writes the same files as cpp/include/qre/engine/report.hpp (same columns, same %.15g numbers)."""
import math
import os

from qre.engine.config import canonical
from qre.engine.engine import VERSION, is_clean


def _g(x):
    return "%.15g" % x


def _tag(c):
    return "%g" % (100.0 * c)


def write_report(r, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cfg, k, burn = r.config, len(r.config.models), r.config.burn
    with open(os.path.join(out_dir, "backtest_summary.csv"), "w") as summ, \
            open(os.path.join(out_dir, "next_day.csv"), "w") as nxt:
        summ.write("confidence,model,n_obs,breaches,expected,breach_rate,kupiec_p,christoffersen_p,conditional_p,"
                   "traffic_light,z2,mean_fz0\n")
        nxt.write("confidence,model,var,es,weight\n")
        for cr in r.results:
            with open(os.path.join(out_dir, f"forecasts_{_tag(cr.confidence)}.csv"), "w") as fc:
                fc.write("date,loss" + "".join(f",{m}_var,{m}_es" for m in cfg.models) + ",combined_var,combined_es\n")
                for d, row in enumerate(r.rows):
                    line = f"{r.dates[row]},{_g(r.loss[d])}" + "".join(
                        f",{_g(cr.var[d, j])},{_g(cr.es[d, j])}" for j in range(k))
                    line += f",{_g(cr.combined_var[d - burn])},{_g(cr.combined_es[d - burn])}" if d >= burn else ",,"
                    fc.write(line + "\n")
            for j, s in enumerate(cr.summaries):
                name = cfg.models[j] if j < k else "combined"
                summ.write(f"{_g(cr.confidence)},{name},{s.n_obs},{s.n_breaches},{_g((1 - cr.confidence) * s.n_obs)},"
                           f"{_g(s.breach_rate)},{_g(s.kupiec_p)},{_g(s.christoffersen_p)},{_g(s.cc_p)},"
                           f"{s.traffic_light},{_g(s.z2)},{_g(cr.mean_fz0[j])}\n")
            for j in range(k):
                nxt.write(f"{_g(cr.confidence)},{cfg.models[j]},{_g(cr.next_var[j])},{_g(cr.next_es[j])},"
                          f"{_g(cr.next_weights[j])}\n")
            nxt.write(f"{_g(cr.confidence)},combined,{_g(cr.next_combined[0])},{_g(cr.next_combined[1])},1\n")
    if r.regime is not None:                         # Phase 32
        f = r.regime
        ahead = f.next_probs(5)
        n = f.filtered.shape[0]
        with open(os.path.join(out_dir, "regime.csv"), "w") as rg:
            rg.write("regime,mean,vol,vol_annual,prob_now,expected_days,p1,p2,p3,p4,p5"
                     + "".join(f",to_{j}" for j in range(f.k)) + ",loglik,bic,iterations\n")
            for i in range(f.k):
                d = 1.0 - f.A[i, i]
                rg.write(f"{i},{_g(f.mu[i])},{_g(f.sigma[i])},{_g(f.sigma[i] * math.sqrt(252.0))},{_g(f.filtered[-1, i])},"
                         f"{_g(1.0 / d) if d > 0 else 'inf'}" + "".join(f",{_g(ahead[h, i])}" for h in range(5))
                         + "".join(f",{_g(f.A[i, j])}" for j in range(f.k))
                         + f",{_g(f.loglik)},{_g(f.bic(n))},{f.iterations}\n")
        with open(os.path.join(out_dir, "regime_path.csv"), "w") as rp:
            rp.write("date" + "".join(f",p{j}" for j in range(f.k)) + ",viterbi\n")
            for t in range(n):
                rp.write(r.dates[t + 1] + "".join(f",{_g(f.filtered[t, j])}" for j in range(f.k))
                         + f",{int(r.regime_path[t])}\n")
    if r.factors is not None:                        # Phase 34
        f = r.factors
        with open(os.path.join(out_dir, "factors.csv"), "w") as fo:
            fo.write("factor,beta,t_stat,contribution,share\n")
            for k, n in enumerate(f.names):
                fo.write(f"{n},{_g(f.beta[k])},{_g(f.t_stat[k])},{_g(f.contrib[k])},{_g(f.contrib[k] / f.total_var)}\n")
            fo.write(f"specific,,,{_g(f.specific_var)},{_g(f.specific_var / f.total_var)}\n")
            fo.write(f"total,,,{_g(f.total_var)},1\n")
            fo.write(f"alpha,{_g(f.alpha)},,,\nr2,{_g(f.r2)},,,\ndays,{len(r.factor_days)},,,\n")
        with open(os.path.join(out_dir, "factor_betas.csv"), "w") as fb:
            fb.write("asset" + "".join(f",{n}" for n in f.names) + "\n")
            for j, a in enumerate(r.tickers):
                fb.write(a + "".join(f",{_g(f.asset_beta[j, k])}" for k in range(len(f.names))) + "\n")
    if r.dependence is not None:                     # Phase 35
        d = r.dependence
        keys = ["corr_all", "corr_calm", "corr_stress", "tau", "lambda_05", "lambda_10"]
        with open(os.path.join(out_dir, "dependence.csv"), "w") as dp:
            dp.write("a,b," + ",".join(keys) + "\n")
            for p in d.pairs:
                dp.write(f"{p['a']},{p['b']}," + ",".join(_g(p[k]) for k in keys) + "\n")
            dp.write("portfolio,weighted," + ",".join(_g(d.avg[k]) for k in keys) + "\n")
            dp.write(f"days,stress={d.stress_days},calm={d.calm_days},threshold={_g(d.threshold)},,,,\n")
    filled = int(sum(r.quality.internal_missing))
    with open(os.path.join(out_dir, "manifest.txt"), "w") as man:
        man.write(f"qre_version = {VERSION}\n[config]\n{canonical(cfg)}[data]\nfnv1a64 = {r.data_hash:016x}\n"
                  f"bytes = {r.data_bytes}\ndates = {r.dates[0]} .. {r.dates[-1]} ({len(r.dates)} rows)\n"
                  f"tickers = {', '.join(r.tickers)}\n"
                  f"weights = {', '.join(f'{t}={_g(w)}' for t, w in zip(r.tickers, r.weights))}\n"
                  f"quality = {'clean' if is_clean(r.quality) else 'dirty'} ({filled} internal gaps filled)\n"
                  f"[run]\nbacktest_days = {r.rows.size}\nevaluation_days = {r.rows.size - burn} "
                  f"(first {burn} days only build scores)\nfirst_evaluated = {r.dates[r.rows[burn]]}\n")
    with open(os.path.join(out_dir, "run_log.txt"), "w") as log:
        log.write("".join(f"{key} = {_g(v) if isinstance(v, float) else v}\n" for key, v in r.timings.items()))

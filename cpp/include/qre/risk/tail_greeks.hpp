#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "qre/autodiff/aad.hpp"
#include "qre/core/exceptions.hpp"
#include "qre/risk/options.hpp"
//Phase 40: sensitivities of an option book's full-revaluation VaR and ES to every input, by AAD
//(mirrors python_reference/qre/risk/tail_greeks.py, which derives the estimator's derivative)
//  es_spot[j] = dES/dS_j, es_vol[k] = dES/dsigma_k (per 1.00 of vol), es_qty[k] = dES/dq_k, es_rate = dES/dr;
//  the same for VaR. sum_k q_k es_qty[k] = ES exactly (Euler: ES is homogeneous of degree 1 in the quantities).
//Only the tail scenarios and the two order statistics need a gradient: each is recorded on the tape above the
//shared inputs, swept back to them with its weight and rewound, so the tape never holds more than one scenario.
namespace qre::risk::options{
    struct TailGreeks{
        double var = 0.0, es = 0.0;
        int tail_days = 0;
        Eigen::VectorXd var_spot, es_spot;      //per underlying
        Eigen::VectorXd var_vol, es_vol;        //per position (0 for shares)
        Eigen::VectorXd var_qty, es_qty;        //per position
        double var_rate = 0.0, es_rate = 0.0;
    };

    namespace tail_detail{
        using autodiff::Var;
        inline Var bs_value_ad(const Var& spot, double strike, const Var& rate, const Var& vol, double time, Kind kind){
            if(kind == Kind::Stock) return spot;
            if(time <= 0.0) return kind == Kind::Call ? autodiff::max0(spot - strike) : autodiff::max0(strike - spot);
            const double st = std::sqrt(time);
            const Var sq = vol * st;
            const Var d1 = (autodiff::log(spot / strike) + (rate + 0.5 * vol * vol) * time) / sq;
            const Var d2 = d1 - sq;
            const Var disc = strike * autodiff::exp(-rate * time);
            if(kind == Kind::Call) return spot * autodiff::ncdf(d1) - disc * autodiff::ncdf(d2);
            return disc * autodiff::ncdf(-d2) - spot * autodiff::ncdf(-d1);
        }

        //ret: log return per underlying (nullptr = none); scale: implied-vol factor per underlying (nullptr = 1)
        inline Var book_value_ad(const Book& book, const std::vector<Var>& S, const std::vector<Var>& vols,
                                 const std::vector<Var>& q, const Var& rate, double dt, const double* ret, const double* scale){
            Var total;
            bool first = true;
            for(std::size_t k = 0; k < book.size(); ++k){
                const auto& p = book[k];
                const auto j = static_cast<std::size_t>(p.underlying);
                const Var s = ret ? S[j] * std::exp(ret[j]) : S[j];
                const Var v = p.kind == Kind::Stock ? q[k] * s
                            : q[k] * bs_value_ad(s, p.strike, rate, vols[k] * (scale ? scale[j] : 1.0), p.expiry - dt, p.kind);
                total = first ? v : total + v;
                first = false;
            }
            return total;
        }
    }

    //returns: n x m log returns over the horizon; vol_rel: empty, n x 1 or n x m implied-vol factors
    inline TailGreeks tail_greeks(const Book& book, const Eigen::VectorXd& spots, double rate, const Eigen::MatrixXd& returns,
                                  double confidence, const Eigen::MatrixXd& vol_rel = Eigen::MatrixXd(), int horizon_days = 1){
        using autodiff::Var;
        const Eigen::Index n = returns.rows(), m = spots.size();
        validate(book, m);
        if(!(confidence > 0.5 && confidence < 1.0)) throw InvalidInputError("confidence must be between 0.5 and 1");
        if(n < 2) throw InvalidInputError("need at least two scenarios");
        const Eigen::VectorXd losses = -pnl_full(book, spots, rate, returns, vol_rel, horizon_days);
        std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
        std::iota(order.begin(), order.end(), Eigen::Index{0});
        std::stable_sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b){ return losses(a) < losses(b); });
        const double h = static_cast<double>(n - 1) * confidence;
        const auto lo = static_cast<std::size_t>(std::floor(h));
        const std::size_t hi = std::min(lo + 1, static_cast<std::size_t>(n - 1));
        const double f = h - static_cast<double>(lo);
        TailGreeks out;
        out.var = losses(order[lo]) + f * (losses(order[hi]) - losses(order[lo]));
        std::vector<std::pair<Eigen::Index, double>> w_es, w_var;
        double sum = 0.0;
        for(Eigen::Index i = 0; i < n; ++i) if(losses(i) >= out.var){ w_es.push_back({i, 0.0}); sum += losses(i); }
        out.tail_days = static_cast<int>(w_es.size());
        out.es = sum / static_cast<double>(w_es.size());
        for(auto& x : w_es) x.second = 1.0 / static_cast<double>(w_es.size());
        w_var.push_back({order[lo], 1.0 - f});
        if(f > 0.0) w_var.push_back({order[hi], f});

        //implied-vol factors per scenario and underlying
        Eigen::MatrixXd scale;
        if(vol_rel.size()) scale = vol_rel.cols() == 1 ? Eigen::MatrixXd(vol_rel.replicate(1, m)) : vol_rel;
        const double dt = horizon_days / kTradingDays;
        const std::size_t P = book.size();
        auto run = [&](const std::vector<std::pair<Eigen::Index, double>>& weights, Eigen::VectorXd& g_spot,
                       Eigen::VectorXd& g_vol, Eigen::VectorXd& g_qty, double& g_rate){
            autodiff::Tape tape;
            std::vector<Var> S, vols, q;
            for(Eigen::Index j = 0; j < m; ++j) S.push_back(tape.variable(spots(j)));
            for(const auto& p : book) vols.push_back(tape.variable(p.kind == Kind::Stock ? 0.0 : p.vol));
            for(const auto& p : book) q.push_back(tape.variable(p.quantity));
            const Var r = tape.variable(rate);
            const Var base = tail_detail::book_value_ad(book, S, vols, q, r, 0.0, nullptr, nullptr);
            const std::size_t mark = tape.size();
            tape.clear_adjoints();
            std::vector<double> ret(static_cast<std::size_t>(m)), sc(static_cast<std::size_t>(m));
            for(const auto& [i, wi] : weights){
                for(Eigen::Index j = 0; j < m; ++j){
                    ret[static_cast<std::size_t>(j)] = returns(i, j);
                    if(scale.size()) sc[static_cast<std::size_t>(j)] = scale(i, j);
                }
                //L_i = base - V_i, recorded above the mark: the sweep down to the mark leaves the adjoints of base
                //and the inputs (all below it) accumulating over the scenarios
                const Var v = tail_detail::book_value_ad(book, S, vols, q, r, dt, ret.data(), scale.size() ? sc.data() : nullptr);
                const Var L = base - v;
                tape.accumulate(L, mark, wi);
                tape.rewind(mark);
            }
            //one sweep from the last shared node down to the inputs
            tape.propagate(mark - 1, 0);
            g_spot.resize(m); g_vol.resize(static_cast<Eigen::Index>(P)); g_qty.resize(static_cast<Eigen::Index>(P));
            for(Eigen::Index j = 0; j < m; ++j) g_spot(j) = tape.adjoint(S[static_cast<std::size_t>(j)]);
            for(std::size_t k = 0; k < P; ++k){
                g_vol(static_cast<Eigen::Index>(k)) = book[k].kind == Kind::Stock ? 0.0 : tape.adjoint(vols[k]);
                g_qty(static_cast<Eigen::Index>(k)) = tape.adjoint(q[k]);
            }
            g_rate = tape.adjoint(r);
        };
        run(w_es, out.es_spot, out.es_vol, out.es_qty, out.es_rate);
        run(w_var, out.var_spot, out.var_vol, out.var_qty, out.var_rate);
        return out;
    }
}

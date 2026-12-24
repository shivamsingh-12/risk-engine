#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
//Phase 35: do the holdings fall together? Python reference: python_reference/qre/risk/dependence.py
//Per pair: Pearson correlation on every day, on calm days (the portfolio's volatility over the 21 days before at or
//below its median) and on turbulent days (at or above its 80th percentile; days are split by the recent past, never
//by the day's own return, which would bias the correlation); Kendall's tau-b; empirical lower-tail dependence C_n(q, q) / q
//at q = 5% and 10% from pseudo-observations rank / (n + 1) with average ranks for ties. Portfolio summary: the
//|w_i w_j|-weighted averages.
namespace qre::risk::dependence{
    struct Pair{ std::string a, b; double corr_all, corr_calm, corr_stress, tau, lambda_05, lambda_10; };
    struct Result{
        std::vector<Pair> pairs;
        double corr_all = 0, corr_calm = 0, corr_stress = 0, tau = 0, lambda_05 = 0, lambda_10 = 0;   //weighted averages
        int stress_days = 0, calm_days = 0;
        double threshold = 0;
    };

    namespace detail{
        inline double corr(const std::vector<double>& x, const std::vector<double>& y){
            const double n = static_cast<double>(x.size());
            double mx = 0, my = 0;
            for(std::size_t t = 0; t < x.size(); ++t){ mx += x[t]; my += y[t]; }
            mx /= n; my /= n;
            double sxy = 0, sxx = 0, syy = 0;
            for(std::size_t t = 0; t < x.size(); ++t){
                const double a = x[t] - mx, b = y[t] - my;
                sxy += a * b; sxx += a * a; syy += b * b;
            }
            const double den = std::sqrt(sxx * syy);
            return den > 0 ? sxy / den : 0.0;
        }
        inline double quantile(std::vector<double> s, double q){
            std::sort(s.begin(), s.end());
            const double h = static_cast<double>(s.size() - 1) * q;
            const auto lo = static_cast<std::size_t>(std::floor(h));
            const std::size_t hi = std::min(lo + 1, s.size() - 1);
            return s[lo] + (h - static_cast<double>(lo)) * (s[hi] - s[lo]);
        }
        //average ranks, 1-based (scipy.stats.rankdata)
        inline std::vector<double> ranks(const std::vector<double>& x){
            std::vector<std::size_t> idx(x.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b){ return x[a] < x[b]; });
            std::vector<double> r(x.size());
            for(std::size_t i = 0; i < idx.size();){
                std::size_t j = i;
                while(j + 1 < idx.size() && x[idx[j + 1]] == x[idx[i]]) ++j;
                const double avg = 0.5 * static_cast<double>(i + j) + 1.0;
                for(std::size_t k = i; k <= j; ++k) r[idx[k]] = avg;
                i = j + 1;
            }
            return r;
        }
        //Kendall's tau-b, the obvious O(n^2) count: (P - Q) / sqrt((P + Q + Tx)(P + Q + Ty)), pairs tied in both left
        //out. Kept as the reference the fast version is tested against.
        inline double kendall_tau_b_naive(const std::vector<double>& x, const std::vector<double>& y){
            long long P = 0, Q = 0, tx = 0, ty = 0;
            for(std::size_t i = 0; i < x.size(); ++i)
                for(std::size_t j = i + 1; j < x.size(); ++j){
                    const double dx = x[i] - x[j], dy = y[i] - y[j];
                    if(dx == 0 && dy == 0) continue;
                    if(dx == 0){ ++tx; continue; }
                    if(dy == 0){ ++ty; continue; }
                    if((dx > 0) == (dy > 0)) ++P; else ++Q;
                }
            const double den = std::sqrt(static_cast<double>(P + Q + tx) * static_cast<double>(P + Q + ty));
            return den > 0 ? static_cast<double>(P - Q) / den : 0.0;
        }

        //Kendall's tau-b in O(n log n) (Knight 1966): sort by (x, y), count the pairs a merge sort on y has to swap
        //(discordant pairs), and correct for ties: tau_b = (n0 - n1 - n2 + n3 - 2 swaps) / sqrt((n0 - n1)(n0 - n2))
        //with n0 all pairs, n1 pairs tied in x, n2 tied in y, n3 tied in both. Experiment 40: the O(n^2) count made
        //the dependence step cost 0.65 s for 25 holdings.
        inline double kendall_tau_b(const std::vector<double>& x, const std::vector<double>& y){
            const std::size_t n = x.size();
            if(n < 2) return 0.0;
            std::vector<std::size_t> idx(n);
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b){ return x[a] < x[b] || (x[a] == x[b] && y[a] < y[b]); });
            auto pairs_in_runs = [](const std::vector<double>& v){
                long long total = 0, run = 1;
                for(std::size_t i = 1; i <= v.size(); ++i){
                    if(i < v.size() && v[i] == v[i - 1]) ++run;
                    else{ total += run * (run - 1) / 2; run = 1; }
                }
                return total;
            };
            std::vector<double> xs(n), ys(n);
            for(std::size_t i = 0; i < n; ++i){ xs[i] = x[idx[i]]; ys[i] = y[idx[i]]; }
            const long long n1 = pairs_in_runs(xs);
            long long n3 = 0, run = 1;
            for(std::size_t i = 1; i <= n; ++i){
                if(i < n && xs[i] == xs[i - 1] && ys[i] == ys[i - 1]) ++run;
                else{ n3 += run * (run - 1) / 2; run = 1; }
            }
            //bottom-up merge sort of ys, counting strict inversions
            long long swaps = 0;
            std::vector<double> buf(n);
            for(std::size_t width = 1; width < n; width *= 2){
                for(std::size_t lo = 0; lo < n; lo += 2 * width){
                    const std::size_t mid = std::min(lo + width, n), hi = std::min(lo + 2 * width, n);
                    std::size_t i = lo, j = mid, k = lo;
                    while(i < mid && j < hi){
                        if(ys[j] < ys[i]){ swaps += static_cast<long long>(mid - i); buf[k++] = ys[j++]; }
                        else buf[k++] = ys[i++];
                    }
                    while(i < mid) buf[k++] = ys[i++];
                    while(j < hi) buf[k++] = ys[j++];
                }
                ys.swap(buf);
            }
            const long long n2 = pairs_in_runs(ys);
            const long long n0 = static_cast<long long>(n) * static_cast<long long>(n - 1) / 2;
            const double den = std::sqrt(static_cast<double>(n0 - n1) * static_cast<double>(n0 - n2));
            return den > 0 ? static_cast<double>(n0 - n1 - n2 + n3 - 2 * swaps) / den : 0.0;
        }
    }

    //R: T x N daily returns; w: N weights
    inline Result analyze(const Eigen::MatrixXd& R, const Eigen::VectorXd& w, const std::vector<std::string>& tickers){
        const Eigen::Index T = R.rows(), N = R.cols();
        if(N < 2) throw InvalidInputError("need at least two holdings");
        if(T < 100 || !R.allFinite()) throw InvalidInputError("need at least 100 finite days");
        std::vector<double> port(static_cast<std::size_t>(T));
        for(Eigen::Index t = 0; t < T; ++t) port[static_cast<std::size_t>(t)] = R.row(t).dot(w);
        Result out;
        std::vector<double> vol(static_cast<std::size_t>(T), 0.0), v;
        for(Eigen::Index t = 21; t < T; ++t){
            double m = 0;
            for(Eigen::Index k = t - 21; k < t; ++k) m += port[static_cast<std::size_t>(k)];
            m /= 21.0;
            double ss = 0;
            for(Eigen::Index k = t - 21; k < t; ++k){ const double d = port[static_cast<std::size_t>(k)] - m; ss += d * d; }
            vol[static_cast<std::size_t>(t)] = std::sqrt(ss / 20.0);
            v.push_back(vol[static_cast<std::size_t>(t)]);
        }
        const double hi = detail::quantile(v, 0.80), mid = detail::quantile(v, 0.50);
        out.threshold = hi;
        std::vector<std::vector<double>> col(static_cast<std::size_t>(N)), u(static_cast<std::size_t>(N));
        for(Eigen::Index j = 0; j < N; ++j){
            auto& c = col[static_cast<std::size_t>(j)];
            c.resize(static_cast<std::size_t>(T));
            for(Eigen::Index t = 0; t < T; ++t) c[static_cast<std::size_t>(t)] = R(t, j);
            u[static_cast<std::size_t>(j)] = detail::ranks(c);
            for(double& x : u[static_cast<std::size_t>(j)]) x /= static_cast<double>(T + 1);
        }
        std::vector<std::size_t> stress, calm;
        for(std::size_t t = 21; t < port.size(); ++t){
            if(vol[t] >= hi) stress.push_back(t);
            if(vol[t] <= mid) calm.push_back(t);
        }
        out.stress_days = static_cast<int>(stress.size());
        out.calm_days = static_cast<int>(calm.size());
        auto subset = [](const std::vector<double>& x, const std::vector<std::size_t>& idx){
            std::vector<double> s; s.reserve(idx.size());
            for(std::size_t i : idx) s.push_back(x[i]);
            return s;
        };
        double wsum = 0;
        for(Eigen::Index i = 0; i < N; ++i)
            for(Eigen::Index j = i + 1; j < N; ++j){
                const auto& x = col[static_cast<std::size_t>(i)];
                const auto& y = col[static_cast<std::size_t>(j)];
                Pair p{tickers[static_cast<std::size_t>(i)], tickers[static_cast<std::size_t>(j)], detail::corr(x, y),
                       detail::corr(subset(x, calm), subset(y, calm)), detail::corr(subset(x, stress), subset(y, stress)),
                       detail::kendall_tau_b(x, y), 0.0, 0.0};
                for(int k = 0; k < 2; ++k){
                    const double q = k == 0 ? 0.05 : 0.10;
                    int c = 0;
                    for(Eigen::Index t = 0; t < T; ++t)
                        c += u[static_cast<std::size_t>(i)][static_cast<std::size_t>(t)] <= q && u[static_cast<std::size_t>(j)][static_cast<std::size_t>(t)] <= q;
                    (k == 0 ? p.lambda_05 : p.lambda_10) = static_cast<double>(c) / (static_cast<double>(T) * q);
                }
                const double ww = std::abs(w(i) * w(j));
                wsum += ww;
                out.corr_all += ww * p.corr_all; out.corr_calm += ww * p.corr_calm; out.corr_stress += ww * p.corr_stress;
                out.tau += ww * p.tau; out.lambda_05 += ww * p.lambda_05; out.lambda_10 += ww * p.lambda_10;
                out.pairs.push_back(std::move(p));
            }
        if(wsum > 0){
            out.corr_all /= wsum; out.corr_calm /= wsum; out.corr_stress /= wsum;
            out.tau /= wsum; out.lambda_05 /= wsum; out.lambda_10 /= wsum;
        }
        return out;
    }
}

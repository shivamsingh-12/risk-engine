#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
//Phase 32: market regimes from a Gaussian hidden Markov model. Python reference: python_reference/qre/models/hmm.py
//Daily returns come from one of K normals N(mu_k, sigma_k^2); the hidden regime is a Markov chain with transition
//matrix A. Baum-Welch with scaled forward-backward (Rabiner 1989), a deterministic start (all means at the sample
//mean, variances at the sample variance x 0.35 / 1.5 / 4 for three regimes, 0.5 / 3 for two; 0.95 on A's diagonal),
//a variance floor of 1e-4 x the sample variance, and regimes ordered by volatility (calm first). No randomness: the
//Python reference follows the same path to the same parameters.
//Regime-aware VaR/ES: tomorrow's loss is a mixture of N(-mu_k, sigma_k^2) weighted by tomorrow's regime probabilities;
//VaR by 200 bisection steps, ES in closed form (E[L 1{L >= v}] = m (1 - Phi(a)) + s phi(a), a = (v - m) / s).
namespace qre::models::hmm{
    struct Fit{
        int k = 0;
        Eigen::VectorXd pi, mu, sigma;
        Eigen::MatrixXd A;                      //A(i, j) = P(s_t = j | s_{t-1} = i)
        double loglik = 0.0;
        int iterations = 0;
        bool converged = false;
        Eigen::MatrixXd filtered;               //T x K, P(s_t | r_1..r_t)
        Eigen::MatrixXd smoothed;               //T x K, P(s_t | r_1..r_T)

        int n_params() const { return (k - 1) + k * (k - 1) + 2 * k; }
        double bic(std::size_t n) const { return -2.0 * loglik + n_params() * std::log(static_cast<double>(n)); }
        //P(s_{T+h}) for h = 1..H, one row each
        Eigen::MatrixXd next_probs(int h) const {
            Eigen::MatrixXd out(h, k);
            Eigen::RowVectorXd p = filtered.row(filtered.rows() - 1);
            for(int i = 0; i < h; ++i){ p = p * A; out.row(i) = p; }
            return out;
        }
        double expected_days(int s) const {
            const double d = 1.0 - A(s, s);
            return d > 0.0 ? 1.0 / d : std::numeric_limits<double>::infinity();
        }
    };

    namespace detail{
        inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;
        inline double npdf(double x, double mu, double sigma){
            const double z = (x - mu) / sigma;
            return std::exp(-0.5 * z * z) / (sigma * std::sqrt(2.0 * 3.14159265358979323846));
        }
        inline double phi_c(double a){ return 0.5 * std::erfc(a / std::sqrt(2.0)); }   //1 - Phi(a)
        inline const std::vector<double>& spread(int k){
            static const std::vector<double> s1{1.0}, s2{0.5, 3.0}, s3{0.35, 1.5, 4.0};
            if(k == 1) return s1;
            if(k == 2) return s2;
            if(k == 3) return s3;
            throw InvalidInputError("k must be 1, 2 or 3");
        }

        struct FB{ Eigen::MatrixXd B, alpha, beta; Eigen::VectorXd c; };
        inline FB forward_backward(const std::vector<double>& x, const Eigen::VectorXd& pi, const Eigen::MatrixXd& A,
                                   const Eigen::VectorXd& mu, const Eigen::VectorXd& sigma){
            const auto T = static_cast<Eigen::Index>(x.size());
            const Eigen::Index K = mu.size();
            FB f{Eigen::MatrixXd(T, K), Eigen::MatrixXd(T, K), Eigen::MatrixXd(T, K), Eigen::VectorXd(T)};
            for(Eigen::Index t = 0; t < T; ++t)
                for(Eigen::Index j = 0; j < K; ++j) f.B(t, j) = npdf(x[static_cast<std::size_t>(t)], mu(j), sigma(j));
            Eigen::RowVectorXd a = pi.transpose().cwiseProduct(f.B.row(0));
            f.c(0) = a.sum();
            f.alpha.row(0) = a / f.c(0);
            for(Eigen::Index t = 1; t < T; ++t){
                a = f.B.row(t).cwiseProduct(f.alpha.row(t - 1) * A);
                f.c(t) = a.sum();
                f.alpha.row(t) = a / f.c(t);
            }
            f.beta.row(T - 1).setOnes();
            for(Eigen::Index t = T - 2; t >= 0; --t){
                const Eigen::VectorXd next = f.B.row(t + 1).cwiseProduct(f.beta.row(t + 1)).transpose();
                f.beta.row(t) = (A * next).transpose() / f.c(t + 1);
            }
            return f;
        }
    }

    inline Fit fit(const std::vector<double>& x, int k = 3, int max_iter = 1000, double tol = 1e-8){
        const auto& spread = detail::spread(k);
        const auto T = static_cast<Eigen::Index>(x.size());
        if(T < 10 * k) throw InvalidInputError("need at least 10 returns per regime");
        double m = 0.0;
        for(double r : x){ if(!std::isfinite(r)) throw InvalidInputError("returns must be finite"); m += r; }
        m /= static_cast<double>(T);
        double v = 0.0;
        for(double r : x) v += (r - m) * (r - m);
        v /= static_cast<double>(T);
        if(!(v > 1e-20)) throw InvalidInputError("the returns do not vary");      //rounding leaves a constant series a tiny variance
        const double floor = 1e-4 * v;
        Eigen::VectorXd mu = Eigen::VectorXd::Constant(k, m), sigma(k), pi = Eigen::VectorXd::Constant(k, 1.0 / k);
        for(int j = 0; j < k; ++j) sigma(j) = std::sqrt(v * spread[static_cast<std::size_t>(j)]);
        Eigen::MatrixXd A = k > 1 ? Eigen::MatrixXd::Constant(k, k, 0.05 / (k - 1)) : Eigen::MatrixXd::Ones(1, 1);
        if(k > 1) A.diagonal().setConstant(0.95);
        double prev = -std::numeric_limits<double>::infinity();
        Fit out;
        out.k = k;
        int it = 0;
        for(it = 1; it <= max_iter; ++it){
            const detail::FB f = detail::forward_backward(x, pi, A, mu, sigma);
            const double ll = f.c.array().log().sum();
            const Eigen::MatrixXd gamma = f.alpha.cwiseProduct(f.beta);
            const Eigen::MatrixXd next = f.B.bottomRows(T - 1).cwiseProduct(f.beta.bottomRows(T - 1)).array().colwise()
                                         / f.c.tail(T - 1).array();
            const Eigen::MatrixXd xi = A.cwiseProduct(f.alpha.topRows(T - 1).transpose() * next);
            pi = gamma.row(0).transpose();
            const Eigen::VectorXd g = gamma.topRows(T - 1).colwise().sum().transpose();
            A = xi.array().colwise() / g.array();
            A = A.array().colwise() / A.rowwise().sum().array();
            const Eigen::VectorXd w = gamma.colwise().sum().transpose();
            for(int j = 0; j < k; ++j){
                double s = 0.0;
                for(Eigen::Index t = 0; t < T; ++t) s += gamma(t, j) * x[static_cast<std::size_t>(t)];
                mu(j) = s / w(j);
                double q = 0.0;
                for(Eigen::Index t = 0; t < T; ++t){ const double d = x[static_cast<std::size_t>(t)] - mu(j); q += gamma(t, j) * d * d; }
                sigma(j) = std::sqrt(std::max(q / w(j), floor));
            }
            if(std::abs(ll - prev) <= tol * std::max(1.0, std::abs(ll))){ out.converged = true; break; }
            prev = ll;
        }
        out.iterations = std::min(it, max_iter);
        std::vector<int> order(static_cast<std::size_t>(k));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b){ return sigma(a) < sigma(b); });
        out.mu.resize(k); out.sigma.resize(k); out.pi.resize(k); out.A.resize(k, k);
        for(int i = 0; i < k; ++i){
            const int oi = order[static_cast<std::size_t>(i)];
            out.mu(i) = mu(oi); out.sigma(i) = sigma(oi); out.pi(i) = pi(oi);
            for(int j = 0; j < k; ++j) out.A(i, j) = A(oi, order[static_cast<std::size_t>(j)]);
        }
        const detail::FB f = detail::forward_backward(x, out.pi, out.A, out.mu, out.sigma);
        out.loglik = f.c.array().log().sum();
        out.filtered = f.alpha;
        out.smoothed = f.alpha.cwiseProduct(f.beta);
        return out;
    }

    //the fit with the lowest BIC among 2 and 3 regimes
    inline Fit choose(const std::vector<double>& x, int max_iter = 1000, double tol = 1e-8){
        Fit a = fit(x, 2, max_iter, tol), b = fit(x, 3, max_iter, tol);
        return b.bic(x.size()) < a.bic(x.size()) ? b : a;
    }

    inline std::vector<int> viterbi(const std::vector<double>& x, const Fit& f){
        const auto T = static_cast<Eigen::Index>(x.size());
        const int K = f.k;
        auto lg = [](double p){ return std::log(std::max(p, 1e-300)); };
        Eigen::VectorXd d(K);
        for(int j = 0; j < K; ++j) d(j) = lg(f.pi(j)) + lg(detail::npdf(x[0], f.mu(j), f.sigma(j)));
        Eigen::MatrixXi back = Eigen::MatrixXi::Zero(T, K);
        for(Eigen::Index t = 1; t < T; ++t){
            Eigen::VectorXd nd(K);
            for(int j = 0; j < K; ++j){
                int best = 0;
                double bv = d(0) + lg(f.A(0, j));
                for(int i = 1; i < K; ++i){ const double s = d(i) + lg(f.A(i, j)); if(s > bv){ bv = s; best = i; } }
                back(t, j) = best;
                nd(j) = bv + lg(detail::npdf(x[static_cast<std::size_t>(t)], f.mu(j), f.sigma(j)));
            }
            d = nd;
        }
        std::vector<int> path(static_cast<std::size_t>(T));
        Eigen::Index best;
        d.maxCoeff(&best);
        path.back() = static_cast<int>(best);
        for(Eigen::Index t = T - 1; t > 0; --t) path[static_cast<std::size_t>(t - 1)] = back(t, path[static_cast<std::size_t>(t)]);
        return path;
    }

    struct VarEs{ double var; double es; };

    //VaR and ES of a loss that is N(-mu_k, sigma_k^2) with probability w_k
    inline VarEs mixture_var_es(const Eigen::VectorXd& w, const Eigen::VectorXd& mu, const Eigen::VectorXd& sigma,
                                double confidence){
        if(!(confidence > 0.0 && confidence < 1.0)) throw InvalidInputError("confidence must be in (0, 1)");
        const Eigen::Index K = w.size();
        const double tail = 1.0 - confidence;
        auto exceed = [&](double v){
            double s = 0.0;
            for(Eigen::Index j = 0; j < K; ++j) s += w(j) * detail::phi_c((v + mu(j)) / sigma(j));
            return s;
        };
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for(Eigen::Index j = 0; j < K; ++j){ lo = std::min(lo, -mu(j) - 40.0 * sigma(j)); hi = std::max(hi, -mu(j) + 40.0 * sigma(j)); }
        for(int i = 0; i < 200; ++i){
            const double mid = 0.5 * (lo + hi);
            if(exceed(mid) > tail) lo = mid; else hi = mid;
        }
        const double v = 0.5 * (lo + hi);
        double es = 0.0;
        for(Eigen::Index j = 0; j < K; ++j){
            const double m = -mu(j), s = sigma(j), a = (v - m) / s;
            es += w(j) * (m * detail::phi_c(a) + s * std::exp(-0.5 * a * a) * detail::kInvSqrt2Pi);
        }
        return VarEs{v, es / tail};
    }

    //the engine's regime model: fit on the window, then tomorrow's loss as a mixture over tomorrow's regimes
    inline VarEs hmm_var_es(const std::vector<double>& portfolio_returns, double confidence, int k = 2){
        const Fit f = fit(portfolio_returns, k);
        return mixture_var_es(f.next_probs(1).row(0).transpose(), f.mu, f.sigma, confidence);
    }
}

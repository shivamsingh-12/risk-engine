#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
#include "qre/optimization/nelder_mead.hpp"
//Phase 41: raw SVI implied-variance slices and a surface built from them
//(mirrors python_reference/qre/models/surface.py, which explains quotes -> forward -> implied vols -> SVI)
//  w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + s^2) ),   k = ln(K / F),  w = sigma^2 T
//Quasi-explicit fit: for fixed (m, s) the model is linear in (a, b rho, b), solved by weighted least squares, so
//Nelder-Mead only searches (m, ln s). Penalties keep b >= 0, |rho| < 1, w >= 0, the butterfly condition g >= 0
//and (against the previous expiry) total variance non-decreasing in T, all over the quoted range of k.
namespace qre::models::svi{
    struct Params{
        double a = 0.0, b = 0.0, rho = 0.0, m = 0.0, s = 0.1;
        double w(double k) const { const double y = k - m; return a + b * (rho * y + std::sqrt(y * y + s * s)); }
        double dw(double k) const { const double y = k - m; return b * (rho + y / std::sqrt(y * y + s * s)); }
        double d2w(double k) const { const double y = k - m, q = y * y + s * s; return b * s * s / (q * std::sqrt(q)); }
        //Gatheral's density condition: the implied density is non-negative where g >= 0
        double g(double k) const {
            const double v = w(k), w1 = dw(k), w2 = d2w(k);
            const double t = 1.0 - k * w1 / (2.0 * v);
            return t * t - w1 * w1 / 4.0 * (1.0 / v + 0.25) + w2 / 2.0;
        }
    };

    struct Fit{ Params p; double rmse = 0.0; double objective = 0.0; };

    namespace detail{
        //weighted least squares for (a, d, c) in w = a + d y + c z
        inline Params inner(double m, double s, const Eigen::VectorXd& k, const Eigen::VectorXd& w, const Eigen::VectorXd& wt){
            const Eigen::Index n = k.size();
            Eigen::MatrixXd X(n, 3);
            Eigen::VectorXd y(n);
            for(Eigen::Index i = 0; i < n; ++i){
                const double sw = std::sqrt(wt(i)), d = k(i) - m;
                X(i, 0) = sw; X(i, 1) = sw * d; X(i, 2) = sw * std::sqrt(d * d + s * s);
                y(i) = sw * w(i);
            }
            const Eigen::Vector3d c = X.colPivHouseholderQr().solve(y);
            Params p;
            p.m = m; p.s = s; p.a = c(0);
            p.b = std::max(c(2), 1e-12);
            p.rho = std::clamp(c(1) / p.b, -0.999, 0.999);
            return p;
        }

        inline double penalty(const Params& p, const std::vector<double>& grid, const std::vector<double>* prev_w){
            double pen = 0.0;
            if(p.b < 0) pen += -p.b;
            if(std::abs(p.rho) >= 1) pen += std::abs(p.rho) - 0.999;
            const double min_w = p.a + p.b * p.s * std::sqrt(std::max(1.0 - p.rho * p.rho, 0.0));
            if(min_w < 0) pen += -min_w;
            double gneg = 0.0, cal = 0.0, mean_prev = 0.0;
            for(std::size_t i = 0; i < grid.size(); ++i){
                gneg += std::max(-p.g(grid[i]), 0.0);
                if(prev_w){ cal += std::max((*prev_w)[i] - p.w(grid[i]), 0.0); mean_prev += (*prev_w)[i]; }
            }
            pen += gneg / static_cast<double>(grid.size());
            if(prev_w) pen += cal / std::max(mean_prev, 1e-12);
            return pen;
        }
    }

    //k: log-moneyness, w: total variance, wt: weights (empty = 1); prev: the previous expiry's fit, or nullptr
    inline Fit fit(const Eigen::VectorXd& k, const Eigen::VectorXd& w, Eigen::VectorXd wt = Eigen::VectorXd(),
                   const Params* prev = nullptr){
        const Eigen::Index n = k.size();
        if(n < 5 || w.size() != n) throw InvalidInputError("SVI needs at least 5 quotes, as many variances as strikes");
        if(wt.size() == 0) wt = Eigen::VectorXd::Ones(n);
        if(wt.size() != n || (wt.array() < 0).any()) throw InvalidInputError("weights must be non-negative, one per quote");
        std::vector<double> grid(41), prev_w;
        const double lo = k.minCoeff(), hi = k.maxCoeff();
        for(int i = 0; i < 41; ++i) grid[static_cast<std::size_t>(i)] = lo + (hi - lo) * i / 40.0;
        if(prev) for(double g : grid) prev_w.push_back(prev->w(g));
        const double scale = (wt.array() * w.array() * w.array()).sum() + 1e-300;
        auto params = [&](const Eigen::VectorXd& x){ return detail::inner(x(0), std::exp(x(1)), k, w, wt); };
        auto obj = [&](const Eigen::VectorXd& x){
            const Params p = params(x);
            double sse = 0.0;
            for(Eigen::Index i = 0; i < n; ++i){ const double r = p.w(k(i)) - w(i); sse += wt(i) * r * r; }
            return sse / scale + detail::penalty(p, grid, prev ? &prev_w : nullptr);
        };
        const double starts[4][2] = {{0.0, std::log(0.1)}, {-0.1, std::log(0.2)}, {0.05, std::log(0.05)}, {-0.2, std::log(0.4)}};
        optimization::MinimizeResult best{Eigen::VectorXd(), std::numeric_limits<double>::infinity(), 0, false};
        for(const auto& s0 : starts){
            Eigen::VectorXd x0(2);
            x0 << s0[0], s0[1];
            const auto r = optimization::nelder_mead(obj, x0, 0.1, 1e-10, 1e-14, 3000);
            if(r.fx < best.fx) best = r;
        }
        Fit out;
        out.p = params(best.x);
        out.objective = best.fx;
        double sse = 0.0;
        for(Eigen::Index i = 0; i < n; ++i){ const double r = out.p.w(k(i)) - w(i); sse += wt(i) * r * r; }
        out.rmse = std::sqrt(sse / wt.sum());
        return out;
    }

    //A surface: one SVI slice per expiry (T increasing), total variance linear in T at fixed k between them
    struct Surface{
        std::vector<double> T, F;
        std::vector<Params> slices;

        double total_variance(double k, double t) const{
            if(slices.empty()) throw InvalidInputError("the surface has no slices");
            if(t <= T.front()) return slices.front().w(k) * t / T.front();
            if(t >= T.back()) return slices.back().w(k) * t / T.back();
            const auto i = static_cast<std::size_t>(std::upper_bound(T.begin(), T.end(), t) - T.begin()) - 1;
            const double f = (t - T[i]) / (T[i + 1] - T[i]);
            return (1.0 - f) * slices[i].w(k) + f * slices[i + 1].w(k);
        }
        double forward(double t) const{
            if(t <= T.front()) return F.front();
            if(t >= T.back()) return F.back();
            const auto i = static_cast<std::size_t>(std::upper_bound(T.begin(), T.end(), t) - T.begin()) - 1;
            return F[i] + (F[i + 1] - F[i]) * (t - T[i]) / (T[i + 1] - T[i]);
        }
        double vol(double strike, double t) const{
            if(!(strike > 0 && t > 0)) throw InvalidInputError("strike and maturity must be positive");
            return std::sqrt(std::max(total_variance(std::log(strike / forward(t)), t), 1e-12) / t);
        }
    };
}

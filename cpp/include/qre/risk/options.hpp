#pragma once
#include <array>
#include <cmath>
#include <optional>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
#include "qre/pricing/black_scholes.hpp"
#include "qre/risk/var_es.hpp"
//Phase 25: options in a portfolio. Greeks for a whole book, and VaR/ES by six methods
//(mirrors python_reference/qre/risk/options.py, which explains the methods)
//Units: quantity = shares, or options on one share each (a listed contract is 100); expiry and vol in years,
//annualized; one trading day = 1/252 year. VaR and ES are positive DOLLAR losses (not fractions)
namespace qre::risk::options{
    inline constexpr double kTradingDays = 252.0;

    enum class Kind {Call, Put, Stock};

    struct Position{
        Eigen::Index underlying;        //column in the spot and return arrays
        Kind kind;
        double quantity;                //negative = short
        double strike = 0.0;
        double expiry = 0.0;            //years
        double vol = 0.0;               //implied, annualized
    };
    using Book = std::vector<Position>;

    inline void validate(const Book& book, Eigen::Index n_underlyings){
        if(book.empty()) throw InvalidInputError("the book is empty");
        for(const auto& p : book){
            if(p.underlying < 0 || p.underlying >= n_underlyings) throw InvalidInputError("underlying out of range");
            if(!std::isfinite(p.quantity)) throw InvalidInputError("quantity must be finite");
            if(p.kind != Kind::Stock && !(p.strike > 0.0 && p.expiry > 0.0 && p.vol > 0.0))
                throw InvalidInputError("an option needs a positive strike, expiry and volatility");
        }
    }

    //Black-Scholes value; at or past expiry, the payoff
    inline double bs_value(double spot, double strike, double rate, double vol, double time, Kind kind){
        if(time <= 0.0) return kind == Kind::Call ? std::max(spot - strike, 0.0) : std::max(strike - spot, 0.0);
        return pricing::price(pricing::BSParams{spot, strike, rate, vol, time,
                                                kind == Kind::Call ? pricing::OptionType::Call : pricing::OptionType::Put});
    }

    //vol_scale: one factor per underlying multiplying every implied vol on it (empty = all 1); dt: years that pass
    inline double book_value(const Book& book, const Eigen::VectorXd& spots, double rate,
                             const Eigen::VectorXd& vol_scale = Eigen::VectorXd(), double dt = 0.0){
        double v = 0.0;
        for(const auto& p : book){
            const double s = spots(p.underlying);
            if(p.kind == Kind::Stock){ v += p.quantity * s; continue; }
            const double f = vol_scale.size() ? vol_scale(p.underlying) : 1.0;
            v += p.quantity * bs_value(s, p.strike, rate, p.vol * f, p.expiry - dt, p.kind);
        }
        return v;
    }

    struct Greeks{
        double value = 0.0;
        Eigen::VectorXd delta, dollar_delta, gamma, dollar_gamma;   //per underlying; dollar ones per unit return
        Eigen::VectorXd vega;                                       //dollars per 1 point (0.01) of implied vol
        double vega_total = 0.0;
        double theta_day = 0.0;                                     //dollars per trading day
    };

    inline Greeks book_greeks(const Book& book, const Eigen::VectorXd& spots, double rate){
        const Eigen::Index m = spots.size();
        validate(book, m);
        Greeks g;
        g.delta = Eigen::VectorXd::Zero(m); g.gamma = Eigen::VectorXd::Zero(m); g.vega = Eigen::VectorXd::Zero(m);
        for(const auto& p : book){
            if(p.kind == Kind::Stock){ g.delta(p.underlying) += p.quantity; continue; }
            const pricing::BSParams bp{spots(p.underlying), p.strike, rate, p.vol, p.expiry,
                                       p.kind == Kind::Call ? pricing::OptionType::Call : pricing::OptionType::Put};
            g.delta(p.underlying) += p.quantity * pricing::delta(bp);
            g.gamma(p.underlying) += p.quantity * pricing::gamma(bp);
            g.vega(p.underlying) += p.quantity * pricing::vega(bp) / 100.0;
            g.theta_day += p.quantity * pricing::theta(bp) / kTradingDays;
        }
        g.value = book_value(book, spots, rate);
        g.dollar_delta = g.delta.cwiseProduct(spots);
        g.dollar_gamma = g.gamma.cwiseProduct(spots.cwiseProduct(spots));
        g.vega_total = g.vega.sum();
        return g;
    }

    //Full revaluation: returns (n x m) log returns over the horizon; vol_rel empty, (n x 1) one factor per scenario,
    //or (n x m) per underlying
    inline Eigen::VectorXd pnl_full(const Book& book, const Eigen::VectorXd& spots, double rate, const Eigen::MatrixXd& returns,
                                    const Eigen::MatrixXd& vol_rel = Eigen::MatrixXd(), int horizon_days = 1){
        const Eigen::Index n = returns.rows(), m = spots.size();
        if(returns.cols() != m) throw InvalidInputError("returns need one column per underlying");
        if(vol_rel.size() && (vol_rel.rows() != n || (vol_rel.cols() != 1 && vol_rel.cols() != m)))
            throw InvalidInputError("vol_rel must be n x 1 or n x m");
        const double base = book_value(book, spots, rate), dt = horizon_days / kTradingDays;
        Eigen::VectorXd out(n);
        Eigen::VectorXd scale = Eigen::VectorXd::Ones(m);
        for(Eigen::Index i = 0; i < n; ++i){
            const Eigen::VectorXd s = spots.cwiseProduct(returns.row(i).transpose().array().exp().matrix());
            if(vol_rel.size()) scale = vol_rel.cols() == 1 ? Eigen::VectorXd::Constant(m, vol_rel(i, 0)) : Eigen::VectorXd(vol_rel.row(i).transpose());
            out(i) = book_value(book, s, rate, scale, dt) - base;
        }
        return out;
    }

    //Taylor approximation in simple returns x = e^r - 1: theta*h + delta$.x (+ 0.5 gamma$.x^2)
    inline Eigen::VectorXd pnl_delta_gamma(const Greeks& g, const Eigen::MatrixXd& returns, int horizon_days = 1, bool with_gamma = true){
        const Eigen::MatrixXd x = returns.array().exp() - 1.0;
        Eigen::VectorXd out = (x * g.dollar_delta).array() + g.theta_day * horizon_days;
        if(with_gamma) out += 0.5 * (x.array().square().matrix() * g.dollar_gamma);
        return out;
    }

    //Cumulants of P = c + d'x + 0.5 x'Gx, x ~ N(0, S), G diagonal: k1 = c + tr(GS)/2,
    //k_r = (r-1)!/2 tr((GS)^r) + r!/2 d'S(GS)^(r-2)d for r = 2, 3, 4
    inline std::array<double, 4> quadratic_cumulants(const Eigen::VectorXd& d, const Eigen::VectorXd& gamma,
                                                     const Eigen::MatrixXd& cov, double constant = 0.0){
        const Eigen::MatrixXd A = gamma.asDiagonal() * cov;
        std::array<double, 4> k{};
        k[0] = constant + 0.5 * A.trace();
        Eigen::MatrixXd Ar = Eigen::MatrixXd::Identity(d.size(), d.size());     //(GS)^(r-2)
        Eigen::MatrixXd Apow = A;                                                //(GS)^(r-1), raised to r below
        const double fact[] = {1.0, 1.0, 2.0, 6.0, 24.0};
        for(int r = 2; r <= 4; ++r){
            Apow = Apow * A;
            k[static_cast<std::size_t>(r - 1)] = fact[r - 1] / 2.0 * Apow.trace() + fact[r] / 2.0 * d.dot(cov * Ar * d);
            Ar = Ar * A;
        }
        return k;
    }

    struct CornishFisher{
        double var;
        double es;
        bool valid;             //false where the expansion stops increasing in the tail: then it means little
    };

    inline CornishFisher cornish_fisher_var_es(const std::array<double, 4>& k, double confidence, int n_grid = 400){
        detail::check_confidence(confidence);
        if(k[1] <= 0.0) return {-k[0], -k[0], true};
        const double sd = std::sqrt(k[1]), s = k[2] / (sd * sd * sd), ek = k[3] / (k[1] * k[1]), alpha = 1.0 - confidence;
        auto q = [&](double z){ return z + (z * z - 1) * s / 6 + (z * z * z - 3 * z) * ek / 24 - (2 * z * z * z - 5 * z) * s * s / 36; };
        double sum = 0.0, prev = -INFINITY;
        bool valid = true;
        for(int i = 0; i < n_grid; ++i){
            const double v = q(detail::normal_quantile((i + 0.5) / n_grid * alpha));
            if(i && !(v > prev)) valid = false;
            prev = v;
            sum += v;
        }
        return {-(k[0] + sd * q(detail::normal_quantile(alpha))), -(k[0] + sd * sum / n_grid), valid};
    }

    struct OptionRisk{
        Greeks greeks;
        VarEs delta_normal;
        CornishFisher delta_gamma_cf;
        std::optional<VarEs> hist_delta_gamma, hist_full, hist_full_vol, mc_full;
    };

    namespace detail{
        inline VarEs losses_var_es(const Eigen::VectorXd& pnl, double confidence){
            std::vector<double> l(static_cast<std::size_t>(pnl.size()));
            for(Eigen::Index i = 0; i < pnl.size(); ++i) l[static_cast<std::size_t>(i)] = -pnl(i);
            return var_es_from_losses(l, confidence);
        }
        //overlapping h-day sums (returns) or products (vol factors)
        inline Eigen::MatrixXd overlap(const Eigen::MatrixXd& x, int h, bool product){
            if(h == 1) return x;
            Eigen::MatrixXd out(x.rows() - h + 1, x.cols());
            for(Eigen::Index i = 0; i < out.rows(); ++i)
                out.row(i) = product ? Eigen::RowVectorXd(x.middleRows(i, h).colwise().prod()) : Eigen::RowVectorXd(x.middleRows(i, h).colwise().sum());
            return out;
        }
    }

    //cov: daily covariance of log returns; hist_returns: (N x m) daily log returns; hist_vol_rel: (N x 1) or (N x m)
    //relative changes of implied vol; draws: (n x m) standard normals for Monte Carlo (empty = no Monte Carlo)
    inline OptionRisk option_var_es(const Book& book, const Eigen::VectorXd& spots, double rate, double confidence,
                                    const Eigen::MatrixXd& cov, const Eigen::MatrixXd& hist_returns = Eigen::MatrixXd(),
                                    const Eigen::MatrixXd& hist_vol_rel = Eigen::MatrixXd(), int horizon_days = 1,
                                    const Eigen::MatrixXd& draws = Eigen::MatrixXd()){
        const Eigen::Index m = spots.size();
        if(cov.rows() != m || cov.cols() != m) throw InvalidInputError("cov must be m x m");
        if(!(confidence > 0.5 && confidence < 1.0)) throw InvalidInputError("confidence must be between 0.5 and 1");
        if(horizon_days < 1) throw InvalidInputError("horizon must be at least one day");
        OptionRisk out;
        out.greeks = book_greeks(book, spots, rate);
        const Greeks& g = out.greeks;
        const int h = horizon_days;
        const double th = g.theta_day * h, z = risk::detail::normal_quantile(confidence);
        const double sd = std::sqrt(std::max(g.dollar_delta.dot(cov * g.dollar_delta) * h, 0.0));
        constexpr double inv_sqrt_2pi = 0.39894228040143267794;
        out.delta_normal = {z * sd - th, sd * inv_sqrt_2pi * std::exp(-0.5 * z * z) / (1.0 - confidence) - th};
        out.delta_gamma_cf = cornish_fisher_var_es(quadratic_cumulants(g.dollar_delta, g.dollar_gamma, cov * h, th), confidence);
        if(hist_returns.size()){
            const Eigen::MatrixXd R = detail::overlap(hist_returns, h, false);
            out.hist_delta_gamma = detail::losses_var_es(pnl_delta_gamma(g, R, h), confidence);
            out.hist_full = detail::losses_var_es(pnl_full(book, spots, rate, R, Eigen::MatrixXd(), h), confidence);
            if(hist_vol_rel.size())
                out.hist_full_vol = detail::losses_var_es(pnl_full(book, spots, rate, R, detail::overlap(hist_vol_rel, h, true), h), confidence);
        }
        if(draws.size()){
            const Eigen::MatrixXd L = Eigen::LLT<Eigen::MatrixXd>(cov * h + 1e-18 * Eigen::MatrixXd::Identity(m, m)).matrixL();
            out.mc_full = detail::losses_var_es(pnl_full(book, spots, rate, draws * L.transpose(), Eigen::MatrixXd(), h), confidence);
        }
        return out;
    }

    //P&L if every underlying moves by the same simple return and implied vols shift by an absolute amount
    inline Eigen::MatrixXd payoff_grid(const Book& book, const Eigen::VectorXd& spots, double rate, const std::vector<double>& moves,
                                       const std::vector<double>& vol_shifts, int horizon_days = 0){
        const double base = book_value(book, spots, rate), dt = horizon_days / kTradingDays;
        Eigen::MatrixXd out(static_cast<Eigen::Index>(vol_shifts.size()), static_cast<Eigen::Index>(moves.size()));
        for(std::size_t a = 0; a < vol_shifts.size(); ++a){
            Book shifted = book;
            for(auto& p : shifted) if(p.kind != Kind::Stock) p.vol = std::max(p.vol + vol_shifts[a], 1e-4);
            for(std::size_t b = 0; b < moves.size(); ++b)
                out(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) =
                    book_value(shifted, spots * (1.0 + moves[b]), rate, Eigen::VectorXd(), dt) - base;
        }
        return out;
    }
}

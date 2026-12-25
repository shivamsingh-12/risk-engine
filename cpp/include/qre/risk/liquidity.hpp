#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
#include "qre/risk/var_es.hpp"
//Phase 42: liquidity-adjusted VaR and ES (mirrors python_reference/qre/risk/liquidity.py, which explains the model)
//  impact of selling Q dollars today: Y sigma sqrt(Q / ADV) Q, plus half the spread; at participation p of daily
//  volume over as many days as it takes: Y sigma sqrt(p) Q in total
//  risk while selling: normal, variance sum_k x_k' Sigma x_k over the days, x_k the dollars still held
//  LVaR = z sd + cost, LES = pdf(z)/(1-c) sd + cost; the participation rate that minimizes LES is the best liquidation
//  "immediate" is as fast as the market allows: no more than one day's volume a day (participation 1)
namespace qre::risk::liquidity{
    inline const std::vector<double>& default_participation(){
        static const std::vector<double> p{0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00};
        return p;
    }

    struct Row{ double participation; int days; double cost, var, es, lvar, les; };

    struct Result{
        double var = 0, es = 0, immediate_cost = 0, lvar_immediate = 0, les_immediate = 0;
        double best_participation = 0, lvar_best = 0, les_best = 0, cost_best = 0;
        int best_days = 0;
        Eigen::VectorXd cost_by_position;
        std::vector<Row> table;
    };

    //participation <= 0: as fast as possible, at most one day's volume a day
    inline double impact_cost(double value, double adv, double sigma, double y, double half_spread, double participation = 0.0){
        const double v = std::abs(value);
        const double p = participation <= 0.0 ? 1.0 : participation;
        const double frac = std::sqrt(std::min(p, v / adv));
        return y * sigma * frac * v + half_spread * v;
    }

    inline Result liquidity_risk(const Eigen::VectorXd& values, const Eigen::VectorXd& adv, const Eigen::MatrixXd& cov,
                                 double confidence = 0.99, double y = 1.0, double half_spread = 0.0002,
                                 const std::vector<double>& participations = default_participation()){
        const Eigen::Index n = values.size();
        if(adv.size() != n || cov.rows() != n || cov.cols() != n) throw InvalidInputError("one daily dollar volume and one covariance row per position");
        if((adv.array() <= 0.0).any() || !values.allFinite()) throw InvalidInputError("daily volumes must be positive and values finite");
        if(!(confidence > 0.5 && confidence < 1.0)) throw InvalidInputError("confidence must be between 0.5 and 1");
        const double z = risk::detail::normal_quantile(confidence);
        constexpr double inv_sqrt_2pi = 0.39894228040143267794;
        const double pdf_ratio = inv_sqrt_2pi * std::exp(-0.5 * z * z) / (1.0 - confidence);
        Result out;
        const double sd1 = std::sqrt(std::max(values.dot(cov * values), 0.0));
        out.var = z * sd1; out.es = pdf_ratio * sd1;
        out.cost_by_position.resize(n);
        for(Eigen::Index i = 0; i < n; ++i) out.cost_by_position(i) = impact_cost(values(i), adv(i), std::sqrt(cov(i, i)), y, half_spread);
        double best = std::numeric_limits<double>::infinity();
        std::vector<double> grid = participations;
        if(std::find(grid.begin(), grid.end(), 1.0) == grid.end()) grid.push_back(1.0);
        for(double p : grid){
            int days = 1;
            for(Eigen::Index i = 0; i < n; ++i) days = std::max(days, static_cast<int>(std::ceil(std::abs(values(i)) / (p * adv(i)) - 1e-12)));
            double var2 = 0.0, cost = 0.0;
            Eigen::VectorXd x(n);
            for(int k = 0; k < days; ++k){
                for(Eigen::Index i = 0; i < n; ++i){
                    const double left = std::max(std::abs(values(i)) - k * p * adv(i), 0.0);
                    x(i) = values(i) >= 0 ? left : -left;
                }
                var2 += x.dot(cov * x);
            }
            for(Eigen::Index i = 0; i < n; ++i) cost += impact_cost(values(i), adv(i), std::sqrt(cov(i, i)), y, half_spread, p);
            const double sd = std::sqrt(std::max(var2, 0.0));
            const Row r{p, days, cost, z * sd, pdf_ratio * sd, z * sd + cost, pdf_ratio * sd + cost};
            out.table.push_back(r);
            if(p == 1.0){ out.immediate_cost = cost; out.lvar_immediate = r.lvar; out.les_immediate = r.les; }
            if(r.les < best){
                best = r.les;
                out.best_participation = p; out.best_days = days; out.lvar_best = r.lvar; out.les_best = r.les; out.cost_best = cost;
            }
        }
        return out;
    }
}

#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
//Phase 34: where a portfolio's risk comes from, by factor. Python reference: python_reference/qre/risk/factors.py
//OLS of the portfolio's daily return on K factor returns (with an intercept), by Householder QR. The variance splits
//exactly into factor contributions c_k = beta_k (Sigma_f beta)_k (Euler) and the residuals' variance, every moment
//with ddof = 1 over the same days, so sum_k c_k + specific = the sample variance of the portfolio's returns.
namespace qre::risk::factors{
    struct Fit{
        std::vector<std::string> names;
        double alpha = 0.0;                 //daily
        Eigen::VectorXd beta, t_stat, contrib;
        double r2 = 0.0, total_var = 0.0, specific_var = 0.0;
        Eigen::MatrixXd asset_beta;         //N x K, when asset returns are given (else empty)
    };

    namespace detail{
        inline double sample_var(const Eigen::VectorXd& x){
            const double m = x.mean();
            return (x.array() - m).square().sum() / static_cast<double>(x.size() - 1);
        }
    }

    //each column minus its OLS projection on a constant and the columns before it (sequential split, Experiment 39)
    inline Eigen::MatrixXd orthogonalize(const Eigen::MatrixXd& F){
        const Eigen::Index T = F.rows();
        Eigen::MatrixXd G = F;
        for(Eigen::Index k = 1; k < F.cols(); ++k){
            Eigen::MatrixXd X(T, k + 1);
            X.col(0).setOnes();
            X.rightCols(k) = G.leftCols(k);
            const Eigen::VectorXd b = Eigen::HouseholderQR<Eigen::MatrixXd>(X).solve(Eigen::VectorXd(F.col(k)));
            G.col(k) = F.col(k) - X * b;
        }
        return G;
    }

    //y: T portfolio returns; F: T x K factor returns; assets (optional): T x N asset returns. sequential: split the
    //variance after orthogonalizing the factors in order (shares non-negative; the first factor keeps its meaning)
    inline Fit fit(const Eigen::VectorXd& y, const Eigen::MatrixXd& F_in, std::vector<std::string> names = {},
                   const Eigen::MatrixXd& assets = Eigen::MatrixXd(), bool sequential = false){
        const Eigen::MatrixXd& F = F_in;
        const Eigen::Index T = F.rows(), K = F.cols();
        if(y.size() != T) throw InvalidInputError("factor returns must have one row per portfolio return");
        if(T < K + 10) throw InvalidInputError("need at least ten more days than factors");
        if(!y.allFinite() || !F.allFinite()) throw InvalidInputError("returns must be finite");
        Eigen::MatrixXd X(T, K + 1);
        X.col(0).setOnes();
        X.rightCols(K) = F;
        const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> rank_check(X);
        if(rank_check.rank() < K + 1) throw InvalidInputError("the factors are collinear (or one does not vary)");
        if(sequential){
            const Eigen::MatrixXd G = orthogonalize(F_in);
            return fit(y, G, std::move(names), assets, false);
        }
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(X);
        const Eigen::VectorXd coef = qr.solve(y);
        const Eigen::VectorXd resid = y - X * coef;
        Fit f;
        if(names.empty()) for(Eigen::Index k = 0; k < K; ++k) names.push_back("f" + std::to_string(k));
        if(static_cast<Eigen::Index>(names.size()) != K) throw InvalidInputError("one name per factor");
        f.names = std::move(names);
        f.alpha = coef(0);
        f.beta = coef.tail(K);
        const Eigen::MatrixXd Fc = F.rowwise() - F.colwise().mean();
        const Eigen::MatrixXd Sf = (Fc.transpose() * Fc) / static_cast<double>(T - 1);
        f.contrib = f.beta.cwiseProduct(Sf * f.beta);
        f.specific_var = detail::sample_var(resid);
        f.total_var = detail::sample_var(y);
        f.r2 = f.total_var > 0.0 ? 1.0 - f.specific_var / f.total_var : 0.0;
        const double s2 = resid.squaredNorm() / static_cast<double>(T - K - 1);
        const Eigen::MatrixXd xtx_inv = (X.transpose() * X).inverse();
        f.t_stat.resize(K);
        for(Eigen::Index k = 0; k < K; ++k){
            const double se = std::sqrt(std::max(xtx_inv(k + 1, k + 1) * s2, 0.0));
            f.t_stat(k) = se > 0.0 ? f.beta(k) / se : 0.0;
        }
        if(assets.size() > 0){
            if(assets.rows() != T) throw InvalidInputError("asset returns must have one row per day");
            f.asset_beta.resize(assets.cols(), K);
            for(Eigen::Index j = 0; j < assets.cols(); ++j) f.asset_beta.row(j) = qr.solve(Eigen::VectorXd(assets.col(j))).tail(K).transpose();
        }
        return f;
    }
}

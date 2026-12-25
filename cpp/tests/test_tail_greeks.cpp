//Phase 40: VaR/ES sensitivities of an option book by AAD, against central differences and Euler's theorem
#include <gtest/gtest.h>
#include <random>
#include "qre/core/rng.hpp"
#include "qre/risk/tail_greeks.hpp"

using namespace qre::risk::options;

namespace{
    struct Fixture{
        Book book;
        Eigen::VectorXd spots{2};
        Eigen::MatrixXd R, vr;
        Fixture(){
            spots << 100.0, 50.0;
            qre::Rng rng(40);
            std::student_t_distribution<double> t(4.0);
            std::normal_distribution<double> z(0.0, 0.05);
            R.resize(250, 2); vr.resize(250, 1);
            for(int i = 0; i < 250; ++i){ R(i, 0) = 0.012 * t(rng.engine()); R(i, 1) = 0.015 * t(rng.engine()); vr(i, 0) = std::exp(z(rng.engine())); }
            book = {{0, Kind::Stock, 100.0}, {0, Kind::Put, -300.0, 95.0, 30.0 / 365, 0.25},
                    {1, Kind::Call, 200.0, 52.0, 60.0 / 365, 0.30}, {1, Kind::Stock, -50.0}};
        }
        std::pair<double, double> risk(const Book& b, const Eigen::VectorXd& s, double r, double c) const{
            const Eigen::VectorXd L = -pnl_full(b, s, r, R, vr, 1);
            const auto x = qre::risk::var_es_from_losses(std::vector<double>(L.data(), L.data() + L.size()), c);
            return {x.var, x.es};
        }
    };
}

TEST(TailGreeks, MatchCentralDifferences){
    const Fixture fx;
    for(double c : {0.95, 0.99}){
        const auto g = tail_greeks(fx.book, fx.spots, 0.03, fx.R, c, fx.vr, 1);
        const auto base = fx.risk(fx.book, fx.spots, 0.03, c);
        EXPECT_NEAR(g.var, base.first, 1e-9);
        EXPECT_NEAR(g.es, base.second, 1e-9);
        for(int j = 0; j < 2; ++j){
            Eigen::VectorXd up = fx.spots, dn = fx.spots;
            const double d = 1e-5 * fx.spots(j);
            up(j) += d; dn(j) -= d;
            const auto a = fx.risk(fx.book, up, 0.03, c), b = fx.risk(fx.book, dn, 0.03, c);
            EXPECT_NEAR(g.es_spot(j), (a.second - b.second) / (2 * d), 1e-4 * (1 + std::abs(g.es_spot(j))));
            EXPECT_NEAR(g.var_spot(j), (a.first - b.first) / (2 * d), 1e-4 * (1 + std::abs(g.var_spot(j))));
        }
        for(std::size_t k = 0; k < fx.book.size(); ++k){
            Book up = fx.book, dn = fx.book;
            if(fx.book[k].kind != Kind::Stock){
                const double d = 1e-5 * fx.book[k].vol;
                up[k].vol += d; dn[k].vol -= d;
                const auto a = fx.risk(up, fx.spots, 0.03, c), b = fx.risk(dn, fx.spots, 0.03, c);
                EXPECT_NEAR(g.es_vol(static_cast<Eigen::Index>(k)), (a.second - b.second) / (2 * d), 1e-3 * (1 + std::abs(g.es_vol(static_cast<Eigen::Index>(k)))));
            } else {
                EXPECT_EQ(g.es_vol(static_cast<Eigen::Index>(k)), 0.0);
            }
            up = fx.book; dn = fx.book;
            up[k].quantity += 1e-3; dn[k].quantity -= 1e-3;
            const auto a = fx.risk(up, fx.spots, 0.03, c), b = fx.risk(dn, fx.spots, 0.03, c);
            EXPECT_NEAR(g.es_qty(static_cast<Eigen::Index>(k)), (a.second - b.second) / 2e-3, 1e-5);
            EXPECT_NEAR(g.var_qty(static_cast<Eigen::Index>(k)), (a.first - b.first) / 2e-3, 1e-5);
        }
        const auto a = fx.risk(fx.book, fx.spots, 0.03 + 1e-6, c), b = fx.risk(fx.book, fx.spots, 0.03 - 1e-6, c);
        EXPECT_NEAR(g.es_rate, (a.second - b.second) / 2e-6, 1e-3 * (1 + std::abs(g.es_rate)));
    }
}

TEST(TailGreeks, EulerAllocationAddsUpToTheRisk){
    const Fixture fx;
    const auto g = tail_greeks(fx.book, fx.spots, 0.03, fx.R, 0.99, fx.vr, 1);
    double es = 0.0, var = 0.0;
    for(std::size_t k = 0; k < fx.book.size(); ++k){
        es += fx.book[k].quantity * g.es_qty(static_cast<Eigen::Index>(k));
        var += fx.book[k].quantity * g.var_qty(static_cast<Eigen::Index>(k));
    }
    EXPECT_NEAR(es, g.es, 1e-9 * g.es);
    EXPECT_NEAR(var, g.var, 1e-9 * g.var);
    EXPECT_EQ(g.tail_days, 3);                       //250 days at 99%: losses at or above the interpolated VaR
}

TEST(TailGreeks, SharesOnlyIsLinear){
    //a book of shares: L_i = -sum q S (e^r - 1), so dES/dq_k is the tail mean of -S_k (e^r_k - 1)
    Fixture fx;
    fx.book = {{0, Kind::Stock, 10.0}, {1, Kind::Stock, 20.0}};
    const auto g = tail_greeks(fx.book, fx.spots, 0.0, fx.R, 0.95);
    const Eigen::VectorXd L = -pnl_full(fx.book, fx.spots, 0.0, fx.R);
    double s0 = 0, s1 = 0;
    int n = 0;
    for(Eigen::Index i = 0; i < L.size(); ++i) if(L(i) >= g.var){ s0 += -fx.spots(0) * (std::exp(fx.R(i, 0)) - 1); s1 += -fx.spots(1) * (std::exp(fx.R(i, 1)) - 1); ++n; }
    EXPECT_NEAR(g.es_qty(0), s0 / n, 1e-12);
    EXPECT_NEAR(g.es_qty(1), s1 / n, 1e-12);
    EXPECT_EQ(g.es_vol(0), 0.0);
}

TEST(TailGreeks, RejectsBadInput){
    const Fixture fx;
    EXPECT_THROW(tail_greeks(fx.book, fx.spots, 0.0, fx.R, 1.0), qre::InvalidInputError);
    EXPECT_THROW(tail_greeks(fx.book, fx.spots, 0.0, fx.R.topRows(1), 0.99), qre::InvalidInputError);
    EXPECT_THROW(tail_greeks(Book{}, fx.spots, 0.0, fx.R, 0.99), qre::InvalidInputError);
}

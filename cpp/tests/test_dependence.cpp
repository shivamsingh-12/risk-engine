//Phase 35: calm and turbulent correlations, Kendall's tau-b and empirical tail dependence
#include <random>
#include <gtest/gtest.h>
#include "qre/engine/config.hpp"
#include "qre/risk/dependence.hpp"

namespace dep = qre::risk::dependence;

TEST(Dependence, KendallTauBAndRanksMatchHandWorkedCases){
    EXPECT_NEAR(dep::detail::kendall_tau_b({1, 2, 3, 4}, {1, 2, 3, 4}), 1.0, 1e-15);
    EXPECT_NEAR(dep::detail::kendall_tau_b({1, 2, 3, 4}, {4, 3, 2, 1}), -1.0, 1e-15);
    //x = 1 2 2 3, y = 1 3 2 4: P = 5, Q = 0, one pair tied in x only -> 5 / sqrt(6 * 5)
    EXPECT_NEAR(dep::detail::kendall_tau_b({1, 2, 2, 3}, {1, 3, 2, 4}), 5.0 / std::sqrt(30.0), 1e-15);
    const auto r = dep::detail::ranks({10, 20, 20, 5});
    EXPECT_EQ(r, (std::vector<double>{2.0, 3.5, 3.5, 1.0}));
}

TEST(Dependence, FastKendallMatchesTheObviousCount){
    std::mt19937_64 g(40);
    std::normal_distribution<double> z(0.0, 1.0);
    for(int trial = 0; trial < 200; ++trial){
        const std::size_t n = 2 + static_cast<std::size_t>(g() % 400);
        std::vector<double> x(n), y(n);
        for(std::size_t i = 0; i < n; ++i){
            x[i] = z(g);
            y[i] = 0.5 * x[i] + z(g);
            if(trial % 3 == 0){ x[i] = std::round(x[i] * 2); y[i] = std::round(y[i] * 2); }   //many ties
        }
        EXPECT_NEAR(dep::detail::kendall_tau_b(x, y), dep::detail::kendall_tau_b_naive(x, y), 1e-14) << trial;
    }
    EXPECT_EQ(dep::detail::kendall_tau_b({1, 1, 1}, {2, 3, 4}), 0.0);   //no variation in x
}

TEST(Dependence, IndependentHoldingsShowChanceLevelTails){
    std::mt19937_64 g(35);
    std::normal_distribution<double> z(0.0, 0.01);
    Eigen::MatrixXd R(4000, 2);
    for(Eigen::Index t = 0; t < R.rows(); ++t){ R(t, 0) = z(g); R(t, 1) = z(g); }
    const dep::Result d = dep::analyze(R, Eigen::Vector2d(0.5, 0.5), {"A", "B"});
    EXPECT_NEAR(d.corr_all, 0.0, 0.05);
    EXPECT_NEAR(d.lambda_05, 0.05, 0.03);                 //independence: a 5% day on both happens 5% of the time
    EXPECT_NEAR(d.corr_stress, 0.0, 0.15);                //turbulence by past volatility does not create a link (800 days: noise ~0.035)
    EXPECT_EQ(d.pairs.size(), 1u);
}

TEST(Dependence, CommonShocksOnRoughDaysShowUp){
    //a shared crash factor that only appears in turbulent stretches
    std::mt19937_64 g(7);
    std::normal_distribution<double> z(0.0, 1.0);
    Eigen::MatrixXd R(3000, 3);
    for(Eigen::Index t = 0; t < R.rows(); ++t){
        const bool rough = (t / 100) % 5 == 0;
        const double common = rough ? 0.02 * z(g) : 0.0;
        for(int j = 0; j < 3; ++j) R(t, j) = common + 0.008 * z(g);
    }
    const dep::Result d = dep::analyze(R, Eigen::Vector3d(1.0, 1.0, 1.0) / 3.0, {"A", "B", "C"});
    EXPECT_GT(d.corr_stress, d.corr_calm + 0.3);
    EXPECT_GT(d.lambda_05, 0.2);
    EXPECT_EQ(d.pairs.size(), 3u);
}

TEST(Dependence, BadInputsAndConfig){
    EXPECT_THROW(dep::analyze(Eigen::MatrixXd::Random(200, 1), Eigen::VectorXd::Ones(1), {"A"}), qre::InvalidInputError);
    EXPECT_THROW(dep::analyze(Eigen::MatrixXd::Random(50, 2), Eigen::VectorXd::Ones(2), {"A", "B"}), qre::InvalidInputError);
    EXPECT_TRUE(qre::engine::parse_config("data = x.csv\ndependence = on\n").dependence);
    EXPECT_THROW(qre::engine::parse_config("data = x.csv\ndependence = maybe\n"), qre::InvalidInputError);
}

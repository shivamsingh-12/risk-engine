//Phase 34: the factor breakdown
#include <random>
#include <gtest/gtest.h>
#include "qre/engine/config.hpp"
#include "qre/risk/factors.hpp"

namespace fx = qre::risk::factors;

namespace {
    struct Sim{ Eigen::MatrixXd F, A; };
    Sim simulate(Eigen::Index T, uint64_t seed){
        std::mt19937_64 g(seed);
        std::normal_distribution<double> z(0.0, 1.0);
        Sim s{Eigen::MatrixXd(T, 3), Eigen::MatrixXd(T, 3)};
        Eigen::Matrix3d B;
        B << 1.1, 0.2, 0.0,
             0.9, -0.3, 0.5,
             0.2, 0.0, 1.0;
        for(Eigen::Index t = 0; t < T; ++t){
            const double m = 0.01 * z(g);
            s.F(t, 0) = m;
            s.F(t, 1) = 0.3 * m + 0.006 * z(g);
            s.F(t, 2) = 0.004 * z(g);
            for(int j = 0; j < 3; ++j) s.A(t, j) = B.row(j).dot(s.F.row(t)) + 0.005 * z(g);
        }
        return s;
    }
}

TEST(Factors, RecoversBetasAndSplitsTheVarianceExactly){
    const Sim s = simulate(4000, 34);
    Eigen::Vector3d w(0.5, 0.3, 0.2);
    const Eigen::VectorXd y = s.A * w;
    const fx::Fit f = fx::fit(y, s.F, {"m", "s", "r"}, s.A);
    const Eigen::Vector3d truth = Eigen::Vector3d(0.5 * 1.1 + 0.3 * 0.9 + 0.2 * 0.2, 0.5 * 0.2 - 0.3 * 0.3, 0.3 * 0.5 + 0.2 * 1.0);
    for(int k = 0; k < 3; ++k) EXPECT_NEAR(f.beta(k), truth(k), 0.03);
    EXPECT_NEAR(f.contrib.sum() + f.specific_var, f.total_var, 1e-15);           //exact, not approximately
    EXPECT_GT(f.r2, 0.85);
    EXPECT_NEAR((w.transpose() * f.asset_beta).transpose().cwiseAbs().maxCoeff(), f.beta.cwiseAbs().maxCoeff(), 1e-12);
    for(int k = 0; k < 3; ++k) EXPECT_NEAR(w.dot(f.asset_beta.col(k)), f.beta(k), 1e-12);
    EXPECT_GT(std::abs(f.t_stat(0)), 50.0);
}

TEST(Factors, SequentialSplitKeepsTheFitAndHasNoNegativeShares){
    const Sim s = simulate(3000, 5);
    const Eigen::VectorXd y = s.A * Eigen::Vector3d(0.5, 0.3, 0.2);
    const fx::Fit e = fx::fit(y, s.F), q = fx::fit(y, s.F, {}, Eigen::MatrixXd(), true);
    EXPECT_NEAR(q.r2, e.r2, 1e-12);
    for(int k = 0; k < 3; ++k) EXPECT_GE(q.contrib(k), 0.0);
    EXPECT_NEAR(q.contrib.sum() + q.specific_var, q.total_var, 1e-15);
    EXPECT_NEAR(q.beta(0), fx::fit(y, s.F.leftCols(1)).beta(0), 1e-10);
    EXPECT_EQ(qre::engine::parse_config("data = x.csv\nfactor_split = sequential\n").factor_sequential, true);
    EXPECT_THROW(qre::engine::parse_config("data = x.csv\nfactor_split = shapley\n"), qre::InvalidInputError);
}

TEST(Factors, CollinearOrTooFewDaysAreRefused){
    const Sim s = simulate(200, 1);
    Eigen::MatrixXd F2(200, 2);
    F2.col(0) = s.F.col(0);
    F2.col(1) = 2.0 * s.F.col(0);
    EXPECT_THROW(fx::fit(s.A.col(0), F2), qre::InvalidInputError);
    EXPECT_THROW(fx::fit(s.A.col(0).head(12), s.F.topRows(12)), qre::InvalidInputError);
    EXPECT_THROW(fx::fit(s.A.col(0), s.F, {"only one name"}), qre::InvalidInputError);
}

TEST(Factors, ConfigKey){
    const auto c = qre::engine::parse_config("data = x.csv\nfactors = f.csv\n");
    EXPECT_EQ(c.factors, "f.csv");
    EXPECT_NE(qre::engine::canonical(c).find("factors = f.csv"), std::string::npos);
    EXPECT_EQ(qre::engine::canonical(qre::engine::parse_config("data = x.csv\n")).find("factors"), std::string::npos);
}

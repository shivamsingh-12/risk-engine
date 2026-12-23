#include <cmath>
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include "qre/risk/options.hpp"

using namespace qre;
using namespace qre::risk::options;

//Same fixtures as python_reference/tests/test_options.py
namespace{
    const double kRate = 0.03;
    Eigen::VectorXd spots(){ return (Eigen::VectorXd(2) << 100.0, 50.0).finished(); }
    Eigen::MatrixXd cov(){ return (Eigen::MatrixXd(2, 2) << 1.0e-4, 3.0e-5, 3.0e-5, 2.25e-4).finished(); }
    Book book(){
        return {{0, Kind::Call, -100, 105, 30.0 / 365, 0.20}, {0, Kind::Put, 100, 95, 30.0 / 365, 0.25},
                {1, Kind::Stock, 200}, {1, Kind::Put, 200, 50, 0.5, 0.30}};
    }
    Eigen::MatrixXd returns(int n = 300){
        Eigen::MatrixXd r(n, 2);
        for(int t = 0; t < n; ++t) for(int j = 0; j < 2; ++j)
            r(t, j) = 0.012 * std::sin(1.3 * t + j) + 0.006 * std::cos(0.7 * t * (j + 1)) - 0.0004;
        r(37, 0) = -0.07; r(37, 1) = -0.05;
        return r;
    }
    Eigen::MatrixXd vol_rel(int n = 300){
        Eigen::MatrixXd v(n, 1);
        for(int t = 0; t < n; ++t) v(t, 0) = std::exp(0.04 * std::sin(0.9 * t));
        v(37, 0) = 1.6;
        return v;
    }
    Eigen::MatrixXd draws(int n = 200){
        Eigen::MatrixXd z(n, 2);
        for(int i = 0; i < n; ++i) for(int j = 0; j < 2; ++j) z(i, j) = 1.7 * std::sin(2.1 * i + 1.3 * j) + 0.4 * std::cos(0.37 * i * (j + 2));
        return z;
    }
    void near_rel(double a, double b, double rel){ EXPECT_NEAR(a, b, rel * std::max(1.0, std::abs(b))); }
}

TEST(Options, GreeksMatchPythonAndFiniteDifferences){
    const Greeks g = book_greeks(book(), spots(), kRate);
    near_rel(g.value, 10787.988953348044, 1e-12);
    near_rel(g.delta(0), -43.388082682336275, 1e-11); near_rel(g.delta(1), 114.03162048013338, 1e-11);
    near_rel(g.gamma(0), -1.0484967784872659, 1e-11); near_rel(g.gamma(1), 7.405901797311085, 1e-11);
    near_rel(g.vega(0), -0.04383931666246177, 1e-9); near_rel(g.vega(1), 27.772131739916567, 1e-11);
    near_rel(g.theta_day, -3.176708920459183, 1e-11);
    const double e = 1e-5 * 100;
    Eigen::VectorXd up = spots(), dn = spots();
    up(0) += e; dn(0) -= e;
    EXPECT_NEAR(g.delta(0), (book_value(book(), up, kRate) - book_value(book(), dn, kRate)) / (2 * e), 1e-5);
}

TEST(Options, PayoffAtExpiryAndParity){
    EXPECT_DOUBLE_EQ(bs_value(110, 100, kRate, 0.2, 0.0, Kind::Call), 10.0);
    EXPECT_DOUBLE_EQ(bs_value(90, 100, kRate, 0.2, -0.1, Kind::Put), 10.0);
    const Book fwd{{0, Kind::Call, 1, 100, 0.25, 0.3}, {0, Kind::Put, -1, 100, 0.25, 0.3}};
    const Greeks g = book_greeks(fwd, spots(), kRate);
    EXPECT_NEAR(g.delta(0), 1.0, 1e-12);
    EXPECT_NEAR(g.gamma(0), 0.0, 1e-12);
    EXPECT_NEAR(g.value, 100 - 100 * std::exp(-kRate * 0.25), 1e-10);
}

TEST(Options, CumulantsAndCornishFisher){
    const auto k1 = quadratic_cumulants(Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, 2.0), Eigen::MatrixXd::Constant(1, 1, 0.01));
    EXPECT_NEAR(k1[0], 0.01, 1e-15); EXPECT_NEAR(k1[1], 2e-4, 1e-15); EXPECT_NEAR(k1[2], 8e-6, 1e-17); EXPECT_NEAR(k1[3], 4.8e-7, 1e-18);
    const Greeks g = book_greeks(book(), spots(), kRate);
    const auto k = quadratic_cumulants(g.dollar_delta, g.dollar_gamma, cov(), g.theta_day);
    near_rel(k[0], -1.6180474292090734, 1e-11); near_rel(k[1], 7721.599580450614, 1e-11);
    near_rel(k[2], 71698.09125805604, 1e-10); near_rel(k[3], 1282112.4984263275, 1e-10);
    const CornishFisher n = cornish_fisher_var_es({1.0, 4.0, 0.0, 0.0}, 0.99);
    EXPECT_TRUE(n.valid);
    EXPECT_NEAR(n.var, 2 * 2.3263478740408408 - 1, 1e-12);
    EXPECT_FALSE(cornish_fisher_var_es({0.0, 1.0, 3.0, 1.0}, 0.99).valid);
}

TEST(Options, AllMethodsMatchPythonReference){
    const OptionRisk o = option_var_es(book(), spots(), kRate, 0.99, cov(), returns(), vol_rel(), 1, draws());
    near_rel(o.delta_normal.var, 207.4791645492474, 1e-12);      near_rel(o.delta_normal.es, 237.23878367267878, 1e-12);
    near_rel(o.delta_gamma_cf.var, 199.28517060707676, 1e-10);   near_rel(o.delta_gamma_cf.es, 226.42062656164583, 1e-10);
    EXPECT_TRUE(o.delta_gamma_cf.valid);
    near_rel(o.hist_delta_gamma->var, 95.90659566364772, 1e-11); near_rel(o.hist_delta_gamma->es, 96.78738230093096, 1e-11);
    near_rel(o.hist_full->var, 95.55690620405028, 1e-11);        near_rel(o.hist_full->es, 96.218232343667, 1e-11);
    near_rel(o.hist_full_vol->var, 107.55034342548575, 1e-11);   near_rel(o.hist_full_vol->es, 113.41159751811817, 1e-11);
    near_rel(o.mc_full->var, 165.224553480684, 1e-11);           near_rel(o.mc_full->es, 170.97974970350788, 1e-11);
}

TEST(Options, FiveDayHorizonWithVolPerUnderlying){
    const Eigen::MatrixXd v = vol_rel();
    Eigen::MatrixXd v2(v.rows(), 2);
    v2.col(0) = v.col(0); v2.col(1) = v.col(0).array().sqrt();
    const OptionRisk o = option_var_es(book(), spots(), kRate, 0.975, cov(), returns(), v2, 5, draws());
    near_rel(o.delta_normal.var, 400.769462680247, 1e-12);       near_rel(o.delta_normal.es, 474.9671711684199, 1e-12);
    near_rel(o.delta_gamma_cf.var, 371.9843866330082, 1e-10);    near_rel(o.delta_gamma_cf.es, 434.14574078711206, 1e-10);
    near_rel(o.hist_delta_gamma->var, 115.79347855320462, 1e-11); near_rel(o.hist_delta_gamma->es, 119.26856288196947, 1e-11);
    near_rel(o.hist_full->var, 106.8130697726574, 1e-11);        near_rel(o.hist_full->es, 110.73211450648319, 1e-11);
    near_rel(o.hist_full_vol->var, 120.80784575950725, 1e-11);   near_rel(o.hist_full_vol->es, 126.11243877483821, 1e-11);
    near_rel(o.mc_full->var, 340.3667536467037, 1e-11);          near_rel(o.mc_full->es, 353.0542571936163, 1e-11);
}

TEST(Options, PayoffGridMatchesPython){
    const Eigen::MatrixXd grid = payoff_grid(book(), spots(), kRate, {-0.1, 0.0, 0.15}, {0.0, 0.05}, 3);
    const double py[2][3] = {{53.75255164317423, -9.814432751481945, -20.52677948915516}, {209.80759364562073, 126.9110004636077, 80.89411423715865}};
    for(int a = 0; a < 2; ++a) for(int b = 0; b < 3; ++b) near_rel(grid(a, b), py[a][b], 1e-11);
}

TEST(Options, Validation){
    EXPECT_THROW(book_greeks({}, spots(), kRate), InvalidInputError);
    EXPECT_THROW(book_greeks({{2, Kind::Stock, 1}}, spots(), kRate), InvalidInputError);
    EXPECT_THROW(book_greeks({{0, Kind::Call, 1, 100, 0.0, 0.2}}, spots(), kRate), InvalidInputError);
    EXPECT_THROW(option_var_es(book(), spots(), kRate, 0.99, Eigen::MatrixXd::Identity(3, 3)), InvalidInputError);
    EXPECT_THROW(option_var_es(book(), spots(), kRate, 0.99, cov(), Eigen::MatrixXd(), Eigen::MatrixXd(), 0), InvalidInputError);
}

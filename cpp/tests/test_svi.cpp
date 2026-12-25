//Phase 41: SVI slices and the surface built from them
#include <gtest/gtest.h>
#include <random>
#include "qre/models/heston.hpp"
#include "qre/models/svi.hpp"
#include "qre/pricing/black_scholes.hpp"

using namespace qre::models;

TEST(Svi, RecoversTheParametersOfAnExactSlice){
    const svi::Params truth{0.01, 0.12, -0.6, 0.02, 0.15};
    Eigen::VectorXd k(41), w(41);
    for(int i = 0; i < 41; ++i){ k(i) = -0.5 + 0.025 * i; w(i) = truth.w(k(i)); }
    const auto f = svi::fit(k, w);
    EXPECT_NEAR(f.p.a, truth.a, 1e-6);
    EXPECT_NEAR(f.p.b, truth.b, 1e-6);
    EXPECT_NEAR(f.p.rho, truth.rho, 1e-5);
    EXPECT_NEAR(f.p.m, truth.m, 1e-5);
    EXPECT_NEAR(f.p.s, truth.s, 1e-5);
    EXPECT_LT(f.rmse, 1e-9);
}

TEST(Svi, FitsNoisyQuotesToTheirNoise){
    const svi::Params truth{0.02, 0.2, -0.4, -0.05, 0.25};
    std::mt19937_64 rng(41);
    std::normal_distribution<double> z(0.0, 1e-4);
    Eigen::VectorXd k(60), w(60);
    for(int i = 0; i < 60; ++i){ k(i) = -0.6 + 0.017 * i; w(i) = truth.w(k(i)) + z(rng); }
    const auto f = svi::fit(k, w);
    EXPECT_LT(f.rmse, 1.5e-4);
    for(int i = 0; i < 60; ++i) EXPECT_NEAR(f.p.w(k(i)), truth.w(k(i)), 1e-4);
}

TEST(Svi, ButterflyConditionHoldsForATypicalEquitySmile){
    const svi::Params p{0.01, 0.12, -0.6, 0.02, 0.15};
    for(double k = -1.0; k <= 0.6; k += 0.05) EXPECT_GT(p.g(k), 0.0);
    //a smile this steep for its level breaks it (the implied density would go negative)
    const svi::Params bad{0.0005, 2.0, -0.99, 0.0, 0.01};
    double ming = 1e9;
    for(double k = -1.0; k <= 0.6; k += 0.01) ming = std::min(ming, bad.g(k));
    EXPECT_LT(ming, 0.0);
}

TEST(Svi, CalendarPenaltyKeepsTotalVarianceRising){
    //the later expiry's quotes dip below the earlier slice on the left wing (stale or noisy quotes)
    const svi::Params prev{0.010, 0.10, -0.6, 0.0, 0.15};
    const svi::Params later{0.016, 0.10, -0.6, 0.0, 0.15};
    Eigen::VectorXd k(30), w(30);
    for(int i = 0; i < 30; ++i){ k(i) = -0.4 + 0.025 * i; w(i) = later.w(k(i)) - (k(i) < -0.25 ? 0.012 * (-0.25 - k(i)) / 0.15 : 0.0); }
    const auto free = svi::fit(k, w);
    const auto tied = svi::fit(k, w, Eigen::VectorXd(), &prev);
    double free_short = 0.0, tied_short = 0.0;
    for(int i = 0; i < 30; ++i){
        free_short += std::max(prev.w(k(i)) - free.p.w(k(i)), 0.0);
        tied_short += std::max(prev.w(k(i)) - tied.p.w(k(i)), 0.0);
    }
    EXPECT_GT(free_short, 1e-4);
    EXPECT_LT(tied_short, free_short);
    EXPECT_LT(tied.rmse, 0.004);                     //and it still follows the quotes
}

TEST(Svi, SurfaceInterpolatesTotalVarianceInTime){
    svi::Surface s;
    s.T = {0.1, 0.5};
    s.F = {100.0, 102.0};
    s.slices = {{0.004, 0.05, -0.5, 0.0, 0.1}, {0.02, 0.1, -0.5, 0.0, 0.2}};
    const double k = std::log(95.0 / s.forward(0.3));
    EXPECT_NEAR(s.total_variance(k, 0.3), 0.5 * s.slices[0].w(k) + 0.5 * s.slices[1].w(k), 1e-15);
    EXPECT_NEAR(s.forward(0.3), 101.0, 1e-12);
    EXPECT_NEAR(s.total_variance(0.0, 0.05), s.slices[0].w(0.0) / 2, 1e-15);
    EXPECT_NEAR(s.vol(95.0, 0.3), std::sqrt(s.total_variance(k, 0.3) / 0.3), 1e-15);
    EXPECT_THROW(s.vol(-1.0, 0.3), qre::InvalidInputError);
}

TEST(Svi, HestonCalibratesToItsOwnForwardQuotes){
    const HestonParams truth{1.5, 0.05, 0.6, -0.7, 0.03};
    std::vector<HestonForwardQuote> q;
    for(double T : {0.25, 1.0})
        for(double m : {0.9, 1.0, 1.1}){
            const double F = 100.0 * std::exp(0.01 * T), D = std::exp(-0.04 * T), K = F * m;
            const double price = heston_price(truth, F * D, K, 0.04, T);
            const qre::pricing::BSParams b{F * D, K, 0.04, 0.2, T, qre::pricing::OptionType::Call};
            q.push_back({K, T, F, D, price, qre::pricing::vega(b)});
        }
    const auto c = calibrate_heston(q, {{1.0, 0.04, 0.5, -0.5, 0.04}}, 1500);
    EXPECT_LT(c.rmse, 1e-4);
    EXPECT_LT(c.params.rho, -0.3);
}

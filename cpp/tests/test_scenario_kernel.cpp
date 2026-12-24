//Phase 31: the freestanding scenario kernel (the browser's WebAssembly engine) against the native engine
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include "qre/kernel/scenario.hpp"
#include "qre/risk/component.hpp"
#include "qre/risk/var_es.hpp"

namespace k = qre::kernel;

TEST(ScenarioKernel, SelectMatchesSortingWithTiesAndEdges){
    std::mt19937_64 g(31);
    for(int trial = 0; trial < 400; ++trial){
        const int n = 1 + static_cast<int>(g() % 300);
        std::vector<double> a(static_cast<std::size_t>(n));
        for(double& x : a) x = trial % 3 == 0 ? static_cast<double>(g() % 5) : std::normal_distribution<double>(0, 1)(g);
        std::vector<double> sorted = a;
        std::sort(sorted.begin(), sorted.end());
        for(int kth : {0, n / 2, n - 1, static_cast<int>(g() % static_cast<unsigned>(n))}){
            std::vector<double> b = a;
            EXPECT_EQ(k::detail::select(b.data(), n, kth), sorted[static_cast<std::size_t>(kth)]);
            for(int i = kth + 1; i < n; ++i) EXPECT_GE(b[static_cast<std::size_t>(i)], b[static_cast<std::size_t>(kth)]);
        }
    }
}

TEST(ScenarioKernel, VarEsMatchesTheEngineExactly){
    std::mt19937_64 g(7);
    std::student_t_distribution<double> t(3.0);
    for(int trial = 0; trial < 200; ++trial){
        const int n = 2 + static_cast<int>(g() % 2000);
        std::vector<double> loss(static_cast<std::size_t>(n)), scratch(static_cast<std::size_t>(n));
        for(double& x : loss) x = trial % 4 == 0 ? std::round(t(g) * 10) / 1000 : t(g) / 100;
        for(double c : {0.9, 0.95, 0.975, 0.99, 0.999}){
            double v = 0, e = 0;
            ASSERT_EQ(k::var_es(loss.data(), n, c, scratch.data(), &v, &e), k::Ok);
            const auto ref = qre::risk::var_es_from_losses(loss, c);
            EXPECT_EQ(v, ref.var);
            EXPECT_EQ(e, ref.es);
        }
    }
}

TEST(ScenarioKernel, ScenarioRiskMatchesHistoricalComponents){
    std::mt19937_64 g(11);
    std::normal_distribution<double> z(0.0, 0.015);
    for(int trial = 0; trial < 50; ++trial){
        const int T = 30 + static_cast<int>(g() % 2500), N = 1 + static_cast<int>(g() % 25);
        qre::ReturnMatrix R(T, N);
        for(int i = 0; i < T; ++i) for(int j = 0; j < N; ++j) R(i, j) = z(g) + (j % 3 == 0 ? 0.5 * z(g) : 0.0);
        Eigen::VectorXd w = Eigen::VectorXd::Random(N);
        if(trial % 2) w = w.cwiseAbs();
        w /= w.cwiseAbs().sum();
        std::vector<double> rowmajor(static_cast<std::size_t>(T) * static_cast<std::size_t>(N));
        for(int i = 0; i < T; ++i) for(int j = 0; j < N; ++j) rowmajor[static_cast<std::size_t>(i * N + j)] = R(i, j);
        std::vector<double> losses(static_cast<std::size_t>(T)), scratch(static_cast<std::size_t>(T)), contrib(static_cast<std::size_t>(N));
        for(int h : {1, 10}){
            k::ScenarioRisk out{};
            ASSERT_EQ(k::scenario_risk(rowmajor.data(), T, N, w.data(), 0.975, h, losses.data(), scratch.data(), contrib.data(), &out), k::Ok);
            const auto ref = qre::risk::historical_components(R, w, 0.975);
            const double s = std::sqrt(static_cast<double>(h));
            //Eigen may add a row's terms in another order, so agreement is to rounding, not bit for bit
            EXPECT_NEAR(out.var, ref.var * s, 1e-15);
            EXPECT_NEAR(out.es, ref.es * s, 1e-15);
            EXPECT_EQ(out.tail_days, ref.tail_days);
            double sum = 0;
            for(int j = 0; j < N; ++j){ EXPECT_NEAR(contrib[static_cast<std::size_t>(j)], ref.component_es(j) * s, 1e-15); sum += contrib[static_cast<std::size_t>(j)]; }
            EXPECT_NEAR(sum, out.es, 1e-14);
            const auto port = qre::risk::portfolio_returns(R, w);
            double worst = -1e300;
            for(double r : port) worst = std::max(worst, -r);
            EXPECT_NEAR(out.worst, worst, 1e-15);
        }
    }
}

TEST(ScenarioKernel, WindowLossIsBuyAndHold){
    const std::vector<double> R = {0.10, -0.05,   -0.20, 0.00,   0.05, 0.10};   //3 days x 2 assets
    const double w[2] = {0.6, 0.4};
    double loss = 0;
    ASSERT_EQ(k::window_loss(R.data(), 3, 2, w, 0, 2, &loss), k::Ok);
    const double g0 = 1.10 * 0.80 * 1.05 - 1.0, g1 = 0.95 * 1.00 * 1.10 - 1.0;
    EXPECT_NEAR(loss, -(0.6 * g0 + 0.4 * g1), 1e-15);
    EXPECT_EQ(k::window_loss(R.data(), 3, 2, w, 2, 1, &loss), k::BadWindow);
    EXPECT_EQ(k::window_loss(R.data(), 3, 2, w, 0, 3, &loss), k::BadWindow);
}

TEST(ScenarioKernel, BadInputsGiveAStatusNotUndefinedBehaviour){
    double l[1] = {0.01}, s[1], v, e;
    EXPECT_EQ(k::var_es(l, 1, 0.99, s, &v, &e), k::TooFewDays);
    double l2[2] = {0.01, 0.02}, s2[2];
    EXPECT_EQ(k::var_es(l2, 2, 1.0, s2, &v, &e), k::BadConfidence);
    EXPECT_EQ(k::var_es(l2, 2, 0.0, s2, &v, &e), k::BadConfidence);
    k::ScenarioRisk out{};
    double w[1] = {1.0}, c[1], losses[2];
    EXPECT_EQ(k::scenario_risk(l2, 2, 1, w, 0.99, 0, losses, s2, c, &out), k::BadHorizon);
}

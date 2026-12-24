//Phase 32: the Gaussian hidden Markov model (regimes) and its mixture VaR/ES
#include <cmath>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include "qre/distributions/normal.hpp"
#include "qre/engine/config.hpp"
#include "qre/models/hmm.hpp"
#include "qre/risk/var_es.hpp"

namespace h = qre::models::hmm;

namespace {
    //three regimes with known parameters
    std::vector<double> simulate(int T, std::vector<int>* states, uint64_t seed){
        const double A[3][3] = {{0.98, 0.02, 0.0}, {0.03, 0.95, 0.02}, {0.0, 0.05, 0.95}};
        const double mu[3] = {0.0008, 0.0, -0.002}, sd[3] = {0.006, 0.012, 0.03};
        std::mt19937_64 g(seed);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::normal_distribution<double> z(0.0, 1.0);
        std::vector<double> x;
        int s = 0;
        for(int t = 0; t < T; ++t){
            const double p = u(g);
            s = p < A[s][0] ? 0 : p < A[s][0] + A[s][1] ? 1 : 2;
            states->push_back(s);
            x.push_back(mu[s] + sd[s] * z(g));
        }
        return x;
    }
}

TEST(Hmm, RecoversKnownRegimes){
    std::vector<int> s;
    const std::vector<double> x = simulate(3000, &s, 32);
    const h::Fit f = h::fit(x, 3);
    EXPECT_TRUE(f.converged);
    EXPECT_NEAR(f.sigma(0), 0.006, 0.001);
    EXPECT_NEAR(f.sigma(1), 0.012, 0.002);
    EXPECT_NEAR(f.sigma(2), 0.03, 0.004);
    EXPECT_GT(f.A(0, 0), 0.95);
    const std::vector<int> path = h::viterbi(x, f);
    int hit = 0;
    for(std::size_t t = 0; t < x.size(); ++t) hit += path[t] == s[t];
    EXPECT_GT(hit / static_cast<double>(x.size()), 0.85);
    for(Eigen::Index t = 0; t < f.filtered.rows(); ++t) ASSERT_NEAR(f.filtered.row(t).sum(), 1.0, 1e-12);
    for(Eigen::Index t = 0; t < f.smoothed.rows(); ++t) ASSERT_NEAR(f.smoothed.row(t).sum(), 1.0, 1e-12);
    for(int i = 0; i < 3; ++i) EXPECT_NEAR(f.A.row(i).sum(), 1.0, 1e-12);
    EXPECT_LT(f.bic(x.size()), h::fit(x, 2).bic(x.size()));             //three regimes are there: BIC says so
    EXPECT_EQ(h::choose(x).k, 3);
}

TEST(Hmm, EmNeverLowersTheLikelihoodAndIsDeterministic){
    std::vector<int> s;
    const std::vector<double> x = simulate(800, &s, 7);
    double prev = -1e300;
    for(int it : {1, 2, 5, 20, 100}){
        const double ll = h::fit(x, 3, it, 0.0).loglik;
        EXPECT_GE(ll, prev - 1e-9);
        prev = ll;
    }
    const h::Fit a = h::fit(x, 2), b = h::fit(x, 2);
    EXPECT_EQ(a.loglik, b.loglik);
    EXPECT_EQ(a.mu(1), b.mu(1));
}

TEST(Hmm, OneRegimeMixtureIsTheNormalVarEs){
    Eigen::VectorXd w(1), mu(1), sd(1);
    w << 1.0; mu << 0.0004; sd << 0.013;
    for(double c : {0.95, 0.975, 0.99}){
        const h::VarEs m = h::mixture_var_es(w, mu, sd, c);
        const qre::risk::VarEs n = qre::risk::parametric_var_es(0.0004, 0.013, c);
        EXPECT_NEAR(m.var, n.var, 1e-12);
        EXPECT_NEAR(m.es, n.es, 1e-12);
    }
}

TEST(Hmm, MixtureVarHitsItsTailProbability){
    Eigen::VectorXd w(3), mu(3), sd(3);
    w << 0.6, 0.3, 0.1; mu << 0.001, 0.0, -0.003; sd << 0.007, 0.013, 0.035;
    const h::VarEs m = h::mixture_var_es(w, mu, sd, 0.99);
    double tail = 0.0;
    for(int k = 0; k < 3; ++k) tail += w(k) * (1.0 - qre::distributions::normal::cdf(m.var, -mu(k), sd(k)));
    EXPECT_NEAR(tail, 0.01, 1e-12);
    EXPECT_GT(m.es, m.var);
    //ES by brute-force integration of the mixture's tail
    double num = 0.0;
    const double step = 1e-5;
    for(double v = m.var; v < m.var + 0.5; v += step){
        double dens = 0.0;
        for(int k = 0; k < 3; ++k) dens += w(k) * qre::distributions::normal::pdf(v + 0.5 * step, -mu(k), sd(k));
        num += (v + 0.5 * step) * dens * step;
    }
    EXPECT_NEAR(m.es, num / 0.01, 1e-6);
}

TEST(Hmm, BadInputsAndConfig){
    EXPECT_THROW(h::fit(std::vector<double>(5, 0.01), 3), qre::InvalidInputError);
    EXPECT_THROW(h::fit(std::vector<double>(100, 0.01), 2), qre::InvalidInputError);   //no variation
    EXPECT_THROW(h::fit(std::vector<double>(100, 0.01), 4), qre::InvalidInputError);
    const auto c = qre::engine::parse_config("data = x.csv\nregimes = auto\nmodels = historical, hmm\n");
    EXPECT_EQ(c.regimes, -1);
    EXPECT_NE(qre::engine::canonical(c).find("regimes = auto"), std::string::npos);
    EXPECT_EQ(qre::engine::canonical(qre::engine::parse_config("data = x.csv\n")).find("regimes"), std::string::npos);
    EXPECT_THROW(qre::engine::parse_config("data = x.csv\nregimes = 4\n"), qre::InvalidInputError);
}

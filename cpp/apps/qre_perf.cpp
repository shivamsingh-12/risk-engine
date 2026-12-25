//Phase 39: fixed workloads for the CI performance gate (tools/perf_gate.py).
//
//  qre_perf --list                 the case names
//  qre_perf --case NAME            prepare the case's inputs, run it once inside qre_perf_measured(), print its results
//  qre_perf --time [--repeat N]    every case natively, with wall times (for people; the gate counts instructions)
//
//The gate runs "--case NAME" under valgrind --tool=callgrind --toggle-collect=qre_perf_measured, so only the work
//inside qre_perf_measured() is counted: input generation, process start and printing are not. Instruction counts are
//the same from run to run (Experiment 44), unlike wall time on a shared CI machine. Every input comes from a fixed
//seed, so the printed results double as an accuracy check against configs/perf_golden.json.
//Keep this file buildable against older headers: the gate also builds it against the base branch.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/rng.hpp"
#include "qre/engine/config.hpp"
#include "qre/engine/engine.hpp"
#include "qre/kernel/scenario.hpp"
#include "qre/linalg/shrinkage.hpp"
#include "qre/models/heston.hpp"
#include "qre/models/hmm.hpp"
#include "qre/risk/dependence.hpp"
#include "qre/risk/factors.hpp"
#include "qre/risk/garch.hpp"
//a case for a newer header is left out when the gate builds this file against an older base branch
#if __has_include("qre/risk/tail_greeks.hpp")
#include "qre/risk/tail_greeks.hpp"
#define QRE_PERF_TAIL_GREEKS 1
#endif
#if __has_include("qre/models/svi.hpp")
#include "qre/models/svi.hpp"
#define QRE_PERF_SVI 1
#endif

using namespace qre;

namespace{
    //fat-tailed daily returns with a common factor, T x N
    Eigen::MatrixXd returns(int T, int N, uint64_t seed){
        Rng rng(seed);
        std::student_t_distribution<double> t(4.0);
        std::normal_distribution<double> z(0.0, 1.0);
        Eigen::MatrixXd R(T, N);
        for(int i = 0; i < T; ++i){
            const double m = 0.008 * t(rng.engine()) / std::sqrt(2.0);
            for(int j = 0; j < N; ++j) R(i, j) = 0.0003 + (0.5 + 0.03 * (j % 10)) * m + 0.01 * z(rng.engine());
        }
        return R;
    }
    std::vector<double> col(const Eigen::MatrixXd& R, int j){
        std::vector<double> x(static_cast<std::size_t>(R.rows()));
        for(Eigen::Index i = 0; i < R.rows(); ++i) x[static_cast<std::size_t>(i)] = R(i, j);
        return x;
    }

    struct Case{
        const char* name;
        const char* what;
        std::function<std::function<std::vector<double>()>()> prepare;   //returns the measured work
    };

    std::vector<Case> cases(){
        std::vector<Case> c;
        c.push_back({"kernel_scenario", "browser kernel: historical VaR/ES + ES contributions, 2,520 days x 50 holdings, 100 mixes",
            []{
                auto R = std::make_shared<std::vector<double>>();
                const int T = 2520, N = 50;
                const Eigen::MatrixXd M = returns(T, N, 1);
                R->resize(static_cast<std::size_t>(T) * N);
                for(int t = 0; t < T; ++t) for(int j = 0; j < N; ++j) (*R)[static_cast<std::size_t>(t * N + j)] = M(t, j);
                return std::function<std::vector<double>()>([R, T, N]{
                    std::vector<double> w(N), losses(T), scratch(T), contrib(N);
                    double sum_var = 0.0, sum_es = 0.0;
                    kernel::ScenarioRisk out{};
                    for(int k = 0; k < 100; ++k){
                        for(int j = 0; j < N; ++j) w[static_cast<std::size_t>(j)] = (1.0 + ((j + k) % 7)) / (N * 4.0);
                        kernel::scenario_risk(R->data(), T, N, w.data(), 0.99, 1, losses.data(), scratch.data(), contrib.data(), &out);
                        sum_var += out.var; sum_es += out.es;
                    }
                    return std::vector<double>{sum_var, sum_es, out.var, out.es};
                });
            }});
        c.push_back({"garch_fit", "GARCH(1,1) with Student-t errors, maximum likelihood on 1,000 days",
            []{
                const auto r = std::make_shared<std::vector<double>>(col(returns(1000, 1, 2), 0));
                return std::function<std::vector<double>()>([r]{
                    const auto f = risk::fit_garch(*r, risk::GarchDist::StudentT);
                    return std::vector<double>{f.omega * 1e6, f.alpha, f.beta, f.nu, f.loglik};
                });
            }});
        c.push_back({"hmm_fit", "hidden Markov model, 2 and 3 regimes by EM, BIC choice, 2,000 days",
            []{
                auto r = std::make_shared<std::vector<double>>();
                Rng rng(3);
                std::normal_distribution<double> z(0.0, 1.0);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                int s = 0;
                for(int t = 0; t < 2000; ++t){
                    if(u(rng.engine()) < (s ? 0.05 : 0.02)) s = 1 - s;
                    r->push_back((s ? 0.022 : 0.008) * z(rng.engine()) + (s ? -0.001 : 0.0005));
                }
                return std::function<std::vector<double>()>([r]{
                    const auto f = models::hmm::choose(*r);
                    return std::vector<double>{static_cast<double>(f.k), f.loglik, f.sigma.minCoeff() * 100, f.sigma.maxCoeff() * 100};
                });
            }});
        c.push_back({"factor_fit", "factor model, 10 factors, sequential split, 25 holdings' betas, 750 days",
            []{
                const Eigen::MatrixXd F = returns(750, 10, 4), A = returns(750, 25, 5);
                const Eigen::VectorXd y = A.rowwise().mean();
                auto in = std::make_shared<std::tuple<Eigen::VectorXd, Eigen::MatrixXd, Eigen::MatrixXd>>(y, F, A);
                return std::function<std::vector<double>()>([in]{
                    double r2 = 0.0, b = 0.0;
                    for(int k = 0; k < 20; ++k){
                        const auto f = risk::factors::fit(std::get<0>(*in), std::get<1>(*in), {}, std::get<2>(*in), true);
                        r2 = f.r2; b = f.beta.sum() + f.asset_beta.sum();
                    }
                    return std::vector<double>{r2, b};
                });
            }});
        c.push_back({"dependence", "calm/turbulent correlation, Kendall tau and tail dependence, 25 holdings (300 pairs), 750 days",
            []{
                auto in = std::make_shared<Eigen::MatrixXd>(returns(750, 25, 6));
                return std::function<std::vector<double>()>([in]{
                    std::vector<std::string> names;
                    for(int j = 0; j < 25; ++j) names.push_back("A" + std::to_string(j));
                    const auto d = risk::dependence::analyze(*in, Eigen::VectorXd::Constant(25, 1.0 / 25), names);
                    return std::vector<double>{d.corr_calm, d.corr_stress, d.tau, d.lambda_05, d.lambda_10};
                });
            }});
        c.push_back({"ledoit_wolf", "Ledoit-Wolf shrinkage covariance and minimum-variance weights, 100 holdings, 750 days",
            []{
                auto in = std::make_shared<Eigen::MatrixXd>(returns(750, 100, 7));
                return std::function<std::vector<double>()>([in]{
                    const auto s = linalg::ledoit_wolf(*in);
                    const Eigen::VectorXd w = linalg::min_variance_weights(s.cov);
                    return std::vector<double>{s.intensity, s.cov.trace() * 1e4, w.maxCoeff()};
                });
            }});
        c.push_back({"heston_price", "Heston semi-analytic prices, 200 strikes",
            []{
                return std::function<std::vector<double>()>([]{
                    const models::HestonParams p{2.0, 0.04, 0.5, -0.7, 0.04};
                    double sum = 0.0;
                    for(int k = 0; k < 200; ++k) sum += models::heston_price(p, 100.0, 60.0 + 0.4 * k, 0.03, 1.0);
                    return std::vector<double>{sum};
                });
            }});
#ifdef QRE_PERF_TAIL_GREEKS
        c.push_back({"tail_greeks", "VaR/ES sensitivities of a 50-position option book by AAD, 1,000 scenarios with implied-vol moves",
            []{
                auto R = std::make_shared<Eigen::MatrixXd>(returns(1000, 5, 8));
                auto vr = std::make_shared<Eigen::MatrixXd>((-2.0 * R->col(0)).array().exp().matrix());
                auto book = std::make_shared<risk::options::Book>();
                Eigen::VectorXd spots(5);
                spots << 100, 50, 250, 30, 600;
                for(int k = 0; k < 50; ++k){
                    const Eigen::Index j = k % 5;
                    if(k < 5) book->push_back({j, risk::options::Kind::Stock, 100.0});
                    else book->push_back({j, k % 2 ? risk::options::Kind::Call : risk::options::Kind::Put, (k % 3 ? 100.0 : -200.0),
                                          spots(j) * (0.9 + 0.004 * k), (20.0 + 6.0 * k) / 365.0, 0.15 + 0.004 * k});
                }
                auto sp = std::make_shared<Eigen::VectorXd>(spots);
                return std::function<std::vector<double>()>([R, vr, book, sp]{
                    const auto g = risk::options::tail_greeks(*book, *sp, 0.01, *R, 0.99, *vr, 1);
                    return std::vector<double>{g.es, g.var, g.es_spot.sum(), g.es_vol.sum(), g.es_rate};
                });
            }});
#endif
#ifdef QRE_PERF_SVI
        c.push_back({"svi_surface", "implied-volatility surface: 12 SVI slices of 60 noisy quotes, each tied to the one before",
            []{
                auto in = std::make_shared<std::vector<std::pair<Eigen::VectorXd, Eigen::VectorXd>>>();
                Rng rng(9);
                std::normal_distribution<double> z(0.0, 1e-4);
                for(int e = 0; e < 12; ++e){
                    const double T = 0.05 + 0.15 * e;
                    const models::svi::Params p{0.002 + 0.02 * T, 0.05 + 0.04 * T, -0.7 + 0.02 * e, 0.01, 0.08 + 0.02 * e};
                    Eigen::VectorXd k(60), w(60);
                    for(int i = 0; i < 60; ++i){ k(i) = -0.6 + 0.017 * i; w(i) = p.w(k(i)) + z(rng.engine()); }
                    in->push_back({k, w});
                }
                return std::function<std::vector<double>()>([in]{
                    models::svi::Params prev;
                    const models::svi::Params* pp = nullptr;
                    double sum = 0.0;
                    for(const auto& [k, w] : *in){
                        const auto f = models::svi::fit(k, w, Eigen::VectorXd(), pp);
                        sum += f.p.w(0.0);
                        prev = f.p;
                        pp = &prev;
                    }
                    return std::vector<double>{sum, prev.rho, prev.s};
                });
            }});
#endif
        c.push_back({"engine_ci", "the production run of configs/ci_smoke.conf on one thread (8 models, backtests, regimes, factors, dependence)",
            []{
                auto cfg = std::make_shared<engine::RunConfig>(engine::load_config("configs/ci_smoke.conf"));
                return std::function<std::vector<double>()>([cfg]{
                    const auto res = engine::run_engine(*cfg, 1);
                    std::vector<double> out;
                    for(const auto& r : res.results){ out.push_back(r.next_combined.var); out.push_back(r.next_combined.es); }
                    return out;
                });
            }});
        return c;
    }
}

//everything inside this function, and only that, is counted by the gate
extern "C" __attribute__((noinline)) void qre_perf_measured(const std::function<std::vector<double>()>* work, std::vector<double>* out){
    *out = (*work)();
}

int main(int argc, char** argv){
    const auto all = cases();
    if(argc >= 2 && std::strcmp(argv[1], "--list") == 0){
        for(const auto& c : all) std::printf("%s\t%s\n", c.name, c.what);
        return 0;
    }
    if(argc >= 3 && std::strcmp(argv[1], "--case") == 0){
        for(const auto& c : all){
            if(argv[2] != std::string(c.name)) continue;
            const auto work = c.prepare();
            std::vector<double> out;
            qre_perf_measured(&work, &out);
            std::printf("{\"case\": \"%s\", \"results\": [", c.name);
            for(std::size_t i = 0; i < out.size(); ++i) std::printf("%s%.17g", i ? ", " : "", out[i]);
            std::printf("]}\n");
            return 0;
        }
        std::fprintf(stderr, "qre_perf: unknown case %s (see --list)\n", argv[2]);
        return 2;
    }
    if(argc >= 2 && std::strcmp(argv[1], "--time") == 0){
        const int repeat = argc >= 4 ? std::atoi(argv[3]) : 3;
        for(const auto& c : all){
            const auto work = c.prepare();
            double best = 1e300;
            std::vector<double> out;
            for(int k = 0; k < repeat; ++k){
                const auto t0 = std::chrono::steady_clock::now();
                qre_perf_measured(&work, &out);
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("%-16s %10.2f ms  %s\n", c.name, best, c.what);
        }
        return 0;
    }
    std::fprintf(stderr, "usage: qre_perf --list | --case NAME | --time [--repeat N]\n");
    return 2;
}

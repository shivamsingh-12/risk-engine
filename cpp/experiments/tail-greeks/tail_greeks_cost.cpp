//Experiment 45, part B (Phase 40): what do the VaR/ES sensitivities of an option book cost by AAD and by bumping?
//Books of P positions on 5 underlyings (shares and calls/puts), n scenarios of fat-tailed returns with implied-vol
//moves. AAD: one full revaluation for the losses, then the tail scenarios on the tape (two outputs, VaR and ES).
//Bumping: central differences, two full revaluations of every scenario per input (5 spots, P vols, P quantities, rate).
//Writes results/cost.csv (median of repeats). Run from the repo root: build/experiments/tail_greeks_cost
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "qre/core/rng.hpp"
#include "qre/risk/tail_greeks.hpp"

using namespace qre::risk::options;

namespace{
    double median(std::vector<double> x){ std::sort(x.begin(), x.end()); return x[x.size() / 2]; }

    std::pair<double, double> risk(const Book& b, const Eigen::VectorXd& s, double r, const Eigen::MatrixXd& R,
                                   const Eigen::MatrixXd& vr, double c){
        const Eigen::VectorXd L = -pnl_full(b, s, r, R, vr, 1);
        const auto x = qre::risk::var_es_from_losses(std::vector<double>(L.data(), L.data() + L.size()), c);
        return {x.var, x.es};
    }

    //all 2 x (m + 2P + 1) sensitivities by central differences; returns a checksum so nothing is optimized away
    double bump_all(const Book& book, const Eigen::VectorXd& spots, const Eigen::MatrixXd& R, const Eigen::MatrixXd& vr, double c){
        double acc = 0.0;
        for(Eigen::Index j = 0; j < spots.size(); ++j){
            Eigen::VectorXd u = spots, d = spots;
            u(j) *= 1 + 1e-5; d(j) *= 1 - 1e-5;
            acc += risk(book, u, 0.0, R, vr, c).second - risk(book, d, 0.0, R, vr, c).second;
        }
        for(std::size_t k = 0; k < book.size(); ++k){
            Book u = book, d = book;
            if(book[k].kind != Kind::Stock){ u[k].vol *= 1 + 1e-5; d[k].vol *= 1 - 1e-5; acc += risk(u, spots, 0.0, R, vr, c).second - risk(d, spots, 0.0, R, vr, c).second; }
            u = book; d = book;
            u[k].quantity += 1e-3; d[k].quantity -= 1e-3;
            acc += risk(u, spots, 0.0, R, vr, c).second - risk(d, spots, 0.0, R, vr, c).second;
        }
        acc += risk(book, spots, 1e-6, R, vr, c).second - risk(book, spots, -1e-6, R, vr, c).second;
        return acc;
    }
}

int main(){
    const int m = 5;
    Eigen::VectorXd spots(m);
    spots << 100, 50, 250, 30, 600;
    std::FILE* out = std::fopen("cpp/experiments/tail-greeks/results/cost.csv", "w");
    if(!out){ std::fprintf(stderr, "run from the repo root\n"); return 1; }
    std::fprintf(out, "scenarios,positions,inputs,revaluation_ms,aad_ms,bump_ms,aad_over_revaluation,bump_over_aad\n");
    for(int n : {250, 1000, 5000}){
        qre::Rng rng(45);
        std::student_t_distribution<double> t(4.0);
        std::normal_distribution<double> z(0.0, 0.05);
        Eigen::MatrixXd R(n, m), vr(n, 1);
        for(int i = 0; i < n; ++i){ const double f = t(rng.engine()); for(int j = 0; j < m; ++j) R(i, j) = 0.008 * f + 0.008 * t(rng.engine()); vr(i, 0) = std::exp(z(rng.engine()) - 2.0 * R(i, 0)); }
        for(int P : {2, 5, 10, 20, 50, 100, 200}){
            Book book;
            std::uniform_real_distribution<double> u(0.0, 1.0);
            for(int k = 0; k < P; ++k){
                const Eigen::Index j = k % m;
                const double x = u(rng.engine());
                if(k < m) book.push_back({j, Kind::Stock, 100.0});
                else book.push_back({j, x < 0.5 ? Kind::Call : Kind::Put, (u(rng.engine()) < 0.5 ? -1.0 : 1.0) * 100.0 * (1 + 4 * u(rng.engine())),
                                     spots(j) * (0.85 + 0.3 * u(rng.engine())), (10 + 300 * u(rng.engine())) / 365.0, 0.15 + 0.3 * u(rng.engine())});
            }
            const int reps = n * P > 200000 ? 3 : 7;
            std::vector<double> t_rev, t_aad, t_bump;
            double sink = 0.0;
            for(int k = 0; k < reps; ++k){
                auto a = std::chrono::steady_clock::now();
                sink += risk(book, spots, 0.0, R, vr, 0.99).second;
                auto b = std::chrono::steady_clock::now();
                const auto g = tail_greeks(book, spots, 0.0, R, 0.99, vr, 1);
                sink += g.es_spot(0);
                auto c = std::chrono::steady_clock::now();
                if(k < 3 || n * P <= 200000) sink += bump_all(book, spots, R, vr, 0.99);
                auto d = std::chrono::steady_clock::now();
                t_rev.push_back(std::chrono::duration<double, std::milli>(b - a).count());
                t_aad.push_back(std::chrono::duration<double, std::milli>(c - b).count());
                t_bump.push_back(std::chrono::duration<double, std::milli>(d - c).count());
            }
            const int inputs = m + 2 * P + 1;
            const double rv = median(t_rev), ad = median(t_aad), bp = median(t_bump);
            std::fprintf(out, "%d,%d,%d,%.4f,%.4f,%.3f,%.2f,%.1f\n", n, P, inputs, rv, ad, bp, ad / rv, bp / ad);
            std::printf("n=%5d P=%3d inputs=%3d  revaluation %8.3f ms  AAD %8.3f ms  bumping %10.2f ms  (%.1fx)  [%g]\n", n, P, inputs, rv, ad, bp, bp / ad, sink);
        }
    }
    std::fclose(out);
    return 0;
}

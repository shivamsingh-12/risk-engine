//Experiment 46 (Phase 41), the C++ side: SVI slices and Heston fitted to the same inputs the Python reference uses.
//  surface_fit SLICES.csv OUT_svi.csv [QUOTES.csv OUT_heston.csv]
//SLICES.csv: slice,T,k,w,weight (one row per quote, slices in increasing T); each slice is fitted with the previous
//one as its calendar floor, as qre/models/surface.py does. QUOTES.csv: strike,T,forward,discount,price,vega for the
//Heston calibration. Prints the time per slice and of the calibration.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "qre/models/heston.hpp"
#include "qre/models/svi.hpp"

using namespace qre::models;

namespace{
    std::vector<std::vector<double>> read_csv(const char* path){
        std::ifstream f(path);
        if(!f) throw std::runtime_error(std::string("cannot read ") + path);
        std::string line;
        std::getline(f, line);
        std::vector<std::vector<double>> rows;
        while(std::getline(f, line)){
            std::stringstream ss(line);
            std::string cell;
            std::vector<double> r;
            while(std::getline(ss, cell, ',')) r.push_back(std::stod(cell));
            rows.push_back(r);
        }
        return rows;
    }
}

int main(int argc, char** argv){
    if(argc < 3){ std::fprintf(stderr, "usage: surface_fit SLICES.csv OUT_svi.csv [QUOTES.csv OUT_heston.csv]\n"); return 2; }
    const auto rows = read_csv(argv[1]);
    std::map<int, std::vector<std::vector<double>>> by;
    for(const auto& r : rows) by[static_cast<int>(r[0])].push_back(r);
    std::FILE* out = std::fopen(argv[2], "w");
    std::fprintf(out, "slice,T,a,b,rho,m,s,rmse,ms\n");
    const svi::Params* prev = nullptr;
    svi::Params last;
    double total = 0.0;
    for(const auto& [id, rs] : by){
        const auto n = static_cast<Eigen::Index>(rs.size());
        Eigen::VectorXd k(n), w(n), wt(n);
        for(Eigen::Index i = 0; i < n; ++i){ k(i) = rs[static_cast<std::size_t>(i)][2]; w(i) = rs[static_cast<std::size_t>(i)][3]; wt(i) = rs[static_cast<std::size_t>(i)][4]; }
        const auto t0 = std::chrono::steady_clock::now();
        const auto f = svi::fit(k, w, wt, prev);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total += ms;
        std::fprintf(out, "%d,%.10g,%.17g,%.17g,%.17g,%.17g,%.17g,%.10g,%.4f\n", id, rs[0][1], f.p.a, f.p.b, f.p.rho, f.p.m, f.p.s, f.rmse, ms);
        last = f.p;
        prev = &last;
    }
    std::fclose(out);
    std::printf("SVI: %zu slices in %.1f ms\n", by.size(), total);
    if(argc >= 5){
        std::vector<HestonForwardQuote> q;
        for(const auto& r : read_csv(argv[3])) q.push_back({r[0], r[1], r[2], r[3], r[4], r[5]});
        const auto t0 = std::chrono::steady_clock::now();
        const auto c = calibrate_heston(q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::FILE* h = std::fopen(argv[4], "w");
        std::fprintf(h, "kappa,theta,sigma,rho,v0,rmse_vol,converged,quotes,ms,feller\n%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%zu,%.1f,%d\n",
                     c.params.kappa, c.params.theta, c.params.sigma, c.params.rho, c.params.v0, c.rmse, c.converged ? 1 : 0, q.size(), ms, c.params.feller() ? 1 : 0);
        std::fclose(h);
        std::printf("Heston: %zu quotes in %.0f ms, rmse %.4f\n", q.size(), ms, c.rmse);
    }
    return 0;
}

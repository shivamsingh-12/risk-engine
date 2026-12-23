//Experiment 30 (Phase 25): which VaR method can be trusted for a book with options? Run from the repo root:
//    build/experiments/options_experiment
//Reads data/market_data/long_history_close.csv (SPY and ^VIX) and writes cpp/experiments/options/results/
//Every trading day, six SPY books are set up at the close (options struck relative to that day's price, implied
//volatility = VIX / 100 for every strike) and their one-day 99% VaR is forecast by seven methods. The next day's P&L
//is the same book repriced at the next close with the next VIX and one day less to expiry.
//  Part 1  breaches per book and method over the whole period, with Kupiec and Christoffersen tests
//  Part 2  breaches in calm (VIX < 20), normal and stressed (VIX >= 30) markets
//  Part 3  each book's five worst days: what every method had forecast (as % of 100 x SPY)
//  Part 4  where Cornish-Fisher breaks down, and what each method costs to compute
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/rng.hpp"
#include "qre/data/csv_loader.hpp"
#include "qre/risk/backtest.hpp"
#include "qre/risk/options.hpp"

using namespace qre;
using namespace qre::risk::options;

namespace{
const std::string kOut = "cpp/experiments/options/results/";
constexpr int kWindow = 250;
constexpr double kConfidence = 0.99, kLambda = 0.94, kRate = 0.0;
constexpr int kDraws = 2000;

struct BookSpec{
    std::string key, name;
    Book (*make)(double spot, double vol);
};

Book with_hedge(Book b, double spot){                       //add shares to make the book delta-neutral
    const Greeks g = book_greeks(b, Eigen::VectorXd::Constant(1, spot), kRate);
    b.push_back({0, Kind::Stock, -g.delta(0)});
    return b;
}

const std::vector<BookSpec> kBooks = {
    {"covered_call", "Covered call: 100 shares, short 100 calls 5% out of the money, 30 days",
     [](double s, double v){ return Book{{0, Kind::Stock, 100}, {0, Kind::Call, -100, 1.05 * s, 30 / 365.0, v}}; }},
    {"protective_put", "Protective put: 100 shares, long 100 puts 5% out of the money, 30 days",
     [](double s, double v){ return Book{{0, Kind::Stock, 100}, {0, Kind::Put, 100, 0.95 * s, 30 / 365.0, v}}; }},
    {"long_straddle", "Long straddle: 100 calls and 100 puts at the money, 30 days",
     [](double s, double v){ return Book{{0, Kind::Call, 100, s, 30 / 365.0, v}, {0, Kind::Put, 100, s, 30 / 365.0, v}}; }},
    {"short_straddle", "Short straddle: 100 calls and 100 puts at the money, 30 days",
     [](double s, double v){ return Book{{0, Kind::Call, -100, s, 30 / 365.0, v}, {0, Kind::Put, -100, s, 30 / 365.0, v}}; }},
    {"short_straddle_7d", "Short straddle, 7 days to expiry",
     [](double s, double v){ return Book{{0, Kind::Call, -100, s, 7 / 365.0, v}, {0, Kind::Put, -100, s, 7 / 365.0, v}}; }},
    {"hedged_short_straddle", "Short straddle, 30 days, delta-hedged with shares",
     [](double s, double v){ return with_hedge(Book{{0, Kind::Call, -100, s, 30 / 365.0, v}, {0, Kind::Put, -100, s, 30 / 365.0, v}}, s); }},
};

const std::vector<std::string> kMethods = {"delta_normal", "delta_gamma_cf", "hist_delta_gamma", "hist_full", "hist_full_vol",
                                           "fhs_full_vol", "mc_full"};

struct DayResult{
    std::string date;                   //the day of the loss (the forecast was made at the previous close)
    double vix, pnl;                    //VIX at the forecast
    double notional;                    //100 x the day's SPY close: losses and VaR are compared as a share of it
    std::vector<double> var;            //one per method
    bool cf_valid;
};

std::size_t idx(Eigen::Index i){ return static_cast<std::size_t>(i); }
}

int main(){
    const data::PriceTable t = data::load_price_csv("data/market_data/long_history_close.csv");
    const auto col = [&](const std::string& name){
        return static_cast<Eigen::Index>(std::find(t.tickers.begin(), t.tickers.end(), name) - t.tickers.begin()); };
    const Eigen::Index cs = col("SPY"), cv = col("^VIX");
    std::vector<std::string> dates;
    std::vector<double> spy, vix;
    for(Eigen::Index i = 0; i < t.prices.rows(); ++i)
        if(std::isfinite(t.prices(i, cs)) && std::isfinite(t.prices(i, cv))){
            dates.push_back(t.dates[idx(i)]); spy.push_back(t.prices(i, cs)); vix.push_back(t.prices(i, cv) / 100.0); }
    const Eigen::Index n = static_cast<Eigen::Index>(spy.size());
    //r(s) and vix_rel(s) are the moves from day s-1 to s; sigma(s) is the EWMA forecast of r(s+1)'s volatility
    Eigen::VectorXd r = Eigen::VectorXd::Zero(n), vrel = Eigen::VectorXd::Ones(n), sig2(n);
    for(Eigen::Index s = 1; s < n; ++s){ r(s) = std::log(spy[idx(s)] / spy[idx(s - 1)]); vrel(s) = vix[idx(s)] / vix[idx(s - 1)]; }
    sig2(kWindow) = r.segment(1, kWindow).squaredNorm() / kWindow;
    for(Eigen::Index s = kWindow + 1; s < n; ++s) sig2(s) = kLambda * sig2(s - 1) + (1 - kLambda) * r(s) * r(s);
    for(Eigen::Index s = 0; s < kWindow; ++s) sig2(s) = sig2(kWindow);

    Rng rng(2025);
    std::normal_distribution<double> normal(0.0, 1.0);
    Eigen::MatrixXd draws(kDraws, 1);                        //the same draws every day (common random numbers)
    for(Eigen::Index i = 0; i < kDraws; ++i) draws(i, 0) = normal(rng.engine());

    const Eigen::Index first = 2 * kWindow;                  //a full window of EWMA-filtered returns
    std::cout << "Experiment 30: " << dates[idx(first)] << " to " << dates[idx(n - 2)] << ", " << (n - 1 - first)
              << " forecast days, " << kBooks.size() << " books, " << kMethods.size() << " methods\n";
    std::map<std::string, std::vector<DayResult>> res;
    std::map<std::string, double> micros;                    //time per forecast, short straddle only
    for(const auto& b : kBooks){
        auto& out = res[b.key];
        out.reserve(idx(n - first));
        for(Eigen::Index d = first; d < n - 1; ++d){
            const Eigen::VectorXd spot = Eigen::VectorXd::Constant(1, spy[idx(d)]);
            const Book book = b.make(spy[idx(d)], vix[idx(d)]);
            const Eigen::MatrixXd R = r.segment(d - kWindow + 1, kWindow);
            const Eigen::MatrixXd V = vrel.segment(d - kWindow + 1, kWindow);
            Eigen::MatrixXd F(kWindow, 1);                   //filtered: each day's move rescaled to today's volatility
            for(Eigen::Index k = 0; k < kWindow; ++k){
                const Eigen::Index s = d - kWindow + 1 + k;
                F(k, 0) = r(s) / std::sqrt(sig2(s - 1)) * std::sqrt(sig2(d));
            }
            const Eigen::MatrixXd cov = Eigen::MatrixXd::Constant(1, 1, sig2(d));
            const bool time_it = b.key == "short_straddle" && d % 25 == 0;
            const OptionRisk o = option_var_es(book, spot, kRate, kConfidence, cov, R, V, 1, draws);
            const OptionRisk f = option_var_es(book, spot, kRate, kConfidence, cov, F, V, 1);
            if(time_it){
                //time each method alone on the same day
                const auto us = [](auto t_start){ return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_start).count(); };
                auto a = std::chrono::steady_clock::now(); (void)option_var_es(book, spot, kRate, kConfidence, cov); micros["delta_normal + delta_gamma_cf"] += us(a);
                a = std::chrono::steady_clock::now(); (void)option_var_es(book, spot, kRate, kConfidence, cov, R); micros["+ historical (delta-gamma and full)"] += us(a);
                a = std::chrono::steady_clock::now(); (void)option_var_es(book, spot, kRate, kConfidence, cov, R, V); micros["+ historical with vol moves"] += us(a);
                a = std::chrono::steady_clock::now(); (void)option_var_es(book, spot, kRate, kConfidence, cov, Eigen::MatrixXd(), Eigen::MatrixXd(), 1, draws); micros["+ Monte Carlo, 2,000 draws"] += us(a);
                micros["count"] += 1;
            }
            const double next = book_value(book, Eigen::VectorXd::Constant(1, spy[idx(d + 1)]), kRate,
                                           Eigen::VectorXd::Constant(1, vrel(d + 1)), 1 / kTradingDays)
                                - book_value(book, spot, kRate);
            out.push_back({dates[idx(d + 1)], vix[idx(d)] * 100, next, 100.0 * spy[idx(d)],
                           {o.delta_normal.var, o.delta_gamma_cf.var, o.hist_delta_gamma->var, o.hist_full->var,
                            o.hist_full_vol->var, f.hist_full_vol->var, o.mc_full->var},
                           o.delta_gamma_cf.valid});
        }
    }

    //Part 1: coverage over the whole period
    std::ofstream s1(kOut + "coverage.csv");
    s1 << std::fixed;
    s1 << "book,method,days,breaches,breach_rate,kupiec_p,christoffersen_p,mean_var_pct_notional,mean_loss_on_breach_over_var\n";
    std::cout << std::fixed << std::setprecision(2);
    for(const auto& b : kBooks){
        std::cout << "\n" << b.name << "\n";
        for(std::size_t m = 0; m < kMethods.size(); ++m){
            const auto& rows = res[b.key];
            std::vector<bool> br;
            double var_sum = 0, excess = 0;
            for(const auto& x : rows){
                const bool hit = -x.pnl > x.var[m];
                br.push_back(hit);
                var_sum += 100.0 * x.var[m] / x.notional;
                if(hit && x.var[m] > 0) excess += -x.pnl / x.var[m];
            }
            const std::size_t k = static_cast<std::size_t>(std::count(br.begin(), br.end(), true));
            const auto kp = risk::kupiec_pof(br.size(), k, 1 - kConfidence);
            const auto ch = risk::christoffersen_independence(br);
            s1 << b.key << "," << kMethods[m] << "," << br.size() << "," << k << "," << std::setprecision(5)
               << static_cast<double>(k) / static_cast<double>(br.size()) << "," << kp.p_value << "," << ch.p_value << ","
               << var_sum / static_cast<double>(rows.size()) << "," << (k ? excess / static_cast<double>(k) : 0.0) << "\n" << std::setprecision(2);
            std::cout << "  " << std::left << std::setw(18) << kMethods[m] << std::right << std::setw(6) << 100.0 * static_cast<double>(k) / static_cast<double>(br.size())
                      << "% breaches   mean VaR " << std::setw(6) << var_sum / static_cast<double>(rows.size()) << "% of notional   Kupiec p " << std::setprecision(4) << kp.p_value << std::setprecision(2) << "\n";
        }
    }

    //Part 2: by market regime
    std::ofstream s2(kOut + "regimes.csv");
    s2 << "book,method,regime,days,breaches,breach_rate\n";
    const std::vector<std::pair<std::string, std::pair<double, double>>> regimes = {
        {"calm (VIX < 20)", {0, 20}}, {"normal (20 to 30)", {20, 30}}, {"stressed (VIX >= 30)", {30, 1e9}}};
    for(const auto& b : kBooks) for(std::size_t m = 0; m < kMethods.size(); ++m) for(const auto& [rn, rg] : regimes){
        std::size_t days = 0, k = 0;
        for(const auto& x : res[b.key]) if(x.vix >= rg.first && x.vix < rg.second){ ++days; k += -x.pnl > x.var[m]; }
        s2 << b.key << "," << kMethods[m] << "," << rn << "," << days << "," << k << "," << std::setprecision(5)
           << (days ? static_cast<double>(k) / static_cast<double>(days) : 0.0) << std::setprecision(2) << "\n";
    }

    //Part 3: the five worst days of each book
    std::ofstream s3(kOut + "worst_days.csv");
    s3 << std::fixed;
    s3 << "book,loss_date,vix_at_forecast,loss_pct_notional";
    for(const auto& m : kMethods) s3 << "," << m;
    s3 << "\n";
    for(const auto& b : kBooks){
        auto rows = res[b.key];
        std::partial_sort(rows.begin(), rows.begin() + 5, rows.end(), [](const DayResult& a, const DayResult& c){ return a.pnl / a.notional < c.pnl / c.notional; });
        for(int i = 0; i < 5; ++i){
            const DayResult& x = rows[idx(i)];
            s3 << b.key << "," << x.date << "," << x.vix << "," << std::setprecision(3) << -100.0 * x.pnl / x.notional;
            for(double v : x.var) s3 << "," << 100.0 * v / x.notional;
            s3 << std::setprecision(2);
            s3 << "\n";
        }
    }

    //Part 4: Cornish-Fisher validity, and cost
    std::ofstream s4(kOut + "cornish_fisher.csv");
    s4 << "book,days,invalid_days,invalid_share\n";
    for(const auto& b : kBooks){
        const auto& rows = res[b.key];
        const auto bad = std::count_if(rows.begin(), rows.end(), [](const DayResult& x){ return !x.cf_valid; });
        s4 << b.key << "," << rows.size() << "," << bad << "," << std::setprecision(5) << static_cast<double>(bad) / static_cast<double>(rows.size()) << std::setprecision(2) << "\n";
    }
    std::ofstream s5(kOut + "timing.csv");
    s5 << std::fixed;
    s5 << "methods,microseconds_per_forecast\n";
    const double c = micros["count"];
    for(const auto& [k, v] : micros) if(k != "count") s5 << "\"" << k << "\"," << std::setprecision(1) << v / c << "\n";
    std::cout << "\nwrote " << kOut << "\n";
    return 0;
}

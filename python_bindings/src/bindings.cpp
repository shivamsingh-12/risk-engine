//Phase 27: qre_native._core, the C++ engine for Python (pybind11). The Python API and its documentation are in
//src/qre_native/__init__.py; this file only converts types. NumPy arrays come in as Eigen matrices (copied once),
//the GIL is released while the engine computes, and every input check of the engine raises ValueError.
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "qre/core/exceptions.hpp"
#include "qre/pricing/black_scholes.hpp"
#include "qre/risk/backtest.hpp"
#include "qre/risk/liquidity.hpp"
#include "qre/risk/tail_greeks.hpp"

namespace py = pybind11;
using qre::risk::BacktestMethod;

namespace{
    BacktestMethod method(const std::string& m){
        if(m == "historical") return BacktestMethod::Historical;
        if(m == "parametric") return BacktestMethod::Parametric;
        if(m == "monte_carlo") return BacktestMethod::MonteCarlo;
        if(m == "ewma") return BacktestMethod::EwmaParametric;
        if(m == "fhs") return BacktestMethod::FilteredHistorical;
        if(m == "garch") return BacktestMethod::GarchParametric;
        if(m == "fhs_garch") return BacktestMethod::GarchFiltered;
        if(m == "garch_t") return BacktestMethod::GarchStudentT;
        if(m == "garch_evt") return BacktestMethod::GarchEvt;
        throw py::value_error("unknown method '" + m + "'; see qre_native.METHODS");
    }

    void check_portfolio(const Eigen::MatrixXd& prices, const Eigen::VectorXd& w, long window, bool backtest){
        if(prices.cols() != w.size()) throw py::value_error("prices has " + std::to_string(prices.cols()) + " columns for " + std::to_string(w.size()) + " weights");
        if(window < 2) throw py::value_error("window must be at least 2");
        const long need = window + (backtest ? 2 : 1);
        if(prices.rows() < need) throw py::value_error("need at least " + std::to_string(need) + " rows of prices for a window of " + std::to_string(window));
        if(!prices.allFinite() || (prices.array() <= 0.0).any()) throw py::value_error("prices must be finite and positive");
        if(!w.allFinite()) throw py::value_error("weights must be finite");
    }

    qre::pricing::BSParams bs(double s, double k, double r, double v, double t, bool call){
        return {s, k, r, v, t, call ? qre::pricing::OptionType::Call : qre::pricing::OptionType::Put};
    }
    //vectorized Greeks: NaN where an input is out of range, as NumPy would
    template<double (*F)(const qre::pricing::BSParams&)>
    double greek(double s, double k, double r, double v, double t, bool call){
        if(!(s > 0) || !(k > 0) || !(v > 0) || !(t > 0)) return std::numeric_limits<double>::quiet_NaN();
        return F(bs(s, k, r, v, t, call));
    }
}

PYBIND11_MODULE(_core, m){
    m.doc() = "qre C++ engine (see qre_native for the documented API)";
    m.attr("__version__") = QRE_NATIVE_VERSION;
    py::register_exception<qre::InvalidInputError>(m, "InvalidInput", PyExc_ValueError);

    m.def("bs_price", py::vectorize(greek<qre::pricing::price>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));
    m.def("bs_delta", py::vectorize(greek<qre::pricing::delta>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));
    m.def("bs_gamma", py::vectorize(greek<qre::pricing::gamma>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));
    m.def("bs_vega", py::vectorize(greek<qre::pricing::vega>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));
    m.def("bs_theta", py::vectorize(greek<qre::pricing::theta>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));
    m.def("bs_rho", py::vectorize(greek<qre::pricing::rho>), py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"), py::arg("time"), py::arg("call"));

    m.def("var_es", [](const Eigen::MatrixXd& prices, const Eigen::VectorXd& weights, const std::string& meth, double confidence,
                       long window, double lam, std::size_t n_paths, std::uint64_t seed){
        if(!(confidence > 0.5 && confidence < 1.0)) throw py::value_error("confidence must be in (0.5, 1)");
        check_portfolio(prices, weights, window, false);
        const BacktestMethod bm = method(meth);
        py::gil_scoped_release nogil;
        const auto f = qre::risk::forecast_var_es(prices, weights, prices.rows(), window, confidence, bm, n_paths, seed, 252, lam);
        return std::pair<double, double>{f.var, f.es};
    }, py::arg("prices"), py::arg("weights"), py::arg("method"), py::arg("confidence"), py::arg("window"), py::arg("lam"),
       py::arg("n_paths"), py::arg("seed"));

    m.def("rolling_backtest", [](const Eigen::MatrixXd& prices, const Eigen::VectorXd& weights, const std::string& meth, double confidence,
                                 long window, double lam, std::size_t n_paths, std::uint64_t seed){
        if(!(confidence > 0.5 && confidence < 1.0)) throw py::value_error("confidence must be in (0.5, 1)");
        check_portfolio(prices, weights, window, true);
        const BacktestMethod bm = method(meth);
        qre::risk::BacktestSeries s;
        qre::risk::BacktestSummary sm{};
        {
            py::gil_scoped_release nogil;
            s = qre::risk::rolling_backtest(prices, weights, window, confidence, bm, n_paths, seed, 252, lam);
            sm = qre::risk::summarize(s, confidence);
        }
        py::dict out;
        out["rows"] = py::array_t<long>(static_cast<py::ssize_t>(s.rows.size()), s.rows.data());
        out["var"] = py::array_t<double>(static_cast<py::ssize_t>(s.var.size()), s.var.data());
        out["es"] = py::array_t<double>(static_cast<py::ssize_t>(s.es.size()), s.es.data());
        out["loss"] = py::array_t<double>(static_cast<py::ssize_t>(s.loss.size()), s.loss.data());
        out["n_obs"] = sm.n_obs;
        out["n_breaches"] = sm.n_breaches;
        out["breach_rate"] = sm.breach_rate;
        out["kupiec_lr"] = sm.kupiec.lr;
        out["kupiec_p"] = sm.kupiec.p_value;
        out["christoffersen_lr"] = sm.christoffersen.lr;
        out["christoffersen_p"] = sm.christoffersen.p_value;
        out["cc_lr"] = sm.conditional.lr;
        out["cc_p"] = sm.conditional.p_value;
        out["traffic_light"] = qre::risk::to_string(sm.traffic_light);
        out["z2"] = sm.z2;
        return out;
    }, py::arg("prices"), py::arg("weights"), py::arg("method"), py::arg("confidence"), py::arg("window"), py::arg("lam"),
       py::arg("n_paths"), py::arg("seed"));

    //Phase 40: VaR/ES sensitivities of an option book by AAD. Positions: (underlying, kind, quantity, strike, expiry, vol)
    m.def("option_tail_greeks", [](const std::vector<std::tuple<long, std::string, double, double, double, double>>& positions,
                                   const Eigen::VectorXd& spots, double rate, const Eigen::MatrixXd& returns, double confidence,
                                   const Eigen::MatrixXd& vol_rel, int horizon_days){
        namespace o = qre::risk::options;
        o::Book book;
        for(const auto& [u, k, q, strike, expiry, vol] : positions){
            const o::Kind kind = k == "call" ? o::Kind::Call : k == "put" ? o::Kind::Put : k == "stock" ? o::Kind::Stock
                               : throw py::value_error("kind must be call, put or stock");
            book.push_back({static_cast<Eigen::Index>(u), kind, q, strike, expiry, vol});
        }
        o::TailGreeks g;
        {
            py::gil_scoped_release nogil;
            g = o::tail_greeks(book, spots, rate, returns, confidence, vol_rel, horizon_days);
        }
        py::dict out;
        out["var"] = g.var; out["es"] = g.es; out["tail_days"] = g.tail_days;
        out["var_spot"] = g.var_spot; out["es_spot"] = g.es_spot; out["var_vol"] = g.var_vol; out["es_vol"] = g.es_vol;
        out["var_qty"] = g.var_qty; out["es_qty"] = g.es_qty; out["var_rate"] = g.var_rate; out["es_rate"] = g.es_rate;
        return out;
    }, py::arg("positions"), py::arg("spots"), py::arg("rate"), py::arg("returns"), py::arg("confidence"),
       py::arg("vol_rel"), py::arg("horizon_days"));

    //Phase 42: liquidity-adjusted VaR and ES
    m.def("liquidity_risk", [](const Eigen::VectorXd& values, const Eigen::VectorXd& adv, const Eigen::MatrixXd& cov,
                               double confidence, double y, double half_spread, const std::vector<double>& participations){
        const auto r = qre::risk::liquidity::liquidity_risk(values, adv, cov, confidence, y, half_spread, participations);
        py::dict out;
        out["var"] = r.var; out["es"] = r.es; out["immediate_cost"] = r.immediate_cost;
        out["lvar_immediate"] = r.lvar_immediate; out["les_immediate"] = r.les_immediate;
        out["best_participation"] = r.best_participation; out["best_days"] = r.best_days;
        out["lvar_best"] = r.lvar_best; out["les_best"] = r.les_best; out["cost_best"] = r.cost_best;
        out["cost_by_position"] = r.cost_by_position;
        py::list table;
        for(const auto& row : r.table){
            py::dict d;
            d["participation"] = row.participation; d["days"] = row.days; d["cost"] = row.cost;
            d["var"] = row.var; d["es"] = row.es; d["lvar"] = row.lvar; d["les"] = row.les;
            table.append(d);
        }
        out["table"] = table;
        return out;
    }, py::arg("values"), py::arg("adv"), py::arg("cov"), py::arg("confidence"), py::arg("y"), py::arg("half_spread"),
       py::arg("participations"));
}

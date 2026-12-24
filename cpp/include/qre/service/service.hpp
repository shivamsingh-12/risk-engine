#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <future>
#include <list>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>
#include "qre/core/exceptions.hpp"
#include "qre/pricing/black_scholes.hpp"
#include "qre/risk/backtest.hpp"
#include "qre/service/http.hpp"
#include "qre/service/json.hpp"
#include "qre/service/metrics.hpp"
#include "qre/service/openapi.hpp"

//Phase 27: the risk engine as an HTTP/JSON service (qre_serve). Routes (openapi.hpp has the full contract):
//  POST /v1/var               next-day VaR and ES of a portfolio, by any of the nine methods, at one or more levels
//  POST /v1/backtest          rolling backtest per method: breaches, Kupiec, Christoffersen, traffic light, Z2
//  POST /v1/options/price     Black-Scholes prices and Greeks, many options per request
//  GET  /v1/methods           the method names
//  GET  /healthz, /readyz     alive; ready (503 while draining)
//  GET  /metrics              Prometheus
//  GET  /openapi.json         the contract
//Inputs are checked before any work: a bad field is a 422 naming it by JSON pointer (e.g. /weights/2), a body that
//is not JSON is a 400 with the byte offset. Work is bounded (rows, assets, paths, backtest forecasts), so no single
//request can hold a worker for long. Results of /v1/var and /v1/backtest are deterministic (Monte Carlo uses a seed),
//so they are cached by their canonical request; identical requests in flight at the same time are computed once.
namespace qre::service{
    inline constexpr const char* kVersion = "1.0.0";

    struct ValidationError : std::runtime_error{
        std::string path;
        ValidationError(std::string p, const std::string& msg) : std::runtime_error(msg), path(std::move(p)) {}
    };

    struct Limits{
        Eigen::Index max_rows = 10'000;
        Eigen::Index max_assets = 100;
        std::size_t max_paths = 200'000;
        std::size_t max_forecasts = 20'000;          //rows tested x methods, per backtest
        std::size_t max_garch_forecasts = 2'000;     //GARCH methods refit every day: much slower
        std::size_t max_options = 10'000;
    };

    // ---------------------------------------------------------------------------------------- input checks
    namespace check{
        using json::Value;
        //paths are string_views: these return references into the request, never into a temporary path string
        inline std::string at(std::string_view path, std::string_view key){ return std::string(path) + "/" + std::string(key); }
        inline std::string at(std::string_view path, std::size_t i){ return std::string(path) + "/" + std::to_string(i); }

        inline const Value& object(const Value& v, std::string_view path){
            if(!v.is_object()) throw ValidationError(path.empty() ? "/" : std::string(path), std::string("must be an object, not ") + json::type_name(v.type()));
            return v;
        }
        inline const Value* opt(const Value& obj, std::string_view key){ return obj.find(key); }
        inline const Value& req(const Value& obj, std::string_view key, std::string_view path){
            const Value* v = obj.find(key);
            if(!v) throw ValidationError(at(path, key), "is required");
            return *v;
        }
        inline void only(const Value& obj, std::initializer_list<std::string_view> allowed, std::string_view path){
            for(const auto& [k, v] : obj.as_object()){
                if(std::find(allowed.begin(), allowed.end(), k) == allowed.end()) throw ValidationError(at(path, k), "is not a known field");
            }
        }
        inline double number(const Value& v, const std::string& path, double lo, double hi, bool lo_open = false, bool hi_open = false){
            if(!v.is_number()) throw ValidationError(path, std::string("must be a number, not ") + json::type_name(v.type()));
            const double d = v.as_number();
            if(d < lo || d > hi || (lo_open && d == lo) || (hi_open && d == hi)){
                char b[160];
                std::snprintf(b, sizeof(b), "must be in %s%g, %g%s", lo_open ? "(" : "[", lo, hi, hi_open ? ")" : "]");
                throw ValidationError(path, b);
            }
            return d;
        }
        inline long integer(const Value& v, const std::string& path, long lo, long hi){
            const double d = number(v, path, static_cast<double>(lo), static_cast<double>(hi));
            if(d != std::floor(d)) throw ValidationError(path, "must be a whole number");
            return static_cast<long>(d);
        }
        inline const std::string& string(const Value& v, std::string_view path){
            if(!v.is_string()) throw ValidationError(std::string(path), std::string("must be a string, not ") + json::type_name(v.type()));
            return v.as_string();
        }
        inline const json::Array& array(const Value& v, std::string_view path, std::size_t min_n, std::size_t max_n){
            if(!v.is_array()) throw ValidationError(std::string(path), std::string("must be an array, not ") + json::type_name(v.type()));
            const auto& a = v.as_array();
            if(a.size() < min_n || a.size() > max_n)
                throw ValidationError(std::string(path), "must have " + std::to_string(min_n) + " to " + std::to_string(max_n) + " items, has " + std::to_string(a.size()));
            return a;
        }
        inline Eigen::VectorXd vector(const Value& v, const std::string& path, std::size_t min_n, std::size_t max_n){
            const auto& a = array(v, path, min_n, max_n);
            Eigen::VectorXd out(static_cast<Eigen::Index>(a.size()));
            for(std::size_t i = 0; i < a.size(); ++i){
                if(!a[i].is_number()) throw ValidationError(at(path, i), "must be a number");
                out(static_cast<Eigen::Index>(i)) = a[i].as_number();
            }
            return out;
        }
        //rows of equal length, every value a number
        inline Eigen::MatrixXd matrix(const Value& v, const std::string& path, Eigen::Index min_rows, Eigen::Index max_rows, Eigen::Index max_cols){
            const auto& rows = array(v, path, static_cast<std::size_t>(min_rows), static_cast<std::size_t>(max_rows));
            const auto& first = array(rows[0], at(path, 0), 1, static_cast<std::size_t>(max_cols));
            Eigen::MatrixXd m(static_cast<Eigen::Index>(rows.size()), static_cast<Eigen::Index>(first.size()));
            for(std::size_t i = 0; i < rows.size(); ++i){
                const auto& r = array(rows[i], at(path, i), first.size(), first.size());
                for(std::size_t j = 0; j < r.size(); ++j){
                    if(!r[j].is_number()) throw ValidationError(at(at(path, i), j), "must be a number");
                    m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = r[j].as_number();
                }
            }
            return m;
        }
    }

    // ---------------------------------------------------------------------------------------- methods
    struct MethodInfo{ const char* name; risk::BacktestMethod m; bool garch; const char* summary; };
    inline const std::vector<MethodInfo>& methods(){
        static const std::vector<MethodInfo> list = {
            {"historical", risk::BacktestMethod::Historical, false, "empirical quantile of the window's portfolio returns"},
            {"parametric", risk::BacktestMethod::Parametric, false, "normal, sample covariance of the window"},
            {"monte_carlo", risk::BacktestMethod::MonteCarlo, false, "normal simulation with the sample covariance (seeded)"},
            {"ewma", risk::BacktestMethod::EwmaParametric, false, "normal, EWMA covariance (lambda)"},
            {"fhs", risk::BacktestMethod::FilteredHistorical, false, "filtered historical simulation, EWMA volatility"},
            {"garch", risk::BacktestMethod::GarchParametric, true, "GARCH(1,1), normal shocks"},
            {"fhs_garch", risk::BacktestMethod::GarchFiltered, true, "GARCH(1,1) filtered historical simulation"},
            {"garch_t", risk::BacktestMethod::GarchStudentT, true, "GARCH(1,1), Student-t shocks"},
            {"garch_evt", risk::BacktestMethod::GarchEvt, true, "GARCH(1,1) filter with a generalized Pareto tail"},
            {"hmm", risk::BacktestMethod::Hmm, true, "two-regime hidden Markov model, tomorrow's loss a normal mixture (Phase 32)"},
        };
        return list;
    }
    inline const MethodInfo* method(std::string_view name){
        for(const auto& m : methods()) if(name == m.name) return &m;
        return nullptr;
    }

    //The portfolio part shared by /v1/var and /v1/backtest
    struct PortfolioInput{
        Eigen::MatrixXd prices;
        Eigen::VectorXd weights;
        Eigen::Index window = 250;
        std::vector<double> confidence;
        std::vector<const MethodInfo*> methods;
        double value = 1.0;
        double lam = 0.94;
        std::size_t n_paths = 20'000;
        std::uint64_t seed = 42;
    };

    inline PortfolioInput read_portfolio(const json::Value& body, const Limits& lim, bool backtest, Eigen::Index default_window){
        const bool single_confidence = backtest;     //a backtest tests one level, and needs one more row
        using namespace check;
        object(body, "");
        only(body, {"prices", "returns", "weights", "window", "confidence", "methods", "value", "lambda", "n_paths", "seed", "include_series"}, "");
        PortfolioInput in;
        const Value* p = opt(body, "prices");
        const Value* r = opt(body, "returns");
        if((p != nullptr) == (r != nullptr)) throw ValidationError("/prices", "give exactly one of prices and returns");
        if(p){
            in.prices = matrix(*p, "/prices", 3, lim.max_rows, lim.max_assets);
            for(Eigen::Index i = 0; i < in.prices.rows(); ++i) for(Eigen::Index j = 0; j < in.prices.cols(); ++j){
                const double x = in.prices(i, j);
                if(!(x > 0.0) || !std::isfinite(x)) throw ValidationError(at(at("/prices", static_cast<std::size_t>(i)), static_cast<std::size_t>(j)), "prices must be positive");
            }
        } else {
            //returns are compounded into prices that start at 1; the engine takes them back to the same returns
            const Eigen::MatrixXd ret = matrix(*r, "/returns", 2, lim.max_rows - 1, lim.max_assets);
            in.prices.resize(ret.rows() + 1, ret.cols());
            in.prices.row(0).setOnes();
            for(Eigen::Index i = 0; i < ret.rows(); ++i) for(Eigen::Index j = 0; j < ret.cols(); ++j){
                const double x = ret(i, j);
                if(!(x > -1.0) || x > 10.0) throw ValidationError(at(at("/returns", static_cast<std::size_t>(i)), static_cast<std::size_t>(j)), "returns must be in (-1, 10]");
                in.prices(i + 1, j) = in.prices(i, j) * (1.0 + x);
            }
        }
        const std::string src = p ? "/prices" : "/returns";
        in.weights = vector(req(body, "weights", ""), "/weights", 1, static_cast<std::size_t>(lim.max_assets));
        if(in.weights.size() != in.prices.cols())
            throw ValidationError("/weights", "has " + std::to_string(in.weights.size()) + " weights for " + std::to_string(in.prices.cols()) + " assets");
        for(Eigen::Index j = 0; j < in.weights.size(); ++j) number(json::Value(in.weights(j)), at("/weights", static_cast<std::size_t>(j)), -10.0, 10.0);
        if(in.weights.cwiseAbs().sum() == 0.0) throw ValidationError("/weights", "cannot all be zero");

        const Eigen::Index max_window = in.prices.rows() - 1 - (single_confidence ? 1 : 0);
        in.window = std::min(default_window, max_window);
        if(const Value* w = opt(body, "window")) in.window = integer(*w, "/window", 2, std::max<long>(2, static_cast<long>(max_window)));
        if(in.window > max_window)
            throw ValidationError(src, "needs at least " + std::to_string(in.window + 1 + (single_confidence ? 1 : 0)) + " rows of prices for a window of " + std::to_string(in.window));

        in.confidence = {0.99};
        if(const Value* c = opt(body, "confidence")){
            if(c->is_array()){
                if(single_confidence) throw ValidationError("/confidence", "takes one level here");
                in.confidence.clear();
                const auto& a = array(*c, "/confidence", 1, 5);
                for(std::size_t i = 0; i < a.size(); ++i) in.confidence.push_back(number(a[i], at("/confidence", i), 0.5, 1.0, true, true));
            } else in.confidence = {number(*c, "/confidence", 0.5, 1.0, true, true)};
        }
        if(const Value* m = opt(body, "methods")){
            const auto& a = array(*m, "/methods", 1, methods().size());
            for(std::size_t i = 0; i < a.size(); ++i){
                const MethodInfo* mi = method(string(a[i], at("/methods", i)));
                if(!mi) throw ValidationError(at("/methods", i), "unknown method; GET /v1/methods lists them");
                if(std::find(in.methods.begin(), in.methods.end(), mi) != in.methods.end()) throw ValidationError(at("/methods", i), "is listed twice");
                in.methods.push_back(mi);
            }
        } else in.methods = {method("historical"), method("parametric"), method("ewma"), method("fhs")};
        if(const Value* v = opt(body, "value")) in.value = number(*v, "/value", 0.0, 1e15, true);
        if(const Value* v = opt(body, "lambda")) in.lam = number(*v, "/lambda", 0.0, 1.0, true, true);
        if(const Value* v = opt(body, "n_paths")) in.n_paths = static_cast<std::size_t>(integer(*v, "/n_paths", 100, static_cast<long>(lim.max_paths)));
        if(const Value* v = opt(body, "seed")) in.seed = static_cast<std::uint64_t>(integer(*v, "/seed", 0, 1L << 52));
        return in;
    }

    // ---------------------------------------------------------------------------------------- handlers (pure)
    inline json::Value var_result(const PortfolioInput& in){
        json::Value results = json::Value::array();
        for(const MethodInfo* m : in.methods){
            for(double c : in.confidence){
                const risk::VarEs f = risk::forecast_var_es(in.prices, in.weights, in.prices.rows(), in.window, c, m->m, in.n_paths, in.seed, 252, in.lam);
                results.push(json::Value::object().set("method", m->name).set("confidence", c).set("var", f.var).set("es", f.es)
                             .set("var_value", f.var * in.value).set("es_value", f.es * in.value));
            }
        }
        return json::Value::object().set("rows", in.prices.rows()).set("assets", in.prices.cols()).set("window", in.window)
                                     .set("value", in.value).set("results", results);
    }

    inline json::Value backtest_result(const PortfolioInput& in, const Limits& lim, bool series){
        const std::size_t n = static_cast<std::size_t>(in.prices.rows() - in.window - 1);
        std::size_t garch = 0;
        for(const auto* m : in.methods) garch += m->garch;
        if(n * in.methods.size() > lim.max_forecasts)
            throw ValidationError("/methods", "this backtest needs " + std::to_string(n * in.methods.size()) + " forecasts; the limit is " + std::to_string(lim.max_forecasts));
        if(n * garch > lim.max_garch_forecasts)
            throw ValidationError("/methods", "GARCH and regime methods refit every day: " + std::to_string(n * garch) + " such forecasts asked for, the limit is " + std::to_string(lim.max_garch_forecasts));
        const double c = in.confidence[0];
        json::Value out = json::Value::array();
        for(const MethodInfo* m : in.methods){
            const risk::BacktestSeries s = risk::rolling_backtest(in.prices, in.weights, in.window, c, m->m, in.n_paths, in.seed, 252, in.lam);
            const risk::BacktestSummary sm = risk::summarize(s, c);
            json::Value r = json::Value::object().set("method", m->name).set("forecasts", sm.n_obs).set("breaches", sm.n_breaches)
                .set("breach_rate", sm.breach_rate).set("expected_rate", 1.0 - c)
                .set("kupiec", json::Value::object().set("lr", sm.kupiec.lr).set("p_value", sm.kupiec.p_value))
                .set("christoffersen", json::Value::object().set("lr", sm.christoffersen.lr).set("p_value", sm.christoffersen.p_value))
                .set("conditional_coverage", json::Value::object().set("lr", sm.conditional.lr).set("p_value", sm.conditional.p_value))
                .set("traffic_light", risk::to_string(sm.traffic_light)).set("z2", sm.z2);
            if(series){
                json::Value var = json::Value::array(), es = json::Value::array(), loss = json::Value::array();
                for(std::size_t i = 0; i < s.var.size(); ++i){ var.push(s.var[i]); es.push(s.es[i]); loss.push(s.loss[i]); }
                r.set("var", var).set("es", es).set("loss", loss);
            }
            out.push(r);
        }
        return json::Value::object().set("rows", in.prices.rows()).set("window", in.window).set("confidence", c).set("results", out);
    }

    inline json::Value options_result(const json::Value& body, const Limits& lim){
        using namespace check;
        object(body, "");
        only(body, {"options"}, "");
        const auto& a = array(req(body, "options", ""), "/options", 1, lim.max_options);
        json::Value out = json::Value::array();
        for(std::size_t i = 0; i < a.size(); ++i){
            const std::string p = at("/options", i);
            object(a[i], p);
            only(a[i], {"type", "spot", "strike", "rate", "vol", "time"}, p);
            const std::string& t = string(req(a[i], "type", p), at(p, "type"));
            if(t != "call" && t != "put") throw ValidationError(at(p, "type"), "must be \"call\" or \"put\"");
            pricing::BSParams b{
                number(req(a[i], "spot", p), at(p, "spot"), 0.0, 1e9, true),
                number(req(a[i], "strike", p), at(p, "strike"), 0.0, 1e9, true),
                opt(a[i], "rate") ? number(*opt(a[i], "rate"), at(p, "rate"), -0.5, 1.0) : 0.0,
                number(req(a[i], "vol", p), at(p, "vol"), 0.0, 10.0, true),
                number(req(a[i], "time", p), at(p, "time"), 0.0, 100.0, true),
                t == "call" ? pricing::OptionType::Call : pricing::OptionType::Put};
            out.push(json::Value::object().set("price", pricing::price(b)).set("delta", pricing::delta(b)).set("gamma", pricing::gamma(b))
                     .set("vega", pricing::vega(b)).set("theta", pricing::theta(b)).set("rho", pricing::rho(b)));
        }
        return json::Value::object().set("results", out);
    }

    // ---------------------------------------------------------------------------------------- cache
    //LRU by bytes, keyed by route + canonical request. In-flight requests with the same key wait for the first one.
    class Cache{
    public:
        explicit Cache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

        using Body = std::shared_ptr<const std::string>;

        //the cached answer, or nullptr
        Body find(const std::string& key){
            if(max_bytes_ == 0) return nullptr;
            std::lock_guard<std::mutex> lk(mu_);
            auto it = index_.find(key);
            if(it == index_.end()) return nullptr;
            lru_.splice(lru_.begin(), lru_, it->second);
            hits_++;
            return it->second->second;
        }
        //a second key for an answer already computed (the body is shared, not copied)
        void put(const std::string& key, Body body){
            if(max_bytes_ == 0) return;
            std::lock_guard<std::mutex> lk(mu_);
            if(index_.count(key) == 0) insert(key, std::move(body));
        }

        //compute() runs at most once per key at a time; returns (body, hit)
        template<class F>
        std::pair<Body, bool> get_or_compute(const std::string& key, F&& compute){
            if(max_bytes_ == 0) return {std::make_shared<const std::string>(compute()), false};
            std::shared_future<Body> wait;
            std::promise<Body> mine;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = index_.find(key);
                if(it != index_.end()){
                    lru_.splice(lru_.begin(), lru_, it->second);
                    hits_++;
                    return {it->second->second, true};
                }
                auto f = inflight_.find(key);
                if(f != inflight_.end()){ wait = f->second; coalesced_++; }
                else { inflight_.emplace(key, mine.get_future().share()); misses_++; }
            }
            if(wait.valid()) return {wait.get(), true};           //rethrows the first caller's error, if any
            try{
                Body body = std::make_shared<const std::string>(compute());
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    insert(key, body);
                    inflight_.erase(key);
                }
                mine.set_value(body);
                return {body, false};
            } catch(...){
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    inflight_.erase(key);
                }
                mine.set_exception(std::current_exception());
                throw;
            }
        }

        std::size_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return bytes_; }
        std::size_t entries() const { std::lock_guard<std::mutex> lk(mu_); return index_.size(); }
        std::uint64_t hits() const { return hits_; }
        std::uint64_t misses() const { return misses_; }
        std::uint64_t coalesced() const { return coalesced_; }
        std::uint64_t evictions() const { return evictions_; }

    private:
        using Entry = std::pair<std::string, Body>;
        std::size_t max_bytes_, bytes_ = 0;
        mutable std::mutex mu_;
        std::list<Entry> lru_;
        std::unordered_map<std::string, std::list<Entry>::iterator> index_;
        std::unordered_map<std::string, std::shared_future<Body>> inflight_;
        std::atomic<std::uint64_t> hits_{0}, misses_{0}, coalesced_{0}, evictions_{0};

        void insert(const std::string& key, Body body){
            const std::size_t sz = key.size() + body->size();
            if(sz > max_bytes_ / 4) return;                        //one answer may not take over the cache
            lru_.emplace_front(key, std::move(body));
            index_[key] = lru_.begin();
            bytes_ += sz;
            while(bytes_ > max_bytes_ && !lru_.empty()){
                const auto& last = lru_.back();
                bytes_ -= last.first.size() + last.second->size();
                index_.erase(last.first);
                lru_.pop_back();
                evictions_++;
            }
        }
    };

    // ---------------------------------------------------------------------------------------- the service
    struct Options{
        Limits limits;
        std::size_t cache_bytes = 64u << 20;
        bool access_log = true;
        bool raw_key = true;            //look repeats up by their exact bytes before parsing (Experiment 32)
        json::Limits json;
        std::FILE* log = stderr;
    };

    class Service{
    public:
        explicit Service(Options o = {}) : opt_(std::move(o)), cache_(opt_.cache_bytes) {
            requests_ = &reg_.counter("qre_http_requests_total", "HTTP requests answered, by route and status code");
            latency_ = &reg_.histogram("qre_http_request_duration_seconds", "Time from a complete request to its answer, by route", metrics::latency_buckets());
            compute_ = &reg_.histogram("qre_compute_duration_seconds", "Time spent computing (cache misses only), by route", metrics::latency_buckets());
            in_flight_ = 0;
            reg_.gauge("qre_requests_in_flight", "Requests being answered now", [this]{ return static_cast<double>(in_flight_.load()); });
            reg_.gauge("qre_cache_bytes", "Bytes held by the result cache", [this]{ return static_cast<double>(cache_.bytes()); });
            reg_.gauge("qre_cache_entries", "Results held by the cache", [this]{ return static_cast<double>(cache_.entries()); });
            reg_.counter_fn("qre_cache_hits_total", "Answers served from the cache", [this]{ return static_cast<double>(cache_.hits()); });
            reg_.counter_fn("qre_cache_misses_total", "Answers computed", [this]{ return static_cast<double>(cache_.misses()); });
            reg_.counter_fn("qre_cache_coalesced_total", "Requests that waited for an identical one in flight", [this]{ return static_cast<double>(cache_.coalesced()); });
            reg_.counter_fn("qre_cache_evictions_total", "Results dropped to stay under the size limit", [this]{ return static_cast<double>(cache_.evictions()); });
            reg_.gauge("qre_build_info", std::string("Version ") + kVersion + " (always 1)", []{ return 1.0; });
        }

        metrics::Registry& registry(){ return reg_; }
        const Cache& cache() const { return cache_; }

        //Server-level numbers (connections, protocol errors) are registered once the server exists
        void attach(const http::Server& s){
            server_ = &s;
            reg_.gauge("qre_connections_open", "Connections being served by a worker", [&s]{ return static_cast<double>(s.stats().connections_open.load()); });
            reg_.gauge("qre_connections_queued", "Accepted connections waiting for a worker", [&s]{ return static_cast<double>(s.stats().queued.load()); });
            reg_.counter_fn("qre_connections_total", "Connections accepted", [&s]{ return static_cast<double>(s.stats().connections_total.load()); });
            reg_.counter_fn("qre_connections_refused_total", "Connections refused over the limit", [&s]{ return static_cast<double>(s.stats().connections_refused.load()); });
            reg_.counter_fn("qre_http_protocol_errors_total", "Requests the server rejected before routing (malformed, too large, too slow)", [&s]{ return static_cast<double>(s.stats().protocol_errors.load()); });
        }

        http::Response handle(const http::Request& rq){
            in_flight_++;
            metrics::Phases ph;
            const metrics::TraceContext tc = metrics::continue_trace(rq.header("traceparent"));
            std::string route = "other";
            http::Response res;
            std::string cache_state;
            try{
                res = route_request(rq, route, ph, cache_state);
            } catch(const ValidationError& e){
                res = http::Response{422, "application/json", json::dump(json::Value::object().set("error", e.what()).set("path", e.path)), {}};
            } catch(const json::ParseError& e){
                res = http::Response{400, "application/json", json::dump(json::Value::object().set("error", std::string("body is not valid JSON: ") + e.what()).set("offset", e.offset)), {}};
            } catch(const InvalidInputError& e){
                res = http::Response{422, "application/json", json::dump(json::Value::object().set("error", e.what())), {}};
            } catch(const std::exception& e){
                res = http::error(500, "internal error");
                log_line("error", tc, rq, 500, route, ph, e.what());
            }
            if(!cache_state.empty()) res.add("X-Cache", cache_state);
            res.add("traceparent", tc.traceparent());
            const std::string timing = ph.server_timing();
            if(!timing.empty()) res.add("Server-Timing", timing);
            const double secs = ph.total_ms() / 1000.0;
            requests_->get({{"route", route}, {"code", std::to_string(res.status)}}).inc();
            latency_->get({{"route", route}}).observe(secs);
            if(opt_.access_log && route != "metrics" && route != "healthz") log_line("info", tc, rq, res.status, route, ph, nullptr);
            in_flight_--;
            return res;
        }

    private:
        Options opt_;
        metrics::Registry reg_;
        metrics::Family<metrics::Counter>* requests_;
        metrics::Family<metrics::Histogram>* latency_;
        metrics::Family<metrics::Histogram>* compute_;
        std::atomic<long> in_flight_{0};
        Cache cache_;
        const http::Server* server_ = nullptr;
        std::mutex log_mu_;

        static http::Response json_ok(std::string body){ return http::Response{200, "application/json", std::move(body), {}}; }

        static http::Response not_allowed(const char* allow){
            auto r = http::error(405, std::string("use ") + allow);
            r.add("Allow", allow);
            return r;
        }

        static void need_json(const http::Request& rq){
            const std::string* ct = rq.header("content-type");
            if(!ct || http::lower(ct->substr(0, ct->find(';'))) != "application/json") throw std::invalid_argument("content-type");
        }

        http::Response route_request(const http::Request& rq, std::string& route, metrics::Phases& ph, std::string& cache_state){
            const std::string& p = rq.path;
            const bool get = rq.method == "GET" || rq.method == "HEAD";
            if(p == "/healthz"){ route = "healthz"; return get ? json_ok(R"({"status":"ok"})") : not_allowed("GET"); }
            if(p == "/readyz"){
                route = "readyz";
                if(!get) return not_allowed("GET");
                if(server_ && server_->stopping()) return http::error(503, "draining");
                return json_ok(R"({"status":"ready"})");
            }
            if(p == "/metrics"){
                route = "metrics";
                if(!get) return not_allowed("GET");
                return http::Response{200, "text/plain; version=0.0.4; charset=utf-8", reg_.render(), {}};
            }
            if(p == "/openapi.json"){ route = "openapi"; return get ? json_ok(std::string(openapi::spec())) : not_allowed("GET"); }
            if(p == "/v1/methods"){
                route = "methods";
                if(!get) return not_allowed("GET");
                json::Value a = json::Value::array();
                for(const auto& m : methods()) a.push(json::Value::object().set("name", m.name).set("garch", m.garch).set("summary", m.summary));
                return json_ok(json::dump(json::Value::object().set("methods", a)));
            }
            if(p == "/v1/var" || p == "/v1/backtest" || p == "/v1/options/price"){
                route = p.substr(4);
                for(char& c : route) if(c == '/') c = '_';
                if(rq.method != "POST") return not_allowed("POST");
                try { need_json(rq); } catch(const std::invalid_argument&){ return http::error(415, "send Content-Type: application/json"); }
                //a request seen before, byte for byte, needs no parsing or checking: it was valid then
                const bool cacheable = p != "/v1/options/price";
                std::string raw_key;
                if(cacheable && opt_.raw_key){
                    raw_key = p + "\n#" + rq.body;              //'#' cannot start a canonical key, which is JSON
                    if(auto b = cache_.find(raw_key)){
                        ph.mark("cache");
                        cache_state = "hit";
                        return json_ok(*b);
                    }
                }
                const json::Value body = json::parse(rq.body, opt_.json);
                ph.mark("parse");
                if(p == "/v1/options/price"){
                    std::string out = json::dump(options_result(body, opt_.limits));
                    ph.mark("compute");
                    return json_ok(std::move(out));
                }
                const bool bt = p == "/v1/backtest";
                const PortfolioInput in = read_portfolio(body, opt_.limits, bt, 250);
                bool series = false;
                if(const json::Value* s = body.find("include_series")){
                    if(!bt) throw ValidationError("/include_series", "is only for /v1/backtest");
                    if(!s->is_bool()) throw ValidationError("/include_series", "must be true or false");
                    series = s->as_bool();
                }
                ph.mark("validate");
                //canonical key: the parsed request written back out (whitespace, key order of equal JSON do not split the cache)
                const std::string key = p + "\n" + json::dump(body);
                auto [out, hit] = cache_.get_or_compute(key, [&]{
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string s = json::dump(bt ? backtest_result(in, opt_.limits, series) : var_result(in));
                    compute_->get({{"route", route}}).observe(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    return s;
                });
                ph.mark(hit ? "cache" : "compute");
                cache_state = hit ? "hit" : "miss";
                if(!raw_key.empty()) cache_.put(raw_key, out);
                return json_ok(*out);
            }
            route = "not_found";
            return http::error(404, "no such route; see /openapi.json");
        }

        void log_line(const char* level, const metrics::TraceContext& tc, const http::Request& rq, int status, const std::string& route,
                      const metrics::Phases& ph, const char* err){
            json::Value phases = json::Value::object();
            for(const auto& [n, ms] : ph.items()) phases.set(n, std::round(ms * 1000.0) / 1000.0);
            json::Value l = json::Value::object();
            const auto now = std::chrono::system_clock::now();
            l.set("ts_ms", static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count()))
             .set("level", level).set("trace_id", tc.trace_id).set("span_id", tc.span_id);
            if(!tc.parent_id.empty()) l.set("parent_span_id", tc.parent_id);
            l.set("method", rq.method).set("path", rq.path).set("route", route).set("status", status)
             .set("ms", std::round(ph.total_ms() * 1000.0) / 1000.0).set("phases", phases)
             .set("bytes_in", rq.body.size()).set("peer", rq.peer);
            if(err) l.set("error", err);
            const std::string line = json::dump(l) + "\n";
            std::lock_guard<std::mutex> lk(log_mu_);
            std::fwrite(line.data(), 1, line.size(), opt_.log);
        }
    };
}

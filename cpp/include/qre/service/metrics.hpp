#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <vector>

//Phase 27: observability for qre_serve.
//  - Metrics in the Prometheus text format (version 0.0.4): counters, gauges read at scrape time, and histograms with
//    fixed buckets. Updates are atomic adds, so recording never blocks a request; label sets are created once
//    (under a lock) and then reused by reference.
//  - Tracing with W3C Trace Context: a request's `traceparent` header is continued (same trace id, new span id), or a
//    new trace is started. The answer carries its own traceparent and a Server-Timing header with the time spent in
//    each phase, and the access log line (JSON) has the same ids, so a slow request can be followed from the caller's
//    trace into the server's log.
namespace qre::service::metrics{
    inline std::string escape_label(std::string_view v){
        std::string o;
        for(char c : v){
            if(c == '\\') o += "\\\\";
            else if(c == '"') o += "\\\"";
            else if(c == '\n') o += "\\n";
            else o += c;
        }
        return o;
    }

    //{a="x",b="y"} from name/value pairs
    inline std::string label_text(const std::vector<std::pair<std::string, std::string>>& labels){
        if(labels.empty()) return "";
        std::string o = "{";
        for(std::size_t i = 0; i < labels.size(); ++i){
            if(i) o += ',';
            o += labels[i].first + "=\"" + escape_label(labels[i].second) + "\"";
        }
        return o + "}";
    }

    inline std::string fmt(double v){
        char b[40];
        std::snprintf(b, sizeof(b), "%.17g", v);
        return b;
    }

    class Counter{
    public:
        void inc(std::uint64_t n = 1){ v_.fetch_add(n, std::memory_order_relaxed); }
        std::uint64_t value() const { return v_.load(std::memory_order_relaxed); }
    private:
        std::atomic<std::uint64_t> v_{0};
    };

    class Histogram{
    public:
        explicit Histogram(std::vector<double> bounds) : bounds_(std::move(bounds)), counts_(bounds_.size() + 1) {}
        void observe(double v){
            std::size_t i = 0;
            while(i < bounds_.size() && v > bounds_[i]) ++i;
            counts_[i].fetch_add(1, std::memory_order_relaxed);
            //sum in nanounits keeps it an integer add
            sum_nano_.fetch_add(static_cast<std::int64_t>(v * 1e9), std::memory_order_relaxed);
        }
        const std::vector<double>& bounds() const { return bounds_; }
        std::uint64_t bucket(std::size_t i) const { return counts_[i].load(std::memory_order_relaxed); }
        double sum() const { return static_cast<double>(sum_nano_.load(std::memory_order_relaxed)) * 1e-9; }
    private:
        std::vector<double> bounds_;
        std::vector<std::atomic<std::uint64_t>> counts_;
        std::atomic<std::int64_t> sum_nano_{0};
    };

    //Families of one metric with different label values. get() is for setup and rare label sets; keep the reference.
    template<class T>
    class Family{
    public:
        Family(std::string name, std::string help, std::function<std::unique_ptr<T>()> make)
            : name_(std::move(name)), help_(std::move(help)), make_(std::move(make)) {}
        T& get(const std::vector<std::pair<std::string, std::string>>& labels = {}){
            const std::string key = label_text(labels);
            std::lock_guard<std::mutex> lk(mu_);
            auto it = items_.find(key);
            if(it == items_.end()) it = items_.emplace(key, make_()).first;
            return *it->second;
        }
        const std::string& name() const { return name_; }
        const std::string& help() const { return help_; }
        template<class F> void each(F f) const {
            std::lock_guard<std::mutex> lk(mu_);
            for(const auto& [k, v] : items_) f(k, *v);
        }
    private:
        std::string name_, help_;
        std::function<std::unique_ptr<T>()> make_;
        mutable std::mutex mu_;
        std::map<std::string, std::unique_ptr<T>> items_;
    };

    class Registry{
    public:
        Family<Counter>& counter(const std::string& name, const std::string& help){
            counters_.push_back(std::make_unique<Family<Counter>>(name, help, []{ return std::make_unique<Counter>(); }));
            return *counters_.back();
        }
        Family<Histogram>& histogram(const std::string& name, const std::string& help, std::vector<double> bounds){
            histograms_.push_back(std::make_unique<Family<Histogram>>(name, help, [bounds]{ return std::make_unique<Histogram>(bounds); }));
            return *histograms_.back();
        }
        //a value read when Prometheus scrapes (queue depth, open connections, cache size)
        void gauge(const std::string& name, const std::string& help, std::function<double()> read){
            gauges_.push_back({name, help, std::move(read), "gauge"});
        }
        //a running total kept elsewhere (cache hits, connections accepted), read at scrape time; it only goes up
        void counter_fn(const std::string& name, const std::string& help, std::function<double()> read){
            gauges_.push_back({name, help, std::move(read), "counter"});
        }

        std::string render() const {
            std::string o;
            for(const auto& f : counters_){
                o += "# HELP " + f->name() + " " + f->help() + "\n# TYPE " + f->name() + " counter\n";
                f->each([&](const std::string& labels, const Counter& c){ o += f->name() + labels + " " + std::to_string(c.value()) + "\n"; });
            }
            for(const auto& g : gauges_){
                o += "# HELP " + g.name + " " + g.help + "\n# TYPE " + g.name + " " + g.type + "\n" + g.name + " " + fmt(g.read()) + "\n";
            }
            for(const auto& f : histograms_){
                o += "# HELP " + f->name() + " " + f->help() + "\n# TYPE " + f->name() + " histogram\n";
                f->each([&](const std::string& labels, const Histogram& h){
                    //labels look like {a="x"}; the bucket label goes inside the same braces
                    const std::string inner = labels.empty() ? "" : labels.substr(1, labels.size() - 2) + ",";
                    std::uint64_t cum = 0;
                    for(std::size_t i = 0; i <= h.bounds().size(); ++i){
                        cum += h.bucket(i);
                        const std::string le = i < h.bounds().size() ? fmt(h.bounds()[i]) : "+Inf";
                        o += f->name() + "_bucket{" + inner + "le=\"" + le + "\"} " + std::to_string(cum) + "\n";
                    }
                    o += f->name() + "_sum" + labels + " " + fmt(h.sum()) + "\n";
                    o += f->name() + "_count" + labels + " " + std::to_string(cum) + "\n";
                });
            }
            return o;
        }

    private:
        struct Gauge{ std::string name, help; std::function<double()> read; const char* type; };
        std::deque<std::unique_ptr<Family<Counter>>> counters_;
        std::deque<std::unique_ptr<Family<Histogram>>> histograms_;
        std::vector<Gauge> gauges_;
    };

    //Latency buckets in seconds: 100 µs to 60 s
    inline std::vector<double> latency_buckets(){
        return {0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60};
    }

    // ---------------------------------------------------------------------------------------- tracing
    struct TraceContext{
        std::string trace_id;        //32 lowercase hex
        std::string parent_id;       //16 hex, the caller's span ("" if this request started the trace)
        std::string span_id;         //16 hex, this request
        std::string flags = "01";
        std::string traceparent() const { return "00-" + trace_id + "-" + span_id + "-" + flags; }
    };

    inline bool is_hex(std::string_view s){
        for(char c : s) if(!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        return true;
    }

    inline std::string random_hex(std::size_t n){
        thread_local std::mt19937_64 g{std::random_device{}() ^ static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())};
        static const char* d = "0123456789abcdef";
        std::string o;
        o.reserve(n);
        while(o.size() < n){
            std::uint64_t x = g();
            for(int i = 0; i < 16 && o.size() < n; ++i, x >>= 4) o += d[x & 15];
        }
        if(o.find_first_not_of('0') == std::string::npos) o[0] = '1';     //all zeros is invalid in Trace Context
        return o;
    }

    //Continue the caller's trace if its traceparent is valid (version 00 format), otherwise start one
    inline TraceContext continue_trace(const std::string* traceparent){
        TraceContext t;
        t.span_id = random_hex(16);
        if(traceparent){
            const std::string& h = *traceparent;
            if(h.size() == 55 && h[2] == '-' && h[35] == '-' && h[52] == '-' && h.substr(0, 2) != "ff"){
                const std::string v = h.substr(0, 2), tid = h.substr(3, 32), pid = h.substr(36, 16), fl = h.substr(53, 2);
                if(is_hex(v) && is_hex(tid) && is_hex(pid) && is_hex(fl) && tid.find_first_not_of('0') != std::string::npos &&
                   pid.find_first_not_of('0') != std::string::npos){
                    t.trace_id = tid;
                    t.parent_id = pid;
                    t.flags = fl;
                    return t;
                }
            }
        }
        t.trace_id = random_hex(32);
        return t;
    }

    //Time spent in named phases of one request
    class Phases{
    public:
        using clock = std::chrono::steady_clock;
        Phases() : t0_(clock::now()), last_(t0_) {}
        void mark(const char* name){
            const auto now = clock::now();
            items_.push_back({name, std::chrono::duration<double, std::milli>(now - last_).count()});
            last_ = now;
        }
        double total_ms() const { return std::chrono::duration<double, std::milli>(clock::now() - t0_).count(); }
        std::string server_timing() const {
            std::string o;
            char b[64];
            for(const auto& [n, ms] : items_){
                std::snprintf(b, sizeof(b), "%s%s;dur=%.3f", o.empty() ? "" : ", ", n, ms);
                o += b;
            }
            return o;
        }
        const std::vector<std::pair<const char*, double>>& items() const { return items_; }
    private:
        clock::time_point t0_, last_;
        std::vector<std::pair<const char*, double>> items_;
    };
}

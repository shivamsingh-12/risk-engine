//Phase 27: the risk service. JSON, HTTP framing, a live server on a free port, metrics, tracing, the cache, and the
//numbers it serves (checked against the engine called directly).
#include <gtest/gtest.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "qre/core/rng.hpp"
#include "qre/service/service.hpp"

using namespace qre::service;
namespace J = qre::service::json;

// ------------------------------------------------------------------------------------------------ JSON
TEST(Json, ParsesAndWritesBack){
    const auto v = J::parse(R"( {"a": [1, 2.5, -3e2, true, false, null], "b": {"c": "x\ny\u00e9\ud83d\ude00"}} )");
    ASSERT_TRUE(v.is_object());
    EXPECT_EQ(v.find("a")->as_array().size(), 6u);
    EXPECT_DOUBLE_EQ(v.find("a")->as_array()[2].as_number(), -300.0);
    EXPECT_EQ(v.find("b")->find("c")->as_string(), "x\ny\xc3\xa9\xf0\x9f\x98\x80");
    EXPECT_EQ(J::dump(v), R"({"a":[1,2.5,-300,true,false,null],"b":{"c":"x\nyé😀"}})");
    EXPECT_EQ(J::dump(J::parse(J::dump(v))), J::dump(v));
}

TEST(Json, NumbersRoundTripExactly){
    qre::Rng rng(7);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    for(int i = 0; i < 2000; ++i){
        const double d = u(rng.engine()) * std::pow(10.0, static_cast<double>(i % 40) - 20.0);
        EXPECT_EQ(J::parse(J::dump(J::Value(d))).as_number(), d);
    }
    EXPECT_EQ(J::dump(J::Value(std::nan(""))), "null");
    EXPECT_EQ(J::dump(J::Value(-0.0)), "0");
    EXPECT_EQ(J::dump(J::Value(0.1)), "0.1");
}

TEST(Json, RejectsWhatRfc8259Rejects){
    for(const char* bad : {"", "{", "[1,]", "{\"a\":1,}", "01", "1.", ".5", "+1", "1e", "NaN", "Infinity", "'x'", "\"a\tb\"",
                           "\"\\x\"", "\"\\ud800\"", "\"\\udc00x\"", "{\"a\" 1}", "{1:2}", "[1 2]", "tru", "nul", "1 2", "1e999",
                           "{\"a\":1,\"a\":2}", "\"unterminated"}){
        EXPECT_THROW(J::parse(bad), J::ParseError) << bad;
    }
}

TEST(Json, LimitsDepthAndSizeAndReportsOffsets){
    std::string deep(100, '[');
    deep += std::string(100, ']');
    EXPECT_THROW(J::parse(deep), J::ParseError);
    EXPECT_NO_THROW(J::parse(std::string(64, '[') + std::string(64, ']')));
    J::Limits small;
    small.max_values = 10;
    EXPECT_THROW(J::parse("[1,2,3,4,5,6,7,8,9,10,11]", small), J::ParseError);
    try{ J::parse("[1, 2, x]"); FAIL(); } catch(const J::ParseError& e){ EXPECT_EQ(e.offset, 7u); }
}

TEST(Json, FastAndSlowNumberParsingAgree){
    std::mt19937_64 g(3);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    J::Limits slow;
    slow.fast_numbers = false;
    std::string doc = "[";
    for(int i = 0; i < 5000; ++i){
        char b[64];
        std::snprintf(b, sizeof(b), "%s%.*g", i ? "," : "", 1 + i % 17, u(g) * std::pow(10.0, static_cast<double>(i % 600) - 300.0));
        doc += b;
    }
    doc += ",4.9e-324,1e-400,-1e-400,2.2250738585072011e-308,0.1,123456789012345678901234567890]";
    const auto a = J::parse(doc), b = J::parse(doc, slow);
    ASSERT_EQ(a.as_array().size(), b.as_array().size());
    for(std::size_t i = 0; i < a.as_array().size(); ++i)
        EXPECT_EQ(a.as_array()[i].as_number(), b.as_array()[i].as_number()) << i;    //bit for bit, denormals and underflow too
    EXPECT_THROW(J::parse("[1e400]"), J::ParseError);
    EXPECT_THROW(J::parse("[1e400]", slow), J::ParseError);
}

// ------------------------------------------------------------------------------------------------ HTTP framing
namespace{
    std::optional<http::Response> head(const std::string& h, http::Request& r, std::size_t& cl){ return http::parse_head(h, r, cl); }
}

TEST(Http, ParsesRequestLineHeadersAndQuery){
    http::Request r;
    std::size_t cl = 0;
    EXPECT_FALSE(head("POST /v1/var?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 12\r\nX-Thing:  spaced  ", r, cl));
    EXPECT_EQ(r.method, "POST");
    EXPECT_EQ(r.path, "/v1/var");
    EXPECT_EQ(r.query, "x=1");
    EXPECT_EQ(cl, 12u);
    ASSERT_NE(r.header("x-thing"), nullptr);
    EXPECT_EQ(*r.header("x-thing"), "spaced");
}

TEST(Http, RejectsAmbiguousFraming){
    const std::vector<std::pair<std::string, int>> cases = {
        {"GET / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6", 400},          //two lengths
        {"GET / HTTP/1.1\r\nContent-Length: 5\r\nTransfer-Encoding: chunked", 400},  //length and chunked
        {"GET / HTTP/1.1\r\nTransfer-Encoding: chunked", 501},
        {"GET / HTTP/1.1\r\nContent-Length: -1", 400},
        {"GET / HTTP/1.1\r\nContent-Length: 1e3", 400},
        {"GET / HTTP/1.1\r\nA: b\r\n folded", 400},
        {"GET / HTTP/1.1\r\nBad Name: x", 400},
        {"GET  / HTTP/1.1", 400},
        {"GET / HTTP/2.0", 505},
        {"get / HTTP/1.1", 400},
        {"GET x HTTP/1.1", 400},
    };
    for(const auto& [h, code] : cases){
        http::Request r;
        std::size_t cl = 0;
        const auto e = head(h, r, cl);
        ASSERT_TRUE(e.has_value()) << h;
        EXPECT_EQ(e->status, code) << h;
    }
    http::Request r;
    std::size_t cl = 0;
    EXPECT_FALSE(head("GET / HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 5", r, cl));    //same value twice is fine
}

TEST(Http, KeepAliveRules){
    http::Request a;
    a.minor_version = 1;
    EXPECT_TRUE(http::keep_alive(a));
    a.headers.push_back({"connection", "Close"});
    EXPECT_FALSE(http::keep_alive(a));
    http::Request b;
    b.minor_version = 0;
    EXPECT_FALSE(http::keep_alive(b));
    b.headers.push_back({"connection", "keep-alive"});
    EXPECT_TRUE(http::keep_alive(b));
}

// ------------------------------------------------------------------------------------------------ a live server
namespace{
    int dial(int port){
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<std::uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        if(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0){ ::close(fd); return -1; }
        return fd;
    }
    void send_raw(int fd, const std::string& s){ ASSERT_EQ(::send(fd, s.data(), s.size(), 0), static_cast<ssize_t>(s.size())); }

    struct Reply{ int status = 0; std::string head; std::string body; };
    //read one response (by Content-Length); keeps any bytes after it in `rest`
    Reply read_reply(int fd, std::string& rest){
        Reply r;
        char b[8192];
        std::size_t he;
        while((he = rest.find("\r\n\r\n")) == std::string::npos){
            const ssize_t n = ::recv(fd, b, sizeof(b), 0);
            if(n <= 0) return r;
            rest.append(b, static_cast<std::size_t>(n));
        }
        r.head = rest.substr(0, he);
        r.status = std::stoi(r.head.substr(9, 3));
        std::size_t cl = 0;
        const std::size_t p = http::lower(r.head).find("content-length: ");
        if(p != std::string::npos) cl = std::stoul(r.head.substr(p + 16));
        while(rest.size() < he + 4 + cl){
            const ssize_t n = ::recv(fd, b, sizeof(b), 0);
            if(n <= 0) break;
            rest.append(b, static_cast<std::size_t>(n));
        }
        r.body = rest.substr(he + 4, cl);
        rest.erase(0, he + 4 + cl);
        return r;
    }
    bool closed_by_peer(int fd){
        char c;
        return ::recv(fd, &c, 1, 0) == 0;
    }
    std::string post(const std::string& path, const std::string& body, const std::string& extra = ""){
        return "POST " + path + " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + extra + "\r\n" + body;
    }
    Reply call(int port, const std::string& raw){
        const int fd = dial(port);
        std::string rest;
        send_raw(fd, raw);
        Reply r = read_reply(fd, rest);
        ::close(fd);
        return r;
    }

    struct Live{
        Service svc;
        http::Server server;
        explicit Live(http::Config cfg = {}, Options o = quiet())
            : svc(o), server(with_port0(cfg), [this](const http::Request& r){ return svc.handle(r); }) { svc.attach(server); server.start(); }
        ~Live(){ server.stop(); server.wait(); }
        static http::Config with_port0(http::Config c){ c.port = 0; return c; }
        static Options quiet(){ Options o; o.access_log = false; return o; }
        int port() const { return server.port(); }
    };

    std::string returns_body(int rows, int assets, const std::string& extra){
        qre::Rng rng(11);
        std::normal_distribution<double> z(0.0, 1.0);
        std::string s = "{\"returns\":[";
        for(int i = 0; i < rows; ++i){
            s += i ? ",[" : "[";
            for(int j = 0; j < assets; ++j){ s += (j ? "," : "") + std::to_string(0.012 * z(rng.engine())); }
            s += "]";
        }
        s += "],\"weights\":[";
        for(int j = 0; j < assets; ++j) s += (j ? "," : "") + std::to_string(1.0 / assets);
        return s + "]" + extra + "}";
    }
}

TEST(Server, KeepAliveAndPipelining){
    Live live;
    const int fd = dial(live.port());
    std::string rest;
    send_raw(fd, "GET /healthz HTTP/1.1\r\nHost: t\r\n\r\nGET /v1/methods HTTP/1.1\r\nHost: t\r\n\r\n");   //two at once
    const Reply a = read_reply(fd, rest), b = read_reply(fd, rest);
    EXPECT_EQ(a.status, 200);
    EXPECT_EQ(a.body, R"({"status":"ok"})");
    EXPECT_EQ(b.status, 200);
    EXPECT_NE(b.body.find("garch_evt"), std::string::npos);
    send_raw(fd, "GET /healthz HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n");
    EXPECT_EQ(read_reply(fd, rest).status, 200);
    EXPECT_TRUE(closed_by_peer(fd));
    ::close(fd);
}

TEST(Server, ConnectionModeStillWorks){
    http::Config cfg;
    cfg.dispatch = http::Dispatch::Connection;
    Live live(cfg);
    const int fd = dial(live.port());
    std::string rest;
    send_raw(fd, "GET /healthz HTTP/1.1\r\n\r\nGET /healthz HTTP/1.1\r\n\r\n");
    EXPECT_EQ(read_reply(fd, rest).status, 200);
    EXPECT_EQ(read_reply(fd, rest).status, 200);
    ::close(fd);
}

TEST(Server, IdleConnectionsDoNotHoldWorkers){
    //one worker, three quiet connections: a fourth client is still answered at once (Experiment 32)
    http::Config cfg;
    cfg.threads = 1;
    Live live(cfg);
    std::vector<int> quiet;
    for(int i = 0; i < 3; ++i) quiet.push_back(dial(live.port()));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(call(live.port(), "GET /healthz HTTP/1.1\r\n\r\n").status, 200);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(500));
    for(int fd : quiet) ::close(fd);
}

TEST(Server, ClosesConnectionsLeftIdle){
    http::Config cfg;
    cfg.idle_timeout_ms = 200;
    Live live(cfg);
    const int fd = dial(live.port());
    std::string rest;
    send_raw(fd, "GET /healthz HTTP/1.1\r\n\r\n");
    EXPECT_EQ(read_reply(fd, rest).status, 200);
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(closed_by_peer(fd));                  //blocks until the server closes it
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(3));
    ::close(fd);
    EXPECT_EQ(live.server.stats().connections_open.load(), 0);
}

TEST(Server, EnforcesLimits){
    http::Config cfg;
    cfg.max_header_bytes = 1024;
    cfg.max_body_bytes = 2048;
    cfg.request_timeout_ms = 300;
    Live live(cfg);
    EXPECT_EQ(call(live.port(), "GET / HTTP/1.1\r\nX: " + std::string(4000, 'a') + "\r\n\r\n").status, 431);
    EXPECT_EQ(call(live.port(), post("/v1/var", std::string(5000, ' '))).status, 413);
    EXPECT_EQ(call(live.port(), "POST /v1/var HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").status, 501);
    //a request that stops halfway is cut off after request_timeout_ms
    const int fd = dial(live.port());
    std::string rest;
    const auto t0 = std::chrono::steady_clock::now();
    send_raw(fd, "POST /v1/var HTTP/1.1\r\nContent-Length: 100\r\n\r\n{\"a\":");
    EXPECT_EQ(read_reply(fd, rest).status, 408);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(3));
    ::close(fd);
    EXPECT_GE(live.server.stats().protocol_errors.load(), 4);
}

TEST(Server, RefusesConnectionsOverTheLimit){
    http::Config cfg;
    cfg.threads = 1;
    cfg.max_connections = 2;
    Live live(cfg);
    const int a = dial(live.port()), b = dial(live.port());     //one served (idle), one queued
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const Reply c = call(live.port(), "GET /healthz HTTP/1.1\r\n\r\n");
    EXPECT_EQ(c.status, 503);
    EXPECT_GE(live.server.stats().connections_refused.load(), 1);
    ::close(a);
    ::close(b);
}

TEST(Server, StopDrainsWorkInProgress){
    std::atomic<bool> entered{false};
    http::Config cfg;
    cfg.port = 0;
    http::Server s(cfg, [&](const http::Request&){
        entered = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return http::Response{200, "text/plain", "slow", {}};
    });
    s.start();
    const int fd = dial(s.port());
    std::string rest;
    send_raw(fd, "GET /slow HTTP/1.1\r\n\r\n");
    while(!entered) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    s.stop();                                          //mid-request
    const Reply r = read_reply(fd, rest);
    EXPECT_EQ(r.status, 200);
    EXPECT_EQ(r.body, "slow");
    EXPECT_NE(r.head.find("Connection: close"), std::string::npos);
    s.wait();
    EXPECT_EQ(dial(s.port()), -1);                     //no longer listening
    ::close(fd);
}

// ------------------------------------------------------------------------------------------------ routes
TEST(Service, ValidationNamesTheField){
    Live live;
    struct Case{ std::string body; int status; std::string path; };
    const std::vector<Case> cases = {
        {"{\"weights\":[1]}", 422, "/prices"},
        {"{\"returns\":[[0.1],[0.2]],\"weights\":[1,2]}", 422, "/weights"},
        {"{\"returns\":[[0.1],[\"x\"]],\"weights\":[1]}", 422, "/returns/1/0"},
        {"{\"returns\":[[0.1,0.2],[0.3]],\"weights\":[1,1]}", 422, "/returns/1"},
        {"{\"returns\":[[0.1],[-1.5]],\"weights\":[1]}", 422, "/returns/1/0"},
        {"{\"returns\":[[0.1],[0.2],[0.1]],\"weights\":[1],\"methods\":[\"magic\"]}", 422, "/methods/0"},
        {"{\"returns\":[[0.1],[0.2],[0.1]],\"weights\":[1],\"confidence\":1}", 422, "/confidence"},
        {"{\"returns\":[[0.1],[0.2],[0.1]],\"weights\":[1],\"window\":50}", 422, "/window"},
        {"{\"returns\":[[0.1],[0.2],[0.1]],\"weights\":[1],\"extra\":1}", 422, "/extra"},
        {"[1,2]", 422, "/"},
    };
    for(const auto& c : cases){
        const Reply r = call(live.port(), post("/v1/var", c.body));
        EXPECT_EQ(r.status, c.status) << c.body << " -> " << r.body;
        EXPECT_EQ(J::parse(r.body).find("path")->as_string(), c.path) << c.body;
    }
    const Reply bad = call(live.port(), post("/v1/var", "{\"returns\": [1,"));
    EXPECT_EQ(bad.status, 400);
    EXPECT_TRUE(J::parse(bad.body).find("offset"));
    EXPECT_EQ(call(live.port(), "POST /v1/var HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}").status, 415);
    EXPECT_EQ(call(live.port(), "GET /v1/var HTTP/1.1\r\n\r\n").status, 405);
    EXPECT_EQ(call(live.port(), "GET /nope HTTP/1.1\r\n\r\n").status, 404);
}

TEST(Service, VarMatchesTheEngineCalledDirectly){
    Live live;
    const std::string body = returns_body(300, 3, R"(,"confidence":[0.99,0.975],"methods":["historical","parametric","monte_carlo","ewma","fhs","garch_t"],"value":1000000)");
    const Reply r = call(live.port(), post("/v1/var", body));
    ASSERT_EQ(r.status, 200) << r.body;
    const auto res = J::parse(r.body);
    //rebuild the same prices and ask the engine
    const auto req = J::parse(body);
    const auto& rets = req.find("returns")->as_array();
    Eigen::MatrixXd prices(static_cast<Eigen::Index>(rets.size() + 1), 3);
    prices.row(0).setOnes();
    for(std::size_t i = 0; i < rets.size(); ++i) for(Eigen::Index j = 0; j < 3; ++j)
        prices(static_cast<Eigen::Index>(i) + 1, j) = prices(static_cast<Eigen::Index>(i), j) * (1.0 + rets[i].as_array()[static_cast<std::size_t>(j)].as_number());
    Eigen::VectorXd w = Eigen::VectorXd::Constant(3, 1.0 / 3);
    for(std::size_t j = 0; j < 3; ++j) w(static_cast<Eigen::Index>(j)) = req.find("weights")->as_array()[j].as_number();
    EXPECT_EQ(res.find("window")->as_number(), 250);
    const auto& out = res.find("results")->as_array();
    ASSERT_EQ(out.size(), 12u);
    for(const auto& x : out){
        const auto* m = method(x.find("method")->as_string());
        const double c = x.find("confidence")->as_number();
        const auto f = qre::risk::forecast_var_es(prices, w, prices.rows(), 250, c, m->m, 20000, 42, 252, 0.94);
        EXPECT_EQ(x.find("var")->as_number(), f.var) << m->name;          //exact: same code, same input
        EXPECT_EQ(x.find("es")->as_number(), f.es) << m->name;
        EXPECT_NEAR(x.find("var_value")->as_number(), f.var * 1e6, 1e-6);
    }
}

TEST(Service, BacktestAndItsBudget){
    Live live;
    const Reply r = call(live.port(), post("/v1/backtest", returns_body(400, 2, R"(,"window":250,"methods":["historical","ewma"],"include_series":true)")));
    ASSERT_EQ(r.status, 200) << r.body;
    const auto res = J::parse(r.body);
    const auto& h = res.find("results")->as_array()[0];
    EXPECT_EQ(h.find("forecasts")->as_number(), 400 + 1 - 250 - 1);
    EXPECT_EQ(h.find("var")->as_array().size(), 150u);
    EXPECT_TRUE(h.find("traffic_light")->is_string());
    const Reply big = call(live.port(), post("/v1/backtest", returns_body(2400, 1, R"(,"methods":["garch"])")));
    EXPECT_EQ(big.status, 422);
    EXPECT_NE(big.body.find("GARCH"), std::string::npos);
}

TEST(Service, OptionsMatchBlackScholes){
    Live live;
    const Reply r = call(live.port(), post("/v1/options/price", R"({"options":[{"type":"call","spot":100,"strike":105,"rate":0.04,"vol":0.2,"time":0.5},{"type":"put","spot":100,"strike":95,"vol":0.3,"time":1}]})"));
    ASSERT_EQ(r.status, 200) << r.body;
    const J::Value doc = J::parse(r.body);
    const auto& a = doc.find("results")->as_array();
    const qre::pricing::BSParams p{100, 105, 0.04, 0.2, 0.5, qre::pricing::OptionType::Call};
    EXPECT_EQ(a[0].find("price")->as_number(), qre::pricing::price(p));
    EXPECT_EQ(a[0].find("vega")->as_number(), qre::pricing::vega(p));
    const qre::pricing::BSParams q{100, 95, 0.0, 0.3, 1.0, qre::pricing::OptionType::Put};
    EXPECT_EQ(a[1].find("delta")->as_number(), qre::pricing::delta(q));
    EXPECT_EQ(call(live.port(), post("/v1/options/price", R"({"options":[{"type":"call","spot":100,"strike":105,"vol":0,"time":1}]})")).status, 422);
}

TEST(Service, CacheHitsAndCoalesces){
    Live live;
    const std::string body = returns_body(260, 2, R"(,"methods":["garch_evt"])");
    const Reply a = call(live.port(), post("/v1/var", body));
    EXPECT_NE(a.head.find("X-Cache: miss"), std::string::npos);
    //same request with different spacing: same canonical key
    std::string spaced = body;
    spaced.insert(1, "  ");
    const Reply b = call(live.port(), post("/v1/var", spaced));
    EXPECT_NE(b.head.find("X-Cache: hit"), std::string::npos);
    EXPECT_EQ(a.body, b.body);
    //eight identical new requests at once: one computation
    const std::string body2 = returns_body(270, 2, R"(,"methods":["garch_evt","garch_t"])");
    std::vector<std::thread> ts;
    std::atomic<int> ok{0};
    for(int i = 0; i < 8; ++i) ts.emplace_back([&]{ if(call(live.port(), post("/v1/var", body2)).status == 200) ok++; });
    for(auto& t : ts) t.join();
    EXPECT_EQ(ok.load(), 8);
    EXPECT_EQ(live.svc.cache().misses(), 2u);
    EXPECT_EQ(live.svc.cache().hits() + live.svc.cache().coalesced(), 8u);
}

TEST(Service, CacheEvictsToStayUnderItsSize){
    Cache c(1000);
    for(int i = 0; i < 50; ++i) c.get_or_compute("k" + std::to_string(i), []{ return std::string(100, 'x'); });
    EXPECT_LE(c.bytes(), 1000u);
    EXPECT_GT(c.evictions(), 0u);
    EXPECT_TRUE(c.get_or_compute("k49", []{ return std::string("new"); }).second);       //recent one kept
    EXPECT_FALSE(c.get_or_compute("k0", []{ return std::string("new"); }).second);       //old one gone
}

TEST(Service, MetricsAndTracing){
    Live live;
    call(live.port(), "GET /healthz HTTP/1.1\r\n\r\n");
    call(live.port(), "GET /nope HTTP/1.1\r\n\r\n");
    const std::string parent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    const Reply t = call(live.port(), post("/v1/options/price", R"({"options":[{"type":"put","spot":1,"strike":1,"vol":0.1,"time":1}]})", "traceparent: " + parent + "\r\n"));
    EXPECT_NE(t.head.find("traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-"), std::string::npos);      //same trace
    EXPECT_EQ(t.head.find("00f067aa0ba902b7"), std::string::npos);                                      //new span
    EXPECT_NE(t.head.find("Server-Timing: parse;dur="), std::string::npos);
    const Reply m = call(live.port(), "GET /metrics HTTP/1.1\r\n\r\n");
    EXPECT_EQ(m.status, 200);
    EXPECT_NE(m.body.find("qre_http_requests_total{route=\"healthz\",code=\"200\"} 1"), std::string::npos) << m.body;
    EXPECT_NE(m.body.find("qre_http_requests_total{route=\"not_found\",code=\"404\"} 1"), std::string::npos);
    EXPECT_NE(m.body.find("qre_http_request_duration_seconds_bucket{route=\"options_price\",le=\"+Inf\"} 1"), std::string::npos);
    EXPECT_NE(m.body.find("# TYPE qre_connections_open gauge"), std::string::npos);
    //an invalid traceparent starts a new trace
    const auto tc = metrics::continue_trace(nullptr);
    EXPECT_EQ(tc.trace_id.size(), 32u);
    const std::string zeros = "00-00000000000000000000000000000000-00f067aa0ba902b7-01";
    EXPECT_NE(metrics::continue_trace(&zeros).trace_id, std::string(32, '0'));
}

TEST(Service, OpenApiCoversEveryRoute){
    const auto spec = J::parse(openapi::spec());
    const auto* paths = spec.find("paths");
    ASSERT_TRUE(paths);
    Live live;
    for(const auto& [path, ops] : paths->as_object()){
        const bool is_post = ops.find("post") != nullptr;
        const Reply r = call(live.port(), is_post ? post(path, "{}") : "GET " + path + " HTTP/1.1\r\n\r\n");
        EXPECT_NE(r.status, 404) << path;
        EXPECT_NE(r.status, 405) << path;
    }
}

//Phase 27: qre_serve, the risk engine as an HTTP/JSON service.
//
//  qre_serve [--host 127.0.0.1] [--port 8090] [--threads N] [--max-connections 256] [--cache-mb 64]
//            [--max-body-kb 1024] [--idle-timeout-ms 5000] [--no-access-log]
//            [--dispatch request|connection] [--linger-us N] [--no-raw-key] [--slow-numbers]   (the last four: Experiment 32)
//
//Routes, limits and errors: include/qre/service/service.hpp and GET /openapi.json. Logs one JSON line per request
//on stderr (with the W3C trace id). SIGTERM or SIGINT drain: requests in progress finish, then it exits 0.
//Exit codes: 0 stopped, 1 could not start, 2 bad arguments.
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <pthread.h>
#include "qre/service/service.hpp"

namespace{
    [[noreturn]] void usage(const char* msg){
        std::fprintf(stderr, "qre_serve: %s\nusage: qre_serve [--host H] [--port P] [--threads N] [--max-connections N] [--cache-mb N]\n"
                             "                 [--max-body-kb N] [--idle-timeout-ms N] [--no-access-log]\n"
                             "                 [--dispatch request|connection] [--linger-us N] [--no-raw-key] [--slow-numbers]\n", msg);
        std::exit(2);
    }
    long number(const char* flag, const char* v, long lo, long hi){
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if(!*v || *end || n < lo || n > hi) usage((std::string(flag) + " must be a whole number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
        return n;
    }
}

int main(int argc, char** argv){
    qre::service::http::Config cfg;
    cfg.port = 8090;
    cfg.threads = static_cast<int>(std::max(2u, std::thread::hardware_concurrency()));
    qre::service::Options opt;
    for(int i = 1; i < argc; ++i){
        const std::string a = argv[i];
        auto next = [&]{ if(i + 1 >= argc) usage((a + " needs a value").c_str()); return argv[++i]; };
        if(a == "--host") cfg.host = next();
        else if(a == "--port") cfg.port = static_cast<int>(number("--port", next(), 0, 65535));
        else if(a == "--threads") cfg.threads = static_cast<int>(number("--threads", next(), 1, 1024));
        else if(a == "--max-connections") cfg.max_connections = static_cast<int>(number("--max-connections", next(), 1, 100000));
        else if(a == "--cache-mb") opt.cache_bytes = static_cast<std::size_t>(number("--cache-mb", next(), 0, 65536)) << 20;
        else if(a == "--max-body-kb") cfg.max_body_bytes = static_cast<std::size_t>(number("--max-body-kb", next(), 1, 1 << 20)) << 10;
        else if(a == "--idle-timeout-ms") cfg.idle_timeout_ms = static_cast<int>(number("--idle-timeout-ms", next(), 1, 3'600'000));
        else if(a == "--no-access-log") opt.access_log = false;
        else if(a == "--dispatch"){
            const std::string d = next();
            if(d == "request") cfg.dispatch = qre::service::http::Dispatch::Request;
            else if(d == "connection") cfg.dispatch = qre::service::http::Dispatch::Connection;
            else usage("--dispatch must be request or connection");
        }
        else if(a == "--linger-us") cfg.linger_us = static_cast<int>(number("--linger-us", next(), 0, 100'000));
        else if(a == "--no-raw-key") opt.raw_key = false;
        else if(a == "--slow-numbers") opt.json.fast_numbers = false;
        else if(a == "-h" || a == "--help") usage("the risk engine over HTTP");
        else usage(("unknown argument " + a).c_str());
    }

    //Signals go to one thread that waits for them; every other thread (started below) inherits the blocked mask
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    try{
        qre::service::Service svc(opt);
        qre::service::http::Server server(cfg, [&svc](const qre::service::http::Request& r){ return svc.handle(r); });
        svc.attach(server);
        server.start();
        std::fprintf(stderr, "qre_serve: listening on http://%s:%d (%d threads)\n", cfg.host.c_str(), server.port(), cfg.threads);
        std::thread waiter([&]{
            int sig = 0;
            sigwait(&set, &sig);
            std::fprintf(stderr, "qre_serve: %s, draining\n", sig == SIGTERM ? "SIGTERM" : "SIGINT");
            server.stop();
        });
        server.wait();                 //returns once the waiter has called stop() and the drain is done
        waiter.join();
        std::fprintf(stderr, "qre_serve: stopped after %ld requests\n", server.stats().requests_total.load());
    } catch(const std::exception& e){
        std::fprintf(stderr, "qre_serve: %s\n", e.what());
        return 1;
    }
    return 0;
}

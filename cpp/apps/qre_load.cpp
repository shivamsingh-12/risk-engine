//Phase 27: qre_load, a closed-loop HTTP load generator for qre_serve (Experiment 32).
//
//  qre_load --port P [--host 127.0.0.1] [--path /v1/var] [--body FILE] [--connections 8] [--duration 10]
//           [--warmup 1] [--idle 0] [--vary-seed] [--no-keepalive]
//
//Each of `connections` threads sends a request, waits for the whole answer, and sends the next (closed loop), on
//one kept-alive connection unless --no-keepalive. --idle N also opens N connections that send nothing, the way
//browsers and connection pools hold sockets open. --vary-seed appends a different "seed" to every JSON body, so no
//two requests are the same and none is answered from the cache. Prints one JSON line: requests, errors, throughput
//and latency percentiles (from the first byte sent to the last byte received), measured after the warm-up.
//Every wait for an answer ends shortly after the measured window: a request that started in the window and got no
//answer by then is counted as "timed_out" (a client starved by the server), and the run ends on time.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <atomic>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "qre/stream/latency.hpp"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0          //macOS: SIGPIPE is ignored in main() instead
#endif

namespace{
    struct Args{
        std::string host = "127.0.0.1";
        int port = 8090;
        std::string path = "/healthz";
        std::string body;
        int connections = 8;
        double duration = 10, warmup = 1;
        int idle = 0;
        bool vary = false, keepalive = true;
    };

    [[noreturn]] void usage(const char* m){
        std::fprintf(stderr, "qre_load: %s\nusage: qre_load --port P [--host H] [--path /v1/var] [--body FILE] [--connections N]\n"
                             "                [--duration S] [--warmup S] [--idle N] [--vary-seed] [--no-keepalive]\n", m);
        std::exit(2);
    }

    int dial(const Args& a){
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        sockaddr_in s{};
        s.sin_family = AF_INET;
        s.sin_port = htons(static_cast<std::uint16_t>(a.port));
        ::inet_pton(AF_INET, a.host.c_str(), &s.sin_addr);
        if(::connect(fd, reinterpret_cast<sockaddr*>(&s), sizeof(s)) != 0){ ::close(fd); return -1; }
        return fd;
    }

    std::string request(const Args& a, std::uint64_t n){
        std::string body = a.body;
        if(a.vary && !body.empty() && body.back() == '}') body.insert(body.size() - 1, ",\"seed\":" + std::to_string(n));
        std::string r = (body.empty() ? "GET " : "POST ") + a.path + " HTTP/1.1\r\nHost: " + a.host + "\r\n";
        if(!body.empty()) r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        if(!a.keepalive) r += "Connection: close\r\n";
        return r + "\r\n" + body;
    }

    //read one whole response; returns the status code, or 0 if the connection failed. close: the server will close it
    int read_response(int fd, std::string& buf, bool& close){
        char chunk[65536];
        std::size_t he;
        while((he = buf.find("\r\n\r\n")) == std::string::npos){
            const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
            if(n <= 0) return 0;
            buf.append(chunk, static_cast<std::size_t>(n));
        }
        const int status = std::atoi(buf.c_str() + 9);
        std::size_t cl = 0;
        for(std::size_t p = 0; p < he;){
            const std::size_t e = buf.find("\r\n", p);
            if(e - p > 16 && (buf.compare(p, 16, "Content-Length: ") == 0 || buf.compare(p, 16, "content-length: ") == 0))
                cl = std::strtoul(buf.c_str() + p + 16, nullptr, 10);
            if(buf.compare(p, e - p, "Connection: close") == 0) close = true;
            p = e + 2;
        }
        while(buf.size() < he + 4 + cl){
            const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
            if(n <= 0) return 0;
            buf.append(chunk, static_cast<std::size_t>(n));
        }
        buf.erase(0, he + 4 + cl);
        return status;
    }
}

int main(int argc, char** argv){
    std::signal(SIGPIPE, SIG_IGN);
    Args a;
    for(int i = 1; i < argc; ++i){
        const std::string k = argv[i];
        auto v = [&]{ if(i + 1 >= argc) usage((k + " needs a value").c_str()); return std::string(argv[++i]); };
        if(k == "--host") a.host = v();
        else if(k == "--port") a.port = std::atoi(v().c_str());
        else if(k == "--path") a.path = v();
        else if(k == "--body"){ std::ifstream f(v()); if(!f) usage("cannot read --body"); std::stringstream ss; ss << f.rdbuf(); a.body = ss.str(); }
        else if(k == "--connections") a.connections = std::max(1, std::atoi(v().c_str()));
        else if(k == "--duration") a.duration = std::atof(v().c_str());
        else if(k == "--warmup") a.warmup = std::atof(v().c_str());
        else if(k == "--idle") a.idle = std::max(0, std::atoi(v().c_str()));
        else if(k == "--vary-seed") a.vary = true;
        else if(k == "--no-keepalive") a.keepalive = false;
        else usage(("unknown argument " + k).c_str());
    }
    while(!a.body.empty() && (a.body.back() == '\n' || a.body.back() == ' ')) a.body.pop_back();

    std::vector<int> idle;
    for(int i = 0; i < a.idle; ++i){ const int fd = dial(a); if(fd >= 0) idle.push_back(fd); }

    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const auto measure_from = t0 + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(a.warmup));
    const auto end = measure_from + std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(a.duration));
    std::atomic<std::uint64_t> seq{0}, ok{0}, bad{0}, failed{0}, timed_out{0};
    //no answer wait outlives the window by more than half a second
    const auto set_deadline = [&](int fd){
        const double left = std::max(0.05, std::chrono::duration<double>(end - clock::now()).count() + 0.5);
        timeval tv{};
        tv.tv_sec = static_cast<decltype(tv.tv_sec)>(left);
        tv.tv_usec = static_cast<decltype(tv.tv_usec)>((left - static_cast<double>(tv.tv_sec)) * 1e6);
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    };
    std::mutex mu;
    qre::stream::LatencyHistogram all;

    std::vector<std::thread> ts;
    for(int c = 0; c < a.connections; ++c){
        ts.emplace_back([&]{
            qre::stream::LatencyHistogram mine;
            int fd = -1;
            std::string buf;
            while(clock::now() < end){
                if(fd < 0){ fd = dial(a); buf.clear(); if(fd < 0){ failed++; std::this_thread::sleep_for(std::chrono::milliseconds(10)); continue; } }
                const std::string req = request(a, seq++);
                set_deadline(fd);
                const auto s = clock::now();
                const bool sent = ::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size());
                bool server_closes = false;
                const int status = sent ? read_response(fd, buf, server_closes) : 0;
                const auto e = clock::now();
                if(s < end && e > end && status == 0) timed_out++;      //still waiting for an answer when the window closed
                if(s >= measure_from && e <= end){
                    if(status == 0) failed++;
                    else if(status >= 200 && status < 300){ ok++; mine.record(std::chrono::duration_cast<std::chrono::nanoseconds>(e - s).count()); }
                    else bad++;
                }
                if(status == 0 || !a.keepalive || server_closes){ ::close(fd); fd = -1; }
            }
            if(fd >= 0) ::close(fd);
            std::lock_guard<std::mutex> lk(mu);
            all.merge(mine);
        });
    }
    for(auto& t : ts) t.join();
    for(int fd : idle) ::close(fd);

    const double secs = a.duration;
    std::printf("{\"path\":\"%s\",\"connections\":%d,\"idle\":%d,\"keepalive\":%s,\"vary\":%s,\"seconds\":%.1f,"
                "\"ok\":%llu,\"non_2xx\":%llu,\"failed\":%llu,\"timed_out\":%llu,\"rps\":%.1f,"
                "\"p50_ms\":%.3f,\"p90_ms\":%.3f,\"p99_ms\":%.3f,\"p999_ms\":%.3f,\"max_ms\":%.3f}\n",
                a.path.c_str(), a.connections, a.idle, a.keepalive ? "true" : "false", a.vary ? "true" : "false", secs,
                static_cast<unsigned long long>(ok.load()), static_cast<unsigned long long>(bad.load()), static_cast<unsigned long long>(failed.load()),
                static_cast<unsigned long long>(timed_out.load()), static_cast<double>(ok.load()) / secs,
                all.percentile(50) / 1e6, all.percentile(90) / 1e6, all.percentile(99) / 1e6, all.percentile(99.9) / 1e6,
                static_cast<double>(all.max()) / 1e6);
    return 0;
}

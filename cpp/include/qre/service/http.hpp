#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#include "qre/core/exceptions.hpp"

//Phase 27: an HTTP/1.1 server over POSIX sockets for the risk service (qre_serve).
//What it does:
//  - requests with a Content-Length body (no chunked uploads: 501), keep-alive, HEAD, Expect: 100-continue
//  - limits on everything a client controls: header bytes (431), body bytes (413), time to send a request (408),
//    idle keep-alive time, connections at once (503 beyond the limit), requests per connection
//  - rejects ambiguous framing that proxies could read differently (two different Content-Lengths, Content-Length
//    together with Transfer-Encoding, folded header lines), so one request cannot be smuggled inside another
//  - stop() drains: requests already being read or computed finish, their answers say Connection: close, then run()
//    returns. Safe to call from another thread; a signal handler should set a flag that a thread turns into stop()
//How: one I/O thread accepts connections and watches idle ones with poll(); a fixed pool of worker threads reads,
//computes and answers one request at a time, then hands the connection back. The first version gave each worker a
//connection for its whole life; Experiment 32 measures the difference (Config::dispatch keeps both).
namespace qre::service::http{
    struct Header{ std::string name; std::string value; };       //name in lowercase

    struct Request{
        std::string method;
        std::string target;          //as sent: path and query
        std::string path;
        std::string query;
        int minor_version = 1;       //HTTP/1.minor
        std::vector<Header> headers;
        std::string body;
        std::string peer;
        const std::string* header(std::string_view name) const {
            for(const auto& h : headers) if(h.name == name) return &h.value;
            return nullptr;
        }
    };

    struct Response{
        int status = 200;
        std::string content_type = "application/json";
        std::string body;
        std::vector<Header> headers;
        Response& add(std::string name, std::string value){ headers.push_back({std::move(name), std::move(value)}); return *this; }
    };

    using Handler = std::function<Response(const Request&)>;

    //How connections meet worker threads (Experiment 32):
    //  Request: a poller thread holds idle connections and hands one to a worker only when a request arrives, so an
    //           open but quiet connection costs a file descriptor, not a thread (the default)
    //  Connection: a worker takes a connection and keeps it until it closes or idles out (the first design)
    enum class Dispatch { Request, Connection };

    struct Config{
        Dispatch dispatch = Dispatch::Request;
        std::string host = "127.0.0.1";
        int port = 8080;                     //0: any free port (see Server::port())
        int threads = 4;
        int backlog = 512;
        int max_connections = 256;
        std::size_t max_header_bytes = 16 * 1024;
        std::size_t max_body_bytes = 1 << 20;
        int request_timeout_ms = 10'000;      //from the first byte of a request to its last
        int idle_timeout_ms = 5'000;          //keep-alive: time to wait for the next request
        int max_requests_per_connection = 10'000;
        //Request mode: after answering, a worker waits this long for the same connection's next request before
        //handing it back to the poller, if no other connection is waiting for a worker. 0: never. 200 us took one
        //busy client per worker from 37k to 65k requests/s with no stall from idle connections (Experiment 32), and
        //bounds the extra wait of a request that arrives while every worker lingers at 0.2 ms.
        int linger_us = 200;
    };

    struct Stats{
        std::atomic<long> connections_open{0};        //all open connections, idle or being served
        std::atomic<long> connections_total{0};
        std::atomic<long> connections_refused{0};     //over max_connections
        std::atomic<long> requests_total{0};
        std::atomic<long> protocol_errors{0};         //4xx/5xx from the server itself (malformed, too big, too slow)
        std::atomic<long> queued{0};                  //with a request to read, waiting for a worker
    };

    inline const char* reason(int status){
        switch(status){
            case 100: return "Continue";
            case 200: return "OK";
            case 204: return "No Content";
            case 304: return "Not Modified";
            case 400: return "Bad Request";
            case 404: return "Not Found";
            case 405: return "Method Not Allowed";
            case 408: return "Request Timeout";
            case 411: return "Length Required";
            case 413: return "Content Too Large";
            case 415: return "Unsupported Media Type";
            case 422: return "Unprocessable Content";
            case 429: return "Too Many Requests";
            case 431: return "Request Header Fields Too Large";
            case 500: return "Internal Server Error";
            case 501: return "Not Implemented";
            case 503: return "Service Unavailable";
            case 505: return "HTTP Version Not Supported";
            default: return "Status";
        }
    }

    inline std::string error_body(std::string_view msg){
        std::string out = "{\"error\":\"";
        for(char c : msg){
            if(c == '"' || c == '\\'){ out += '\\'; out += c; }
            else if(static_cast<unsigned char>(c) >= 0x20) out += c;
        }
        out += "\"}";
        return out;
    }

    inline Response error(int status, std::string_view msg){
        Response r;
        r.status = status;
        r.body = error_body(msg);
        return r;
    }

    inline std::string lower(std::string_view s){
        std::string o(s);
        for(char& c : o) if(c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return o;
    }

    inline bool has_token(std::string_view list, std::string_view token){
        //comma-separated, case-insensitive
        std::size_t i = 0;
        while(i <= list.size()){
            std::size_t j = list.find(',', i);
            if(j == std::string_view::npos) j = list.size();
            std::string_view t = list.substr(i, j - i);
            while(!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.remove_prefix(1);
            while(!t.empty() && (t.back() == ' ' || t.back() == '\t')) t.remove_suffix(1);
            if(lower(t) == lower(token)) return true;
            i = j + 1;
        }
        return false;
    }

    //Parse the head (request line and headers, without the final blank line). Returns an error response on failure.
    inline std::optional<Response> parse_head(std::string_view head, Request& req, std::size_t& content_length){
        const auto bad = [](std::string_view m){ return std::optional<Response>(error(400, m)); };
        const std::size_t eol = head.find("\r\n");
        const std::string_view line = head.substr(0, eol);
        const std::size_t s1 = line.find(' ');
        const std::size_t s2 = s1 == std::string_view::npos ? s1 : line.find(' ', s1 + 1);
        if(s1 == std::string_view::npos || s2 == std::string_view::npos || line.find(' ', s2 + 1) != std::string_view::npos)
            return bad("malformed request line");
        req.method = std::string(line.substr(0, s1));
        req.target = std::string(line.substr(s1 + 1, s2 - s1 - 1));
        const std::string_view ver = line.substr(s2 + 1);
        if(req.method.empty() || req.target.empty() || req.target[0] != '/') return bad("malformed request line");
        for(char c : req.method) if(c < 'A' || c > 'Z') return bad("malformed method");
        if(ver == "HTTP/1.1") req.minor_version = 1;
        else if(ver == "HTTP/1.0") req.minor_version = 0;
        else if(ver.substr(0, 5) == "HTTP/") return std::optional<Response>(error(505, "only HTTP/1.0 and 1.1"));
        else return bad("malformed request line");
        const std::size_t q = req.target.find('?');
        req.path = req.target.substr(0, q);
        req.query = q == std::string::npos ? "" : req.target.substr(q + 1);

        std::optional<std::size_t> cl;
        bool te = false;
        std::size_t pos = eol == std::string_view::npos ? head.size() : eol + 2;
        while(pos < head.size()){
            std::size_t e = head.find("\r\n", pos);
            if(e == std::string_view::npos) e = head.size();
            const std::string_view h = head.substr(pos, e - pos);
            pos = e + 2;
            if(h.empty()) continue;
            if(h[0] == ' ' || h[0] == '\t') return bad("folded header lines are not allowed");
            const std::size_t colon = h.find(':');
            if(colon == std::string_view::npos || colon == 0) return bad("malformed header");
            for(std::size_t k = 0; k < colon; ++k){
                const char c = h[k];
                if(c == ' ' || c == '\t' || static_cast<unsigned char>(c) < 0x21) return bad("malformed header name");
            }
            std::string_view v = h.substr(colon + 1);
            while(!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
            while(!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
            Header hd{lower(h.substr(0, colon)), std::string(v)};
            if(hd.name == "content-length"){
                if(hd.value.empty() || hd.value.size() > 15) return bad("invalid Content-Length");
                std::size_t n = 0;
                for(char c : hd.value){ if(c < '0' || c > '9') return bad("invalid Content-Length"); n = n * 10 + static_cast<std::size_t>(c - '0'); }
                if(cl && *cl != n) return bad("conflicting Content-Length headers");
                cl = n;
            } else if(hd.name == "transfer-encoding") te = true;
            req.headers.push_back(std::move(hd));
        }
        if(te && cl) return bad("both Content-Length and Transfer-Encoding");
        if(te) return std::optional<Response>(error(501, "chunked request bodies are not supported; send Content-Length"));
        content_length = cl.value_or(0);
        return std::nullopt;
    }

    inline bool keep_alive(const Request& req){
        const std::string* c = req.header("connection");
        if(req.minor_version == 0) return c && has_token(*c, "keep-alive");
        return !(c && has_token(*c, "close"));
    }

    inline std::string http_date(){
        char buf[64];
        const std::time_t t = std::time(nullptr);
        std::tm g{};
        gmtime_r(&t, &g);
        const std::size_t n = std::strftime(buf, sizeof(buf), "%a, %d %b %Y %H:%M:%S GMT", &g);
        return std::string(buf, n);
    }

    inline std::string serialize(const Response& r, bool head_only, bool keep){
        std::string out;
        out.reserve(160 + r.body.size());
        out += "HTTP/1.1 ";
        out += std::to_string(r.status);
        out += ' ';
        out += reason(r.status);
        out += "\r\nDate: ";
        out += http_date();
        out += "\r\nContent-Length: ";
        out += std::to_string(r.body.size());
        if(!r.content_type.empty()){ out += "\r\nContent-Type: "; out += r.content_type; }
        for(const auto& h : r.headers){ out += "\r\n"; out += h.name; out += ": "; out += h.value; }
        out += keep ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n";
        if(!head_only) out += r.body;
        return out;
    }

    class Server{
    public:
        Server(Config cfg, Handler handler) : cfg_(std::move(cfg)), handler_(std::move(handler)) {
            if(::pipe(wake_) != 0 || ::pipe(notify_) != 0) throw InvalidInputError("pipe failed");
            ::fcntl(notify_[0], F_SETFL, ::fcntl(notify_[0], F_GETFL, 0) | O_NONBLOCK);
            ::fcntl(notify_[1], F_SETFL, ::fcntl(notify_[1], F_GETFL, 0) | O_NONBLOCK);
            listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
            if(listen_fd_ < 0) throw InvalidInputError("socket failed");
            int one = 1;
            ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<std::uint16_t>(cfg_.port));
            if(::inet_pton(AF_INET, cfg_.host.c_str(), &a.sin_addr) != 1) throw InvalidInputError("bad listen address " + cfg_.host);
            if(::bind(listen_fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0)
                throw InvalidInputError("cannot listen on " + cfg_.host + ":" + std::to_string(cfg_.port) + ": " + std::strerror(errno));
            if(::listen(listen_fd_, cfg_.backlog) != 0) throw InvalidInputError("listen failed");
            ::fcntl(listen_fd_, F_SETFL, ::fcntl(listen_fd_, F_GETFL, 0) | O_NONBLOCK);
            socklen_t len = sizeof(a);
            ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&a), &len);
            port_ = ntohs(a.sin_port);
        }
        ~Server(){
            stop();
            wait();
            if(listen_fd_ >= 0) ::close(listen_fd_);
            for(int fd : {wake_[0], wake_[1], notify_[0], notify_[1]}) ::close(fd);
        }
        Server(const Server&) = delete;
        Server& operator=(const Server&) = delete;

        int port() const { return port_; }
        const Stats& stats() const { return stats_; }
        const Config& config() const { return cfg_; }
        bool stopping() const { return stopping_.load(); }

        void start(){
            for(int i = 0; i < std::max(1, cfg_.threads); ++i) workers_.emplace_back([this]{ worker(); });
            io_ = std::thread([this]{ io_loop(); });
        }

        //Begin draining. The wake pipe is written once and never read, so every later poll() on it returns at once.
        void stop(){
            if(stopping_.exchange(true)) return;
            const char c = 'x';
            [[maybe_unused]] const auto n = ::write(wake_[1], &c, 1);
            { std::lock_guard<std::mutex> lk(mu_); }
            cv_.notify_all();
        }

        void wait(){
            if(io_.joinable()) io_.join();
            for(auto& t : workers_) if(t.joinable()) t.join();
            workers_.clear();
        }

    private:
        //One client connection. Its buffer holds bytes read but not yet answered (a pipelined next request).
        struct Conn{
            int fd = -1;
            std::string peer;
            std::string buf;
            int served = 0;
            std::chrono::steady_clock::time_point idle_since{};
        };
        using ConnPtr = std::unique_ptr<Conn>;

        Config cfg_;
        Handler handler_;
        int listen_fd_ = -1;
        int port_ = 0;
        int wake_[2] = {-1, -1};          //written once by stop()
        int notify_[2] = {-1, -1};        //written by workers handing a connection back to the poller
        std::atomic<bool> stopping_{false};
        std::thread io_;
        std::vector<std::thread> workers_;
        std::mutex mu_;
        std::condition_variable cv_;
        std::deque<ConnPtr> ready_;       //connections with a request to read, waiting for a worker
        std::mutex back_mu_;
        std::vector<ConnPtr> back_;       //connections a worker is done with, for the poller
        std::atomic<bool> io_done_{false};
        Stats stats_;

        static void no_sigpipe([[maybe_unused]] int fd){
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        }
        static int send_flags(){
#ifdef MSG_NOSIGNAL
            return MSG_NOSIGNAL;
#else
            return 0;
#endif
        }

        void refuse(int fd, const char* why){
            const std::string r = serialize(error(503, why), false, false);
            [[maybe_unused]] const auto n = ::send(fd, r.data(), r.size(), send_flags());
            ::close(fd);
        }

        void close_conn(ConnPtr& c){
            ::close(c->fd);
            stats_.connections_open--;
            c.reset();
        }

        void to_workers(ConnPtr c){
            {
                std::lock_guard<std::mutex> lk(mu_);
                ready_.push_back(std::move(c));
                stats_.queued++;
            }
            cv_.notify_one();
        }

        //The I/O thread: accepts connections and, in Request mode, watches idle kept-alive connections and hands each
        //to a worker only when it has bytes to read. In Connection mode a new connection goes straight to a worker,
        //which keeps it until it closes (the first design; Experiment 32 compares the two).
        void io_loop(){
            const bool per_request = cfg_.dispatch == Dispatch::Request;
            std::vector<ConnPtr> idle;
            std::vector<pollfd> pfds;
            while(!stopping_){
                {
                    std::lock_guard<std::mutex> lk(back_mu_);
                    for(auto& c : back_){ c->idle_since = std::chrono::steady_clock::now(); idle.push_back(std::move(c)); }
                    back_.clear();
                }
                pfds.assign({{listen_fd_, POLLIN, 0}, {wake_[0], POLLIN, 0}, {notify_[0], POLLIN, 0}});
                for(const auto& c : idle) pfds.push_back({c->fd, POLLIN, 0});
                int timeout = -1;
                if(!idle.empty()) timeout = std::min(1000, cfg_.idle_timeout_ms);
                if(::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), timeout) < 0){ if(errno == EINTR) continue; break; }
                if(stopping_ || (pfds[1].revents & POLLIN)) break;
                if(pfds[2].revents & POLLIN){ char b[256]; while(::read(notify_[0], b, sizeof(b)) > 0){} }
                //idle connections: readable ones go to a worker, ones idle too long are closed
                const auto now = std::chrono::steady_clock::now();
                std::vector<ConnPtr> keep;
                for(std::size_t i = 0; i < idle.size(); ++i){
                    const short re = pfds[3 + i].revents;
                    if(re & (POLLIN | POLLHUP | POLLERR)) to_workers(std::move(idle[i]));
                    else if(now - idle[i]->idle_since > std::chrono::milliseconds(cfg_.idle_timeout_ms)) close_conn(idle[i]);
                    else keep.push_back(std::move(idle[i]));
                }
                idle.swap(keep);
                if(!(pfds[0].revents & POLLIN)) continue;
                while(true){                                       //accept everything waiting
                    sockaddr_in peer{};
                    socklen_t len = sizeof(peer);
                    const int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &len);
                    if(fd < 0) break;
                    no_sigpipe(fd);
                    int one = 1;
                    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
                    stats_.connections_total++;
                    if(stats_.connections_open.load() >= cfg_.max_connections){
                        stats_.connections_refused++;
                        refuse(fd, "server busy: too many connections");
                        continue;
                    }
                    stats_.connections_open++;
                    auto c = std::make_unique<Conn>();
                    c->fd = fd;
                    char ip[INET_ADDRSTRLEN] = {0};
                    ::inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof(ip));
                    c->peer = ip;
                    c->idle_since = std::chrono::steady_clock::now();
                    if(per_request) idle.push_back(std::move(c));     //wait for its first byte here, not in a worker
                    else to_workers(std::move(c));
                }
            }
            ::close(listen_fd_);
            listen_fd_ = -1;
            io_done_ = true;
            //draining: idle connections are closed now; ones waiting for a worker are told to come back later
            for(auto& c : idle) close_conn(c);
            {
                std::lock_guard<std::mutex> lk(back_mu_);
                for(auto& c : back_) close_conn(c);
                back_.clear();
            }
            std::lock_guard<std::mutex> lk(mu_);
            for(auto& c : ready_){
                refuse(c->fd, "server is shutting down");
                c.reset();
                stats_.connections_open--;
                stats_.queued--;
            }
            ready_.clear();
        }

        void worker(){
            while(true){
                ConnPtr c;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]{ return stopping_ || !ready_.empty(); });
                    if(ready_.empty()) return;                    //stopping and nothing left
                    c = std::move(ready_.front());
                    ready_.pop_front();
                    stats_.queued--;
                }
                const bool open = serve(*c);
                if(!open || stopping_ || cfg_.dispatch == Dispatch::Connection){ close_conn(c); continue; }
                //back to the poller until its next request arrives
                bool late;
                {
                    std::lock_guard<std::mutex> lk(back_mu_);
                    late = io_done_;
                    if(!late) back_.push_back(std::move(c));
                }
                if(late){ close_conn(c); continue; }
                const char b = 'n';
                [[maybe_unused]] const auto n = ::write(notify_[1], &b, 1);
            }
        }

        //Request mode's short wait for a hot connection's next request; never while another connection is queued
        bool linger(int fd){
            if(cfg_.linger_us <= 0 || stats_.queued.load() > 0 || stopping_ || fd >= FD_SETSIZE) return false;
            fd_set r;
            FD_ZERO(&r);
            FD_SET(fd, &r);
            timeval tv{0, static_cast<decltype(tv.tv_usec)>(cfg_.linger_us)};
            return ::select(fd + 1, &r, nullptr, nullptr, &tv) > 0;
        }

        //Wait until fd is readable (or writable). false on timeout, error or (for reads between requests) stop.
        bool wait_fd(int fd, short ev, int timeout_ms, bool stop_wakes){
            pollfd p[2] = {{fd, ev, 0}, {wake_[0], POLLIN, 0}};
            const int n = ::poll(p, stop_wakes ? 2 : 1, timeout_ms);
            if(n <= 0) return false;
            if(stop_wakes && (p[1].revents & POLLIN) && !(p[0].revents & ev)) return false;
            return (p[0].revents & (ev | POLLHUP | POLLERR)) != 0;
        }

        bool send_all(int fd, std::string_view data){
            std::size_t off = 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.request_timeout_ms);
            while(off < data.size()){
                const ssize_t n = ::send(fd, data.data() + off, data.size() - off, send_flags());
                if(n > 0){ off += static_cast<std::size_t>(n); continue; }
                if(n < 0 && (errno == EINTR)) continue;
                if(n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)){
                    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
                    if(left <= 0 || !wait_fd(fd, POLLOUT, static_cast<int>(left), false)) return false;
                    continue;
                }
                return false;
            }
            return true;
        }

        void reply_error(int fd, const Response& r){
            stats_.protocol_errors++;
            send_all(fd, serialize(r, false, false));
        }

        //Answer requests on c. Connection mode: until the connection closes or idles out. Request mode: the request
        //that woke it, plus any further ones already in its buffer (pipelining); then it goes back to the poller.
        //Returns whether the connection is still open.
        bool serve(Conn& c){
            const bool per_request = cfg_.dispatch == Dispatch::Request;
            const int fd = c.fd;
            std::string& buf = c.buf;
            char chunk[16384];
            bool first = true;
            while(c.served < cfg_.max_requests_per_connection){
                //in Request mode, a second request is only taken if it already arrived, or arrives within linger_us
                //while nobody else waits for a worker
                if(per_request && !first && buf.find("\r\n\r\n") == std::string::npos && !linger(fd)) return true;
                //1. the head: wait up to idle_timeout for the first byte (Connection mode), then request_timeout
                std::size_t head_end = std::string::npos;
                std::chrono::steady_clock::time_point deadline{};
                bool started = !buf.empty() || (per_request && first);
                if(started) deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.request_timeout_ms);
                while((head_end = buf.find("\r\n\r\n")) == std::string::npos){
                    if(buf.size() > cfg_.max_header_bytes){ reply_error(fd, error(431, "request head too large")); return false; }
                    int timeout = cfg_.idle_timeout_ms;
                    if(started){
                        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
                        if(left <= 0){ reply_error(fd, error(408, "request took too long to arrive")); return false; }
                        timeout = static_cast<int>(left);
                    }
                    if(!wait_fd(fd, POLLIN, timeout, !started)){
                        if(started && !buf.empty()) reply_error(fd, error(408, "request took too long to arrive"));
                        return false;                              //idle, or stopping between requests
                    }
                    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
                    if(n == 0) return false;
                    if(n < 0){ if(errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue; return false; }
                    if(!started){ started = true; deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.request_timeout_ms); }
                    buf.append(chunk, static_cast<std::size_t>(n));
                }
                first = false;
                if(head_end > cfg_.max_header_bytes){ reply_error(fd, error(431, "request head too large")); return false; }

                Request req;
                req.peer = c.peer;
                std::size_t body_len = 0;
                if(auto err = parse_head(std::string_view(buf).substr(0, head_end), req, body_len)){ reply_error(fd, *err); return false; }
                if(body_len > cfg_.max_body_bytes){ reply_error(fd, error(413, "request body too large")); return false; }
                const std::string* expect = req.header("expect");
                if(expect && lower(*expect) == "100-continue" && buf.size() - head_end - 4 < body_len){
                    if(!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
                }
                //2. the body
                while(buf.size() - head_end - 4 < body_len){
                    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
                    if(left <= 0 || !wait_fd(fd, POLLIN, static_cast<int>(left), false)){ reply_error(fd, error(408, "request body took too long to arrive")); return false; }
                    const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
                    if(n == 0) return false;
                    if(n < 0){ if(errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue; return false; }
                    buf.append(chunk, static_cast<std::size_t>(n));
                }
                req.body = buf.substr(head_end + 4, body_len);
                buf.erase(0, head_end + 4 + body_len);           //anything after is the next pipelined request

                //3. answer
                stats_.requests_total++;
                c.served++;
                Response res;
                try { res = handler_(req); }
                catch(...){ res = error(500, "internal error"); }
                const bool keep = keep_alive(req) && !stopping_ && c.served < cfg_.max_requests_per_connection;
                if(!send_all(fd, serialize(res, req.method == "HEAD", keep)) || !keep) return false;
            }
            return false;
        }
    };
}

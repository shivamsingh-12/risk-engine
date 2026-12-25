**Experiment 32 (Phase 27): Where Does the Risk Service Spend Its Time Under Load, and What Does Each Fix Buy?**

**Objective**  
`qre_serve` is the engine as an HTTP/JSON service:
- endpoints `/v1/var`, `/v1/backtest`, `/v1/options/price`, `/healthz` and `/metrics`;
- an OpenAPI description, validated requests and a response cache;
- Prometheus metrics and Server-Timing phases.

`qre_load` is a closed-loop load generator for it. Profiling during the build pointed at three design choices, and each can be switched back on the command line:
- *Who owns a connection.* The first design gave each worker thread a connection until it closed. The fix is a poller thread that holds idle connections and hands one to a worker only when a request arrives.
- *How the cache is looked up.* The first design parsed and validated the body and re-serialized it as the cache key. The fix looks the raw request bytes up first.
- *How numbers are read.* `strtod` against `std::from_chars`.

The load test then found a cost of the dispatch fix, and a fourth change, *linger*, was measured to win it back. The questions:
1. What does each choice cost and buy?
2. Where does a request's time go?
3. How does the service scale with threads?

**Methodology**  
- Both programs on one machine: the project's 2-core cloud workspace, Release build, GCC 13. The loader takes CPU from the server, so absolute throughputs understate a dedicated machine. The comparisons are what count.
- Each run lasts 6 seconds after 1 second of warm-up. Latency is measured from the first byte sent to the last byte received.
- The loader now ends every wait for an answer half a second after the measured window. A client still waiting then is counted as *timed out*, a client starved by the server. Before this change, a starved client blocked the run for about 40 seconds.
- *Part 1, dispatch:* `/v1/options/price` (tiny and fast), 4 workers, 4 busy clients plus 0 to 32 idle kept-alive connections, then 16 and 64 busy clients. Connection against request dispatch, both without linger.
- *Part 2, cache and parsing:* `/v1/var` with 250, 1,000 and 4,000 days of 5 holdings (13 to 211 KB bodies). Repeated bodies are cache hits (raw-byte lookup on or off); a new seed per request makes every request a miss (`from_chars` or `strtod`).
- *Part 3, phases:* 25 cold requests per size, reading the server's own Server-Timing header (parse, validate, compute).
- *Part 4, threads:* 1 to 8 workers, 8 clients, every request computed (1,000 days).
- *Part 5, linger:* request dispatch where a worker that has just answered waits up to 0, 50, 200 or 1,000 µs for the same connection's next request before handing it back, and only while no other connection is waiting for a worker.

**Results** (results/*.csv)

Part 1, dispatch (4 workers):

| Clients | Idle connections | Connection dispatch | Request dispatch |
| :---- | ----: | :---- | :---- |
| 4 | 0 | 113,830 req/s | 43,301 req/s |
| 4 | 4 | 32,284 req/s | 42,913 req/s |
| 4 | 8 | **0: all 4 clients starved** | 40,999 req/s |
| 4 | 32 | **0: all 4 clients starved** | 38,858 req/s |
| 16 | 0 | 66,562 req/s | 54,208 req/s |
| 64 | 0 | 71,345 req/s | 56,004 req/s |

- With each worker owning a connection, four idle browser-style connections are enough to take every worker. From eight upwards, busy clients got no answer at all for the whole run.
- Request dispatch never starved anyone. It was 2.6 times slower for one busy client per worker, though, because every request crosses from the poller to a worker and back.

Part 5, linger (request dispatch, 4 workers):

| Linger | 4 clients | 4 clients + 32 idle | 16 clients | 64 clients |
| :---- | ----: | ----: | ----: | ----: |
| 0 | 39,069 | 37,916 | 56,856 | 55,837 |
| 50 µs | 60,718 | 70,699 | 59,389 | 60,130 |
| **200 µs (default)** | **59,665** | **65,040** | 53,023 | 62,823 |
| 1,000 µs | 72,995 | 70,560 | 61,386 | 63,060 |

- A short linger took a busy connection's throughput from 39,000 to 60,000–73,000 requests a second, with no starvation from 32 idle connections. A linger only happens when nobody else is queued, so at 16 and 64 clients it changes little, within this machine's run-to-run noise of about ±10%.
- 200 µs is the default. Longer lingers bought a little more, but up to the linger time is the extra wait of a request that arrives while every worker lingers. 0.2 ms keeps that well below a computed request's own time.

Part 2, the cache and number parsing:

| Days (body) | Hit, raw-byte lookup | Hit, parse first (before) | Miss, from_chars | Miss, strtod (before) |
| :---- | ----: | ----: | ----: | ----: |
| 250 (13 KB) | 66,985 req/s | 7,433 | 4,392 | 3,149 |
| 1,000 (53 KB) | 46,010 | 1,824 | 1,416 | 1,008 |
| 4,000 (211 KB) | 13,486 | 394 | 386 | 288 |

- Looking the raw bytes up first made a cache hit 9 to 34 times faster. A hit that parsed first cost nearly as much as computing the answer, because reading a 4,000-day body takes longer than the VaR itself.
- `from_chars` made misses 34–40% faster.

Part 3, where a cold request's time goes (medians, ms):

| Days | Parse | Validate | Compute | Client total |
| :---- | ----: | ----: | ----: | ----: |
| 250 | 0.15 (strtod 0.33) | 0.03 | 0.32 | 1.03 |
| 1,000 | 0.54 (1.14) | 0.07 | 0.75 | 2.23 |
| 4,000 | 1.95 (3.50) | 0.26 | 2.58 | 5.93 |

Even with `from_chars`, parsing is 40–75% of the computation's own time. The rest of the client's total is the network round trip, sending a body of up to 211 KB and serialization.

Part 4, threads (every request computed): 666 req/s on 1 worker, 1,398 on 2, then flat (1,341 on 4, 1,374 on 8). Throughput saturates at this machine's two cores, while latency at the 99th percentile rose from 8 ms (2 workers) to 15 ms (8): more threads than cores only queue the work less visibly.

**What changed in the code**
- Request dispatch with a poller, a raw-byte cache lookup and `from_chars` were already in place. The switches `--dispatch connection`, `--no-raw-key` and `--slow-numbers` stay for this experiment.
- New: linger (`http::Config::linger_us`, default 200 µs, `--linger-us`), the loader's answer deadline and its `timed_out` count.
- The HTTP, server and service tests pass, also under ThreadSanitizer.

**Limits**
- One 2-core machine for both sides. A dedicated server would show higher numbers and, at 4 and 8 workers, the thread scaling this machine cannot.
- Closed-loop clients send their next request only after the answer, so they cannot show what an open flood of requests does to queueing.
- Linger was measured on one fast endpoint. A computed endpoint spends its time in the computation, where linger matters little.

Run: `cmake --build build --target qre_serve qre_load && python3 cpp/experiments/service-load/service_load_experiment.py --build build` (about 10 minutes).

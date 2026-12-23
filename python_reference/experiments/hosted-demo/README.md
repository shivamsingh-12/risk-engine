**Experiment 28 (Phase 23): Serving the App from a Tenth of a CPU Core**

**Objective**  
The app was built for one person on a laptop. Phase 23 puts it on a public page, on a free host that gives it 0.1 of a CPU core and 512 MB of memory. An analysis with all eight models needs more than 20 seconds of processor time, so on a tenth of a core it cannot simply run on request. The experiment asks:
1. How long does each kind of request take as the CPU shrinks from 2 cores to 0.1, and which ones can be offered at all?
2. What happens when more visitors arrive than the server can handle, with and without the demo's limits?
3. What does a live stream cost, and how cheap can it be made?

**Methodology**  
Everything runs inside the demo's own Docker image, with Docker's `--cpus` and `--memory=512m` limits on a 2-core machine. The host's own limits should behave similarly, but I have not measured them.

*Part 1, one visitor.* Containers with 2, 0.5 and 0.1 CPUs. Five requests of each kind, one at a time, with a pause between them: an example portfolio (computed when the image was built), a random four-asset portfolio, a stress test, and the same portfolios a second time. Then one random portfolio with all eight models, which the demo does not offer. Medians are reported.

*Part 2, many visitors at 0.1 CPU.* Each of 2, 8 or 24 visitors analyzes a new random portfolio, looks at it for 5 seconds, and repeats, for 90 seconds. They ignore the server's advice on when to retry. One more visitor opens an example every 5 seconds, and a probe calls `/healthz` once a second. Two versions of the server:
- **protected:** the demo as deployed. One calculation at a time, at most four waiting (others get a 503 at once), examples and repeated requests answered from stored results.
- **unprotected:** the same code with the cache off and an unlimited queue.

*Part 3, streams.* `qre_stream` with six holdings at 1,000 ticks per second for 20 seconds. The new `--idle-us` option sets how long the risk thread sleeps when no ticks are waiting (it was fixed at 50 microseconds). Reported: CPU used, including startup, and the latency from tick to updated risk.

The tests check each limit separately (the queue, the rate limiter, the bounded cache, private streams), that three simultaneous requests for the same portfolio run one calculation, and that the baked results match exactly what the page asks for. CI builds the image, runs it at 0.1 CPU and 512 MB, and runs `deploy/smoke.py` against it.

**Results**

Part 1: response time for one visitor:

| Request | 2 CPUs | 0.5 CPU | 0.1 CPU |
| :---- | :---- | :---- | :---- |
| Example portfolio, 8 models (computed at build) | 3 ms | 3 ms | 3 ms |
| Own portfolio, 4 fast models | 0.27 s | 0.52 s | 3.2 s |
| The same portfolio again | 3 ms | 3 ms | 3 ms |
| Stress test | 34 ms | 32 ms | 99 ms |
| Own portfolio, all 8 models (not offered) | 10.8 s | 45.8 s | 275 s |
| Container start until healthy | 1.4 s | 1.9 s | 13.8 s |

Part 2: 90 seconds at 0.1 CPU:

| Server | Visitors | Answered per minute | Refused per minute | Wait, median | Wait, longest | Example, median | Health check, longest |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| protected | 2 | 13.3 | 0 | 3.4 s | 7.6 s | 0.29 s | 0.9 s |
| protected | 8 | 15.3 | 21 | 17.9 s | 20.2 s | 0.19 s | 0.5 s |
| protected | 24 | 14.7 | 203 | 19.8 s | 21.8 s | 0.21 s | 0.8 s |
| unprotected | 2 | 9.3 | 0 | 7.3 s | 9.3 s | 6.6 s | 0.6 s |
| unprotected | 8 | 13.3 | 0 | 28.0 s | 32.5 s | 27.8 s | 0.6 s |
| unprotected | 24 | 16.0 | 0 | 47.5 s | 85.1 s | (one in 90 s) | 0.8 s |

The Python server's memory peaked at 120 to 124 MB in every run.

Part 3: one live stream:

| CPU limit | Sleep when idle | Cores used per stream | Latency p50 | Latency p99 |
| :---- | :---- | :---- | :---- | :---- |
| 2 | 50 μs (default) | 0.160 | 0.06 ms | 0.13 ms |
| 2 | 500 μs | 0.054 | 0.30 ms | 0.66 ms |
| 2 | 2,000 μs | 0.022 | 0.89 ms | 2.1 ms |
| 2 | 5,000 μs (the demo) | 0.015 | 1.1 ms | 5.2 ms |
| 2 | 20,000 μs | 0.010 | 16 ms | 20 ms |
| 0.1 | 50 μs | 0.079 | 0.06 ms | 39 ms |
| 0.1 | 5,000 μs | 0.013 | 2.3 ms | 79 ms |
| 0.1 | 5,000 μs, three streams | 0.009 | 0.6 ms | 100 ms |

**Discussion**  
**What can be computed ahead should be.** All eight models on a new portfolio took 275 seconds at 0.1 CPU, longer than anyone will wait. Computed once while the image is built, the same result takes 3 milliseconds to serve at any CPU size, because it is a file. That decided the demo's design: the examples show everything, and a visitor's own portfolio runs the four models that finish in about 3 seconds.

**The limits do not make the server faster; they decide who waits.** Both versions answered at most about 15 new portfolios a minute, which is what a tenth of a core can do. The difference is what happens to the rest. Without limits the queue grew with the number of visitors: at 24, the median wait was 47 seconds and the longest 85, in a run of only 90 seconds, so a longer run would have been worse. With limits, nobody who was accepted waited more than 22 seconds, however many visitors came, and the others were told at once to try again.

**The cache protects the people who cost nothing.** Opening an example took 0.2 to 0.3 seconds under any load on the protected server. Without the cache it had to queue behind everyone's calculations: 7 seconds with 2 visitors, 28 with 8, and with 24 only one request finished in the whole run. For a demo this matters most, since the first thing a visitor sees is an example.

**Health checks stayed fast either way.** They took under a second at worst, because each connection has its own thread and the calculations run in a separate process. An overloaded server therefore still looks healthy to the host. That is right here, because restarting would not help, but it means the health check cannot be used to detect overload.

**The stream's cost was almost all in waking up.** At 1,000 ticks a second, updating the risk needs well under a thousandth of a core. The 50-microsecond sleep still cost 0.16 of a core, more than the whole server has. Sleeping 5 milliseconds cut that by a factor of 10 and added about a millisecond of median latency, invisible at five screen updates a second. Going to 20 milliseconds saved little more. At 0.1 CPU the 99th percentile was 40 to 100 milliseconds whatever the sleep: Docker enforces the limit by pausing the container until the next 100-millisecond period once its share is used up.

**Limitations.**
- **Host:** the limits are Docker's on my build machine. The real host has a different processor, shares it with others, and adds network time and a wake-up after 15 idle minutes.
- **Load:** one 90-second run per setting, from the same machine as the server. The differences between the two servers are large, but small differences between rows are noise.
- **Visitors:** simulated ones never give up and never repeat a portfolio, which is harsher than real use.
- **Prices:** measured with the history ending 13 November 2026. Since then the stored file grows by one row a trading day (about 250 a year on 5,500), which does not change these results.
- **One server:** the cache, the queue and the streams live in one process's memory. A second server would not share them; that is what a database and a job queue are for (Phase 26, Experiment 31).

**Conclusion**  
- **Precompute:** the full analysis went from 275 seconds to 3 milliseconds by running it at build time.
- **Refuse early:** a bounded queue kept accepted requests under 22 seconds at any load; an unbounded one had reached 85 seconds within a minute and a half.
- **Sleep longer:** a 5-millisecond idle sleep made a live stream ten times cheaper, which is what lets three run at once on the free plan.

**File Paths**  
/python_reference/experiments/hosted-demo/hosted_demo_experiment.py and csv with results (latency, load, idle) in /python_reference/experiments/hosted-demo/results/. The demo: /python_reference/qre/web/demo.py, /Dockerfile, /docker-compose.yml, /render.yaml, /deploy/smoke.py

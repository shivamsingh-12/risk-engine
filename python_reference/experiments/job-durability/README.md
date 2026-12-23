**Experiment 31 (Phase 26): Do Background Jobs Survive Workers That Crash?**

**Objective**  
Phase 26 adds accounts and runs long work (multi-year backtests, the full eight-model analysis) as background jobs. A job must not vanish when the process running it dies, must not produce two results, and must not be overwritten by a worker that was presumed dead. The design (`qre/web/jobs.py`) claims all three, using a database record per job, a Redis queue that carries job ids, leases renewed by heartbeats, and a fencing token per attempt. This experiment tests those claims by killing and freezing worker processes:
1. Under random kills, are jobs lost, run twice, or given two results?
2. How long does a job wait after its worker dies, and what sets that time?
3. When a frozen worker wakes up after its job was handed to another, does its stale result get written? What does fencing change?
4. When the server process dies with jobs queued, what does an in-memory queue lose compared with Redis?

**Methodology**  
Workers are separate Python processes, each running `Workers` from `qre/web/jobs.py` with one thread, against Postgres 16 (the job records) and Redis 8 (the queue), all on one 2-core machine. The job handler sleeps for the job's length in 0.1-second steps, reporting progress at each step, and writes a row to an execution log when it starts and ends. The store is wrapped so that every attempt to write a result is logged as accepted or refused. Each execution has its own id, so a stored result can be traced to the execution that wrote it. Leases are scaled down from production's 120 seconds so that a run takes minutes; the heartbeat is a quarter of the lease, and idle workers look for expired leases every second.

- *Part 1, kills under load.* 200 jobs of 0.3 to 1.2 seconds on three workers, lease 4 s. Once without kills; once with a random worker SIGKILLed every 1 to 3 seconds and replaced at once.
- *Part 2, recovery time.* One job longer than the lease, a second worker idle. The first worker is killed 1 to 1 + ⅔ lease seconds into the job. Measured: from the kill to the second worker starting the job. Leases 2, 4, 8 and 16 s, three runs each.
- *Part 3, a frozen worker.* A 6-second job, lease 2 s. The worker is frozen with SIGSTOP one second in (like a long pause or a swapped-out machine). A second worker takes the job over when the lease expires; then the first is resumed with SIGCONT. Five runs with fencing, five with it disabled, so that a result is written whatever the claim says.
- *Part 4, the server dies.* 20 jobs of 0.5 s are queued; the process holding the queue is killed after 3 seconds. In-memory queue: a new process started without reading the database, and one started the way the app does it (re-queueing every unfinished job from the database). Redis: two worker processes; one is killed, nothing is restarted.

**Results**

Part 1, 200 jobs, three workers:

| Run | Kills (mid-job) | Done | Lost | Jobs started again | Jobs computed twice | Results written twice | Time |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| no kills | 0 | 200 | 0 | 0 | 0 | 0 | 50.7 s |
| a kill every 1 to 3 s | 26 (24) | 200 | 0 | 20 (24 restarts) | 0 | 0 | 59.7 s |

Part 2, from the kill to the job restarting elsewhere (three runs each):

| Lease | Heartbeat | Waits | Median |
| :---- | :---- | :---- | :---- |
| 2 s | 0.5 s | 2.04, 2.11, 2.79 s | 2.1 s |
| 4 s | 1 s | 3.75, 3.87, 4.52 s | 3.9 s |
| 8 s | 2 s | 7.40, 8.12, 8.23 s | 8.1 s |
| 16 s | 4 s | 13.14, 14.22, 15.16 s | 14.2 s |

Part 3, a worker frozen past its lease and resumed (five runs each):

| Fencing | Frozen worker after waking | Result stored | Results written |
| :---- | :---- | :---- | :---- |
| on | stopped at its next progress report, 5 of 5 | the takeover's, 5 of 5 | 1 |
| off | finished its work, 5 of 5 | the frozen worker's stale one, 5 of 5 | 2 |

Part 4, 20 queued jobs, the process holding the queue killed after 3 s:

| Queue | Done before the crash | Done without a restart | Done after a restart | Lost |
| :---- | :---- | :---- | :---- | :---- |
| in memory, restarted, nothing re-queued | 5 | 5 | 5 | 15 |
| in memory, restarted, re-queued from the database (as built) | 5 | 5 | 20 (7.8 s after the restart) | 0 |
| Redis, a second worker running | 11 | 20 (5.0 s after the crash) | – | 0 |

**Discussion**  
**No job was lost, and none was finished twice.** Of 26 kills, 24 landed in the middle of a job. Each of those jobs came back when its lease ran out and ran again on another worker; some were killed again (24 restarts for 20 jobs). A killed execution never reached its end, so no work was completed twice and every job got exactly one result. The cost was time: each interrupted job was delayed by about one lease, and the batch took 18% longer. This is at-least-once execution with exactly-once results. It is safe only because the handlers compute and return without changing anything; a handler that sent an email would send it again.

**The lease is the recovery time.** The median wait was 0.9 to 1.05 leases after the worker died (single runs 0.8 to 1.4): the lease left when the kill happened (it had been renewed up to one heartbeat earlier), plus up to a second until an idle worker looked, which is why the 2-second lease has the largest spread relative to its length. That is the trade-off of the setting. With production's 120 seconds, a job interrupted by a crash or a deploy restarts after about two minutes. A shorter lease reacts faster, but a worker that is merely slow (a long GC pause, a CPU-starved container) is then more likely to be taken for dead, which costs a needless restart.

**Fencing is what makes a takeover safe.** Leases alone cannot tell a dead worker from a paused one. With fencing disabled, the frozen worker woke up, finished, and overwrote the newer result in all five runs; the job ended with the stale answer. With fencing, its next progress report found its token replaced and it stopped, and the takeover's result stood in all five. The check costs nothing extra: it is the `AND claim = ?` on the writes the worker makes anyway.

**An in-memory queue loses what it holds, unless the database can refill it.** Killing the process lost the 15 queued and running jobs when the new process did not look at the database. The app's restart re-queues every unfinished job, which brought all 20 back, but only after a restart. With Redis the queue lives outside the process, so the surviving worker finished everything 5 seconds after the crash with no restart. That is why the demo uses Redis when `REDIS_URL` is set, and why the in-memory queue is only the local default.

**Limitations**
- **Scale:** one machine, three workers, 200 short jobs, leases of seconds instead of 120 s. Part 2 shows the wait scales with the lease, so the conclusions should carry over, but the production timing is inferred, not measured.
- **Failures tested:** process kills and pauses. Not tested: Redis or Postgres themselves failing, a network partition between a worker and Redis, or clock differences between machines (lease times are wall-clock times written by the workers).
- **Counted attempts:** a kill counts as an attempt. A job killed several times and then failing for real can become "dead" after fewer real failures than `MAX_ATTEMPTS`.
- **Handlers:** the test handler sleeps; the real ones compute. What matters here is when a worker dies and reports, not what it computes.
- **Free hosting:** the free Redis plan limits commands per day, so the demo's workers block for 20 s per poll and look for expired leases every 30 s. That adds up to 30 s to the recovery time above.

**Conclusion**
- **Durable:** 26 kills, no lost job; a killed process's queue survives in Redis, and the in-memory queue is refilled from the database.
- **One result per job:** interrupted jobs ran again (24 restarts), but each got exactly one result.
- **Recovery time is the lease:** a median of 0.9 to 1.05 leases from crash to restart; about two minutes in production.
- **Fencing is required:** without it a paused worker overwrote the newer result every time; with it, never.

**File Paths**  
/python_reference/experiments/job-durability/job_durability_experiment.py and csv with results (part1_kills, part2_recovery, part3_zombie, part4_memory_vs_redis) in /python_reference/experiments/job-durability/results/. The code under test: /python_reference/qre/web/jobs.py, db.py, accounts.py, backend.py; tests in /python_reference/tests/test_backend.py and test_backend_http.py.

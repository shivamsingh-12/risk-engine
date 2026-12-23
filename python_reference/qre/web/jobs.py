"""Phase 26: long runs as jobs. A durable record in the database, a queue that carries job ids, and workers.

    store = JobStore(db)
    q = RedisQueue("redis://...")            # or MemoryQueue() locally
    workers = Workers(store, q, {"backtest": run_backtest}, threads=1)
    job, new = store.submit(user_id, "backtest", request)
    if new: q.push(job["id"])

Guarantees, and how (Experiment 31 kills workers to test them):
- A job is not lost when a worker dies. Taking a job from the queue gives the worker a lease (120 s, renewed every
  20 s while it works). Any worker's recover() puts jobs whose lease ran out back in the queue. With Redis the queue
  outlives the server; MemoryQueue does not, which is why the demo uses Redis.
- A job's result is written once. Each attempt claims the job with a new random token; progress and the result are
  only written while that token is still the job's claim, so a worker that was presumed dead and comes back cannot
  overwrite a newer attempt (fencing). Handlers must be safe to run twice: ours compute and return, they change nothing.
- The same request is one job: submit() keys jobs by a hash of kind + request per user, and returns the existing job.
- Failures retry with backoff (5 s, 20 s, 80 s); after MAX_ATTEMPTS the job is "dead" with its error, and the
  queue does not loop on it.
"""
import collections
import hashlib
import heapq
import json
import logging
import secrets
import threading
import time

from qre.web import db as dbm

MAX_ATTEMPTS = 3
LEASE_S = 120.0
HEARTBEAT_S = 20.0
MAX_ACTIVE_PER_USER = 3
log = logging.getLogger("qre.jobs")


class JobError(ValueError):
    """A request the user can fix."""


class Superseded(Exception):
    """This attempt lost its claim: another worker took the job over."""


def backoff(attempt):
    return 5.0 * 4 ** (attempt - 1)


def idem_key(kind, request):
    return hashlib.sha256(json.dumps([kind, request], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ durable record
class JobStore:
    FIELDS = "id, kind, request, status, attempts, progress, message, result, error, created_at, started_at, finished_at"

    def __init__(self, database):
        self.db = database

    def _out(self, row, with_result=True):
        if row is None:
            return None
        row = dict(row)
        row["request"] = json.loads(row["request"])
        row["result"] = json.loads(row["result"]) if (with_result and row.get("result")) else None
        return row

    def submit(self, user_id, kind, request):
        """(job, created). An identical request returns the existing job; a dead one starts again."""
        key = idem_key(kind, request)
        t = dbm.now()
        with self.db.transaction() as tx:
            old = tx.one(f"SELECT {self.FIELDS} FROM jobs WHERE user_id = ? AND idem_key = ?", (user_id, key))
            if old and old["status"] != "dead":
                return self._out(old), False
            active = tx.one("SELECT COUNT(*) AS n FROM jobs WHERE user_id = ? AND status IN ('queued', 'running', 'failed')",
                            (user_id,))["n"]
            if active >= MAX_ACTIVE_PER_USER:
                raise JobError(f"you have {active} jobs waiting or running; wait for one to finish")
            if old:
                tx.execute("UPDATE jobs SET status = 'queued', attempts = 0, claim = NULL, progress = 0, message = NULL, "
                           "result = NULL, error = NULL, started_at = NULL, finished_at = NULL, updated_at = ? WHERE id = ?",
                           (t, old["id"]))
                jid = old["id"]
            else:
                jid = dbm.new_id()
                tx.execute("INSERT INTO jobs (id, user_id, kind, request, idem_key, status, created_at, updated_at) "
                           "VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)", (jid, user_id, kind, json.dumps(request), key, t, t))
            return self._out(tx.one(f"SELECT {self.FIELDS} FROM jobs WHERE id = ?", (jid,))), True

    def claim(self, job_id):
        """Start an attempt: (job, claim token), or None if the job is finished (a late duplicate delivery)."""
        token = secrets.token_hex(8)
        t = dbm.now()
        with self.db.transaction() as tx:
            n = tx.execute("UPDATE jobs SET status = 'running', attempts = attempts + 1, claim = ?, progress = 0, "
                           "message = NULL, started_at = ?, updated_at = ? WHERE id = ? AND status IN ('queued', 'failed', 'running')",
                           (token, t, t, job_id))
            if not n:
                return None
            row = tx.one("SELECT id, kind, request, attempts FROM jobs WHERE id = ?", (job_id,))
        row["request"] = json.loads(row["request"])
        return row, token

    def progress(self, job_id, token, fraction, message=None):
        n = self.db.execute("UPDATE jobs SET progress = ?, message = ?, updated_at = ? WHERE id = ? AND claim = ?",
                            (min(max(float(fraction), 0.0), 1.0), message, dbm.now(), job_id, token))
        if not n:
            raise Superseded(job_id)

    def finish(self, job_id, token, result):
        t = dbm.now()
        return self.db.execute("UPDATE jobs SET status = 'done', progress = 1, result = ?, error = NULL, finished_at = ?, "
                               "updated_at = ? WHERE id = ? AND claim = ? AND status = 'running'",
                               (json.dumps(result, separators=(",", ":")), t, t, job_id, token)) == 1

    def fail(self, job_id, token, error, final):
        t = dbm.now()
        return self.db.execute("UPDATE jobs SET status = ?, error = ?, finished_at = ?, updated_at = ? "
                               "WHERE id = ? AND claim = ? AND status = 'running'",
                               ("dead" if final else "failed", str(error)[:500], t if final else None, t, job_id, token)) == 1

    def get(self, job_id, user_id):
        return self._out(self.db.one(f"SELECT {self.FIELDS} FROM jobs WHERE id = ? AND user_id = ?", (job_id, user_id)))

    def list(self, user_id, limit=50):
        rows = self.db.all(f"SELECT {self.FIELDS} FROM jobs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user_id, limit))
        return [self._out(r, with_result=False) for r in rows]

    def unfinished(self):
        """Ids of jobs not done or dead: what a fresh in-memory queue must hold after a restart."""
        return [r["id"] for r in self.db.all("SELECT id FROM jobs WHERE status IN ('queued', 'running', 'failed') ORDER BY created_at")]


# ------------------------------------------------------------------------------------------------ queues
Delivery = collections.namedtuple("Delivery", "job_id receipt")


class MemoryQueue:
    """Same semantics as RedisQueue inside one process; it is lost when the process ends (Experiment 31)."""

    def __init__(self, lease_s=LEASE_S):
        self.lease_s = lease_s
        self.ready = collections.deque()
        self.leases = {}                                   # receipt -> (job_id, deadline)
        self.delayed = []                                  # heap of (due, job_id)
        self.cv = threading.Condition()

    def push(self, job_id, delay=0.0):
        with self.cv:
            if delay > 0:
                heapq.heappush(self.delayed, (time.monotonic() + delay, job_id))
            else:
                self.ready.appendleft(job_id)
            self.cv.notify()

    def pop(self, timeout=1.0):
        end = time.monotonic() + timeout
        with self.cv:
            while True:
                self._due()
                if self.ready:
                    jid = self.ready.pop()
                    receipt = secrets.token_hex(6)
                    self.leases[receipt] = (jid, time.monotonic() + self.lease_s)
                    return Delivery(jid, receipt)
                left = end - time.monotonic()
                if left <= 0:
                    return None
                wake = min([left] + [d - time.monotonic() for d, _ in self.delayed[:1]])
                self.cv.wait(max(wake, 0.01))

    def _due(self):
        now = time.monotonic()
        while self.delayed and self.delayed[0][0] <= now:
            self.ready.appendleft(heapq.heappop(self.delayed)[1])

    def ack(self, d):
        with self.cv:
            self.leases.pop(d.receipt, None)

    def extend(self, d, seconds=None):
        with self.cv:
            if d.receipt in self.leases:
                self.leases[d.receipt] = (d.job_id, time.monotonic() + (seconds or self.lease_s))

    def recover(self):
        now = time.monotonic()
        with self.cv:
            expired = [r for r, (_, dl) in self.leases.items() if dl <= now]
            for r in expired:
                self.ready.appendleft(self.leases.pop(r)[0])
            self._due()
            if expired:
                self.cv.notify_all()
        return len(expired)

    def depth(self):
        with self.cv:
            return {"ready": len(self.ready), "leased": len(self.leases), "delayed": len(self.delayed)}


_RECOVER = """
local now = tonumber(ARGV[1])
local moved = 0
for _, id in ipairs(redis.call('LRANGE', KEYS[2], 0, -1)) do
  if not redis.call('ZSCORE', KEYS[3], id) then
    redis.call('ZADD', KEYS[3], now + tonumber(ARGV[2]), id)
  end
end
for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', now)) do
  redis.call('LREM', KEYS[2], 1, id)
  redis.call('ZREM', KEYS[3], id)
  redis.call('LPUSH', KEYS[1], id)
  moved = moved + 1
end
for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[4], '-inf', now)) do
  redis.call('ZREM', KEYS[4], id)
  redis.call('LPUSH', KEYS[1], id)
end
return moved
"""


class RedisQueue:
    """A reliable queue on Redis lists: BLMOVE ready -> processing, a lease per job in a sorted set, and a Lua script
    that returns expired leases and due retries to `ready` atomically. A job popped just before its worker died
    without a lease gets one from recover(), so it is also returned after LEASE_S."""

    def __init__(self, url, prefix="qre:jobs", lease_s=LEASE_S, client=None):
        import redis
        self.r = client or redis.Redis.from_url(url, socket_timeout=60, socket_connect_timeout=10, health_check_interval=30)
        self.k = {n: f"{prefix}:{n}" for n in ("ready", "processing", "leases", "delayed")}
        self.lease_s = lease_s
        self._recover = self.r.register_script(_RECOVER)

    def push(self, job_id, delay=0.0):
        if delay > 0:
            self.r.zadd(self.k["delayed"], {job_id: time.time() + delay})
        else:
            self.r.lpush(self.k["ready"], job_id)

    def pop(self, timeout=1.0):
        jid = self.r.blmove(self.k["ready"], self.k["processing"], max(timeout, 0.01), "RIGHT", "LEFT")
        if jid is None:
            return None
        jid = jid.decode() if isinstance(jid, bytes) else jid
        self.r.zadd(self.k["leases"], {jid: time.time() + self.lease_s})
        return Delivery(jid, jid)

    def ack(self, d):
        p = self.r.pipeline()
        p.lrem(self.k["processing"], 1, d.job_id)
        p.zrem(self.k["leases"], d.job_id)
        p.execute()

    def extend(self, d, seconds=None):
        self.r.zadd(self.k["leases"], {d.job_id: time.time() + (seconds or self.lease_s)}, xx=True)

    def recover(self):
        return int(self._recover(keys=[self.k["ready"], self.k["processing"], self.k["leases"], self.k["delayed"]],
                                 args=[time.time(), self.lease_s]))

    def depth(self):
        p = self.r.pipeline()
        p.llen(self.k["ready"]); p.llen(self.k["processing"]); p.zcard(self.k["delayed"])
        ready, leased, delayed = p.execute()
        return {"ready": ready, "leased": leased, "delayed": delayed}


# ------------------------------------------------------------------------------------------------ workers
class Workers:
    """Threads that take jobs from the queue and run their handler. handlers: {kind: fn(request, progress) -> result},
    where progress(fraction, message=None) records progress and raises Superseded if the job was taken over."""

    def __init__(self, store, q, handlers, threads=1, pop_timeout=20.0, recover_every=30.0, heartbeat_s=HEARTBEAT_S,
                 max_attempts=MAX_ATTEMPTS, backoff=backoff):
        self.store, self.q, self.handlers = store, q, handlers
        self.n, self.pop_timeout, self.recover_every, self.heartbeat_s = threads, pop_timeout, recover_every, heartbeat_s
        self.max_attempts, self.backoff = max_attempts, backoff
        self.stop_event = threading.Event()
        self.threads = []
        self._last_recover = 0.0
        self._recover_lock = threading.Lock()

    def start(self):
        for i in range(self.n):
            t = threading.Thread(target=self._loop, name=f"qre-worker-{i}", daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def stop(self, wait=5.0):
        self.stop_event.set()
        for t in self.threads:
            t.join(wait)

    def _maybe_recover(self):
        with self._recover_lock:
            if time.monotonic() - self._last_recover < self.recover_every:
                return
            self._last_recover = time.monotonic()
        try:
            n = self.q.recover()
            if n:
                log.warning("returned %d job(s) with expired leases to the queue", n)
        except Exception:                                   # a Redis hiccup must not kill the worker
            log.exception("recover failed")

    def _loop(self):
        while not self.stop_event.is_set():
            self._maybe_recover()
            try:
                d = self.q.pop(self.pop_timeout)
            except Exception:
                log.exception("queue pop failed")
                self.stop_event.wait(5.0)
                continue
            if d is not None:
                self.run_one(d)

    def run_one(self, d):
        claimed = self.store.claim(d.job_id)
        if claimed is None:                                 # already finished: a duplicate delivery
            self.q.ack(d)
            return "skipped"
        job, token = claimed
        beat = threading.Event()

        def heartbeat():
            while not beat.wait(self.heartbeat_s):
                try:
                    self.q.extend(d)
                except Exception:
                    log.exception("lease renewal failed")
        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        last = [0.0]

        def progress(fraction, message=None):
            if fraction < 1 and time.monotonic() - last[0] < 0.5:
                return                                      # at most two writes a second
            last[0] = time.monotonic()
            self.store.progress(d.job_id, token, fraction, message)

        try:
            handler = self.handlers.get(job["kind"])
            if handler is None:
                raise JobError(f"no handler for jobs of kind {job['kind']!r}")
            result = handler(job["request"], progress)
            self.store.finish(d.job_id, token, result)
            outcome = "done"
        except Superseded:
            outcome = "superseded"
        except Exception as e:
            final = job["attempts"] >= self.max_attempts or isinstance(e, JobError)
            if self.store.fail(d.job_id, token, f"{type(e).__name__}: {e}" if not isinstance(e, JobError) else str(e), final) and not final:
                self.q.push(d.job_id, delay=self.backoff(job["attempts"]))
            outcome = "dead" if final else "retry"
        finally:
            beat.set()
        self.q.ack(d)
        return outcome

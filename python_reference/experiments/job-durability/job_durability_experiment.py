"""Experiment 31 (Phase 26): do background jobs survive workers that crash?

Workers are separate processes running qre.web.jobs.Workers on Postgres (the job records) and Redis (the queue).
The experiment kills them with SIGKILL, freezes them with SIGSTOP, and counts what happens to the jobs.

    python experiments/job-durability/job_durability_experiment.py \
        --database postgresql://qre:qre@127.0.0.1:5432/qre --redis redis://127.0.0.1:6379/7

It creates and drops its own database (qre_exp31) next to the one given, and uses its own Redis key prefix.
Parts: 1 random kills under load; 2 recovery time against lease length; 3 a frozen worker that comes back, with
fencing on and off; 4 the in-memory queue against Redis when the server process dies. Results go to results/.
"""
import argparse
import csv
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from qre.web import db as dbm          # noqa: E402
from qre.web import jobs as jb         # noqa: E402

EXEC_LOG = """CREATE TABLE IF NOT EXISTS exec_log (job_id TEXT, pid INTEGER, event TEXT, t DOUBLE PRECISION, note TEXT)"""


# ------------------------------------------------------------------------------------------------ the worker process
class LoggedStore(jb.JobStore):
    """The real store, plus a log line for every attempt to write a result and whether it was accepted."""

    def __init__(self, database, fence=True):
        super().__init__(database)
        self.fence = fence

    def finish(self, job_id, token, result):
        if self.fence:
            ok = super().finish(job_id, token, result)
        else:                                  # ablation: write the result whatever the claim says
            t = dbm.now()
            ok = self.db.execute("UPDATE jobs SET status = 'done', progress = 1, result = ?, finished_at = ?, updated_at = ? WHERE id = ?",
                                 (json.dumps(result), t, t, job_id)) == 1
        log(self.db, job_id, "finish_ok" if ok else "finish_refused", result.get("run"))
        return ok

    def progress(self, job_id, token, fraction, message=None):
        if self.fence:
            return super().progress(job_id, token, fraction, message)


def log(db, job_id, event, note=None):
    db.execute("INSERT INTO exec_log (job_id, pid, event, t, note) VALUES (?, ?, ?, ?, ?)", (job_id, os.getpid(), event, time.time(), note))


def worker_main(a):
    db = dbm.Database.connect(a.database)
    store = LoggedStore(db, fence=not a.no_fence)
    q = jb.RedisQueue(a.redis, prefix=a.prefix, lease_s=a.lease)

    def work(req, progress):
        run = uuid.uuid4().hex[:8]                # one id per execution, so a result can be traced to who wrote it
        log(db, req["id"], "start", run)
        steps = max(1, int(req["seconds"] / 0.1))
        for i in range(steps):
            time.sleep(req["seconds"] / steps)
            progress((i + 1) / steps * 0.999)
        log(db, req["id"], "end", run)
        return {"run": run, "pid": os.getpid()}

    w = jb.Workers(store, q, {"work": work}, threads=1, pop_timeout=0.2, recover_every=a.recover, heartbeat_s=a.lease / 4)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print("ready", flush=True)
    w.start()
    while True:
        time.sleep(1)


# ------------------------------------------------------------------------------------------------ the experiment
class Lab:
    def __init__(self, a):
        self.a = a
        base = a.database.rsplit("/", 1)[0]
        import psycopg
        with psycopg.connect(a.database, autocommit=True) as admin:      # CREATE DATABASE cannot run in a transaction
            admin.execute("DROP DATABASE IF EXISTS qre_exp31 WITH (FORCE)")
            admin.execute("CREATE DATABASE qre_exp31")
        self.url = base + "/qre_exp31"
        self.db = dbm.Database.connect(self.url)
        self.db.migrate()
        self.db.execute(EXEC_LOG)
        self.store = jb.JobStore(self.db)
        self.procs = []
        import redis
        self.r = redis.Redis.from_url(a.redis)

    def reset(self, tag):
        self.stop_all()
        self.db.execute("DELETE FROM exec_log")
        self.db.execute("DELETE FROM jobs")
        self.db.execute("DELETE FROM users")
        self.prefix = f"exp31:{tag}:{uuid.uuid4().hex[:6]}"
        self.q = None

    def queue(self, lease):
        self.q = jb.RedisQueue(self.a.redis, prefix=self.prefix, lease_s=lease)
        return self.q

    def submit(self, n, seconds):
        ids = []
        for i in range(n):
            uid = dbm.new_id()
            self.db.execute("INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)", (uid, "u" + uid[:12], "x", dbm.now()))
            job, _ = self.store.submit(uid, "work", {"i": i, "seconds": seconds(i) if callable(seconds) else seconds})
            # the handler needs its own id to log against; it is fixed once the job exists
            req = {"i": i, "seconds": job["request"]["seconds"], "id": job["id"]}
            self.db.execute("UPDATE jobs SET request = ? WHERE id = ?", (json.dumps(req), job["id"]))
            ids.append(job["id"])
        for j in ids:
            self.q.push(j)
        return ids

    def spawn(self, lease, recover, fence=True):
        cmd = [sys.executable, os.path.abspath(__file__), "worker", "--database", self.url, "--redis", self.a.redis,
               "--prefix", self.prefix, "--lease", str(lease), "--recover", str(recover)] + ([] if fence else ["--no-fence"])
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        assert p.stdout.readline().strip() == "ready"
        self.procs.append(p)
        return p

    def kill(self, p):
        p.send_signal(signal.SIGKILL)
        p.wait()
        self.procs.remove(p)

    def stop_all(self):
        for p in list(self.procs):
            p.send_signal(signal.SIGCONT)
            p.kill()
            p.wait()
        self.procs = []

    def counts(self, ids):
        rows = self.db.all("SELECT id, status FROM jobs")
        st = {r["id"]: r["status"] for r in rows}
        return sum(st.get(i) == "done" for i in ids), st

    def events(self):
        return self.db.all("SELECT job_id, pid, event, t, note FROM exec_log ORDER BY t")

    def wait_done(self, ids, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if self.counts(ids)[0] == len(ids):
                return True
            time.sleep(0.2)
        return False


def part1(lab, out):
    """Random kills under load: are jobs lost, run twice, or written twice?"""
    rows = []
    for chaos in (False, True):
        lab.reset("p1")
        lease, recover = 4.0, 1.0
        lab.queue(lease)
        rng = random.Random(31)
        ids = lab.submit(200, lambda i: round(rng.uniform(0.3, 1.2), 2))
        t0 = time.time()
        for _ in range(3):
            lab.spawn(lease, recover)
        kills = kills_busy = 0
        nxt = t0 + rng.uniform(1, 3)
        while time.time() - t0 < 300:
            done, _ = lab.counts(ids)
            if done == len(ids):
                break
            if chaos and time.time() >= nxt:
                victim = rng.choice(lab.procs)
                busy = lab.db.one("SELECT COUNT(*) AS n FROM exec_log s WHERE s.pid = ? AND s.event = 'start' AND NOT EXISTS "
                                  "(SELECT 1 FROM exec_log e WHERE e.note = s.note AND e.event IN ('finish_ok', 'finish_refused'))", (victim.pid,))["n"]
                lab.kill(victim)
                kills += 1
                kills_busy += busy > 0
                lab.spawn(lease, recover)
                nxt = time.time() + rng.uniform(1, 3)
            time.sleep(0.05)
        elapsed = time.time() - t0
        done, st = lab.counts(ids)
        ev = lab.events()
        starts = collections_count(ev, "start")
        ends = collections_count(ev, "end")
        accepted = collections_count(ev, "finish_ok")
        refused = sum(1 for e in ev if e["event"] == "finish_refused")
        stored = {r["id"]: json.loads(r["result"])["run"] for r in lab.db.all("SELECT id, result FROM jobs WHERE status = 'done'")}
        ok_runs = {e["job_id"]: e["note"] for e in ev if e["event"] == "finish_ok"}
        rows.append({
            "chaos": chaos, "jobs": len(ids), "done": done, "lost": len(ids) - done, "dead": sum(v == "dead" for v in st.values()),
            "kills": kills, "kills_mid_job": kills_busy, "seconds": round(elapsed, 1),
            "jobs_started_more_than_once": sum(v > 1 for v in starts.values()), "extra_starts": sum(v - 1 for v in starts.values()),
            "jobs_computed_more_than_once": sum(v > 1 for v in ends.values()),
            "results_accepted_more_than_once": sum(v > 1 for v in accepted.values()), "stale_results_refused": refused,
            "stored_result_not_the_accepted_one": sum(stored[j] != ok_runs.get(j) for j in stored)})
        print("part 1", rows[-1], flush=True)
    write(out, "part1_kills.csv", rows)
    return rows


def collections_count(ev, event):
    c = {}
    for e in ev:
        if e["event"] == event:
            c[e["job_id"]] = c.get(e["job_id"], 0) + 1
    return c


def part2(lab, out):
    """How long a job waits after its worker dies, against the lease length."""
    rows = []
    for lease in (2.0, 4.0, 8.0, 16.0):
        for rep in range(3):
            lab.reset("p2")
            recover = 1.0
            lab.queue(lease)
            ids = lab.submit(1, lease + 4)
            a = lab.spawn(lease, recover)
            while not any(e["event"] == "start" for e in lab.events()):
                time.sleep(0.05)
            b = lab.spawn(lease, recover)            # an idle worker, ready to take over
            time.sleep(1.0 + rep * lease / 3)        # die at different points of the lease
            t_kill = time.time()
            lab.kill(a)
            while sum(e["event"] == "start" for e in lab.events()) < 2:
                time.sleep(0.05)
            t_take = [e["t"] for e in lab.events() if e["event"] == "start"][1]
            lab.wait_done(ids, lease * 3 + 20)
            rows.append({"lease_s": lease, "heartbeat_s": lease / 4, "recover_every_s": recover, "rep": rep,
                         "wait_after_kill_s": round(t_take - t_kill, 2), "done": lab.counts(ids)[0]})
            print("part 2", rows[-1], flush=True)
    write(out, "part2_recovery.csv", rows)
    return rows


def part3(lab, out):
    """A worker freezes (SIGSTOP: a long GC pause, a swapped-out VM) past its lease and then wakes up."""
    rows = []
    for fence in (True, False):
        for rep in range(5):
            lab.reset("p3")
            lease, recover, job_s = 2.0, 0.5, 6.0
            lab.queue(lease)
            ids = lab.submit(1, job_s)
            a = lab.spawn(lease, recover, fence)
            while not any(e["event"] == "start" for e in lab.events()):
                time.sleep(0.05)
            time.sleep(1.0)
            a.send_signal(signal.SIGSTOP)
            b = lab.spawn(lease, recover, fence)
            while sum(e["event"] == "start" for e in lab.events()) < 2:
                time.sleep(0.05)
            time.sleep(1.5 + 0.3 * rep)
            a.send_signal(signal.SIGCONT)            # a wakes up, unaware it lost the job
            time.sleep(job_s + 3)
            ev = lab.events()
            stored = json.loads(lab.db.one("SELECT result FROM jobs WHERE id = ?", (ids[0],))["result"] or "{}").get("pid")
            a_ev = [e["event"] for e in ev if e["pid"] == a.pid]
            rows.append({"fencing": fence, "rep": rep, "frozen_worker_finished_its_work": "end" in a_ev,
                         "frozen_worker_result": "accepted" if "finish_ok" in a_ev else "refused" if "finish_refused" in a_ev else "stopped early",
                         "stored_result_from": "frozen (stale)" if stored == a.pid else "takeover" if stored == b.pid else str(stored),
                         "results_written": sum(e["event"] == "finish_ok" for e in ev)})
            print("part 3", rows[-1], flush=True)
    write(out, "part3_zombie.csv", rows)
    return rows


MEMORY_CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from qre.web import db as dbm, jobs as jb
db = dbm.Database.connect(sys.argv[2]); store = jb.JobStore(db)
q = jb.MemoryQueue(lease_s=4.0)
if sys.argv[3] == "repush":
    for j in store.unfinished():
        q.push(j)
def work(req, progress):
    time.sleep(req["seconds"]); return {"pid": os.getpid()}
w = jb.Workers(store, q, {"work": work}, threads=1, pop_timeout=0.2, recover_every=1.0, heartbeat_s=1.0).start()
if sys.argv[3] == "submit":
    for line in sys.stdin:
        if not line.strip(): break
        q.push(line.strip())
print("ready", flush=True)
while True: time.sleep(1)
"""


def part4(lab, out):
    """The server process dies with jobs queued: an in-memory queue against Redis."""
    rows = []
    n, sec = 20, 0.5
    pyroot = os.path.abspath(os.path.join(HERE, "..", ".."))
    for setup in ("memory, restarted, no re-queue", "memory, restarted, re-queue from database (as built)", "redis, another worker running"):
        lab.reset("p4")
        lab.queue(4.0)
        if setup.startswith("memory"):
            ids = []
            for i in range(n):                       # records only: this process's queue is not the child's
                uid = dbm.new_id()
                lab.db.execute("INSERT INTO users (id, username, password_hash, created_at) VALUES (?, ?, ?, ?)", (uid, "u" + uid[:12], "x", dbm.now()))
                ids.append(lab.store.submit(uid, "work", {"i": i, "seconds": sec})[0]["id"])
            p = subprocess.Popen([sys.executable, "-c", MEMORY_CHILD, pyroot, lab.url, "submit"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            p.stdin.write("\n".join(ids) + "\n\n"); p.stdin.flush()
            assert p.stdout.readline().strip() == "ready"
            time.sleep(3.0)
            p.kill(); p.wait()
            before = lab.counts(ids)[0]
            t_restart = time.time()
            q = subprocess.Popen([sys.executable, "-c", MEMORY_CHILD, pyroot, lab.url, "repush" if "re-queue from" in setup else "plain"], stdout=subprocess.PIPE, text=True)
            assert q.stdout.readline().strip() == "ready"
            finished = lab.wait_done(ids, n * sec + 15)
            after = lab.counts(ids)[0]
            q.kill(); q.wait()
            rows.append({"setup": setup, "jobs": n, "done_before_crash": before, "done_without_restart": before,
                         "done_after_restart": after, "lost": n - after, "seconds_to_all_done_after_restart": round(time.time() - t_restart, 1) if finished else None})
        else:
            ids = lab.submit(n, sec)
            a = lab.spawn(4.0, 1.0)
            b = lab.spawn(4.0, 1.0)
            time.sleep(3.0)
            lab.kill(a)                              # the server's worker dies; b keeps going, nothing restarts
            before = lab.counts(ids)[0]
            t = time.time()
            finished = lab.wait_done(ids, n * sec + 20)
            after = lab.counts(ids)[0]
            rows.append({"setup": setup, "jobs": n, "done_before_crash": before, "done_without_restart": after,
                         "done_after_restart": after, "lost": n - after, "seconds_to_all_done_after_restart": round(time.time() - t, 1) if finished else None})
        print("part 4", rows[-1], flush=True)
    write(out, "part4_memory_vs_redis.csv", rows)
    return rows


def write(out, name, rows):
    with open(os.path.join(out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="run")
    ap.add_argument("--database", default="postgresql://qre:qre@127.0.0.1:5432/qre")
    ap.add_argument("--redis", default="redis://127.0.0.1:6379/7")
    ap.add_argument("--prefix")
    ap.add_argument("--lease", type=float, default=4.0)
    ap.add_argument("--recover", type=float, default=1.0)
    ap.add_argument("--no-fence", action="store_true")
    ap.add_argument("--parts", default="1234")
    a = ap.parse_args()
    if a.mode == "worker":
        return worker_main(a)
    out = os.path.join(HERE, "results")
    os.makedirs(out, exist_ok=True)
    lab = Lab(a)
    try:
        res = {}
        for k, fn in (("1", part1), ("2", part2), ("3", part3), ("4", part4)):
            if k in a.parts:
                res[k] = fn(lab, out)
        if "2" in res:
            by = {}
            for r in res["2"]:
                by.setdefault(r["lease_s"], []).append(r["wait_after_kill_s"])
            print("part 2 medians", {k: statistics.median(v) for k, v in by.items()})
    finally:
        lab.stop_all()


if __name__ == "__main__":
    main()

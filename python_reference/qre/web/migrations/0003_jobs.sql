-- Phase 26: long runs as jobs. This table is the durable record and the user's run history; the queue (Redis or
-- in-memory) only carries job ids to workers.
CREATE TABLE jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    request TEXT NOT NULL,              -- JSON
    idem_key TEXT NOT NULL,             -- SHA-256 of kind + canonical request: the same request is one job
    status TEXT NOT NULL,               -- queued, running, done, failed (will retry), dead (gave up)
    attempts INTEGER NOT NULL DEFAULT 0,
    claim TEXT,                         -- random token of the attempt that may write the result (fencing)
    progress DOUBLE PRECISION NOT NULL DEFAULT 0,
    message TEXT,
    result TEXT,                        -- JSON
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, idem_key)
);
CREATE INDEX jobs_user_created ON jobs (user_id, created_at);

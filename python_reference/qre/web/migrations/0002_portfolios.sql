-- Phase 26: saved portfolios, one name per user.
CREATE TABLE portfolios (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    holdings TEXT NOT NULL,             -- JSON: [{"ticker", "weight"}]
    source TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, name)
);

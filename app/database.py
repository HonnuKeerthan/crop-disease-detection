"""SQLite connection helpers and table definitions."""
import sqlite3

from flask import current_app, g

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS diseases (
    class_key    TEXT PRIMARY KEY,
    crop         TEXT NOT NULL,
    disease_name TEXT NOT NULL,
    is_healthy   INTEGER NOT NULL,
    symptoms     TEXT NOT NULL,   -- JSON list
    causes       TEXT NOT NULL,
    treatment    TEXT NOT NULL,   -- JSON list
    prevention   TEXT NOT NULL    -- JSON list
);

CREATE TABLE IF NOT EXISTS predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_filename    TEXT NOT NULL,
    class_key         TEXT NOT NULL,
    predicted_disease TEXT NOT NULL,
    crop              TEXT NOT NULL,
    is_healthy        INTEGER NOT NULL,
    confidence        REAL NOT NULL,
    top_predictions   TEXT NOT NULL,   -- JSON list of {crop, disease, confidence}
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at DESC);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_app(app):
    app.teardown_appcontext(close_db)
    with app.app_context():
        get_db().executescript(SCHEMA)
        from .disease_info import seed_diseases
        seed_diseases()

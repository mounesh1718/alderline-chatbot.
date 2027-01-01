"""Fictional refund records for the local tool-calling demo."""

import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "demo_refunds.sqlite3"
SEED = [
    ("R102", "issued", "UPI", "2026-11-28T10:00:00+05:30", "2026-11-29T12:30:00+05:30"),
    ("R103", "pending inspection", None, "2026-11-30T09:00:00+05:30", None),
    ("R104", "approved, payment pending", "card", "2026-11-29T14:00:00+05:30", None),
]


def seed(path=DB_PATH):
    with closing(sqlite3.connect(path, timeout=5)) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS refunds (
            return_id TEXT PRIMARY KEY, status TEXT NOT NULL, payment_method TEXT,
            created_at TEXT, issued_at TEXT)""")
        connection.executemany("INSERT OR IGNORE INTO refunds VALUES (?, ?, ?, ?, ?)", SEED)
        connection.commit()


def lookup(return_id, path=DB_PATH):
    try:
        # Read-only mode avoids creating a database if the seed is missing.
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT return_id, status, payment_method, created_at, issued_at FROM refunds WHERE return_id = ?", (return_id,)).fetchone()
        return {"status": "found", "demo": True, "record": dict(row)} if row else {"status": "not_found", "demo": True}
    except sqlite3.Error:
        return {"status": "error", "message": "The demo refund lookup is unavailable."}


if __name__ == "__main__":
    seed()
    print(f"Demo records initialized in {DB_PATH}; existing records were preserved.")

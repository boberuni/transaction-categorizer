"""SQLite cache of answers, so rerunning the same file costs nothing.

Key: (transaction hash, model, prompt version). Changing the model or the prompt
version therefore never reuses an old answer.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from categorizer.config import CATEGORIES


class Cache:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":  # ":memory:" is a throwaway database for tests
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS answers (
                txn_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                category TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (txn_hash, model, prompt_version)
            )"""
        )
        self.conn.commit()

    def get(self, hashes: list[str], model: str, prompt_version: str) -> dict[str, str]:
        """Cached {hash: category} for the hashes we have."""
        rows = self.conn.execute(
            "SELECT txn_hash, category FROM answers WHERE model = ? AND prompt_version = ?",
            (model, prompt_version),
        ).fetchall()
        wanted = set(hashes)
        # Skip categories no longer in the list (in case someone edited CATEGORIES).
        return {h: c for h, c in rows if h in wanted and c in CATEGORIES}

    def put(self, answers: dict[str, str], model: str, prompt_version: str) -> None:
        """Save {hash: category}. All rows are written in one transaction:
        either all are saved or none are, so the cache is never half-written."""
        bad = {c for c in answers.values() if c not in CATEGORIES}
        if bad:
            raise ValueError(f"Refusing to cache unknown categories: {sorted(bad)}")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.conn:  # commits at the end, or rolls back if anything fails
            self.conn.executemany(
                "INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?)",
                [(h, model, prompt_version, c, now) for h, c in answers.items()],
            )

    def close(self) -> None:
        self.conn.close()

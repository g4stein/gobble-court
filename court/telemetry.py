"""SQLite telemetry for the HUD: tool calls, budget usage, and cases."""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, TypedDict

from court import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    connector TEXT NOT NULL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER,
    latency_ms REAL NOT NULL,
    success INTEGER NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_tool_calls_connector ON tool_calls(connector);

CREATE TABLE IF NOT EXISTS budget_usage (
    day TEXT NOT NULL,
    bucket TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    updated_ts REAL NOT NULL,
    PRIMARY KEY (day, bucket)
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    created_ts REAL NOT NULL,
    defendant TEXT NOT NULL,
    verdict TEXT,
    charges_total INTEGER NOT NULL DEFAULT 0,
    charges_with_evidence INTEGER NOT NULL DEFAULT 0,
    schema_valid INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    archive_pdf_path TEXT,
    archive_md_path TEXT
);
"""

# Budget bucket -> daily cap.
BUCKET_LIMITS: dict[str, int] = {
    "openrouter": config.OPENROUTER_DAILY_MAX,
    "apify": config.APIFY_RUNS_MAX,
    "pinecone": config.PINECONE_RERANKS_MAX,
    "pinecone_rerank": config.PINECONE_RERANKS_MAX,
}


class BudgetExceededError(RuntimeError):
    def __init__(self, bucket: str, used: int, limit: int) -> None:
        super().__init__(f"Budget bucket {bucket!r} exhausted: {used}/{limit} used today (UTC)")
        self.bucket = bucket
        self.used = used
        self.limit = limit


class ConnectorStats(TypedDict):
    calls: int
    avg_latency_ms: float
    success_pct: float


class BudgetStatus(TypedDict):
    used: int
    limit: int
    remaining: int


class HudSnapshot(TypedDict):
    connectors: dict[str, ConnectorStats]
    evidence_coverage_pct: float
    schema_valid_pct: float
    cases_total: int
    budgets: dict[str, BudgetStatus]
    budget_day_utc: str
    total_cost_usd: float


_db_path: Path = config.HUD_DB_PATH
_initialized: set[Path] = set()


def set_db_path(path: Path) -> None:
    """Override the database location (used by tests)."""
    global _db_path
    _db_path = path


def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _connect() -> sqlite3.Connection:
    _db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_db_path, timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 10000")
    if _db_path not in _initialized:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(_SCHEMA)
        _initialized.add(_db_path)
    return conn


@contextmanager
def _immediate() -> Iterator[sqlite3.Connection]:
    """Transaction that takes the write lock up front (atomic check+increment)."""
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")
    finally:
        conn.close()


def init_db() -> None:
    _connect().close()


def reserve_budget(bucket: str, limit: int | None = None) -> int:
    """Atomically check and increment today's counter. Returns the new count.

    Must be called BEFORE the network call. Raises BudgetExceededError if the
    reservation would exceed ``limit``.
    """
    cap = limit if limit is not None else BUCKET_LIMITS.get(bucket)
    if cap is None:
        raise ValueError(f"No limit given and no default cap for bucket {bucket!r}")
    day = utc_day()
    with _immediate() as conn:
        row = conn.execute(
            "SELECT used FROM budget_usage WHERE day = ? AND bucket = ?", (day, bucket)
        ).fetchone()
        used = int(row["used"]) if row else 0
        if used >= cap:
            raise BudgetExceededError(bucket, used, cap)
        conn.execute(
            """
            INSERT INTO budget_usage (day, bucket, used, updated_ts) VALUES (?, ?, 1, ?)
            ON CONFLICT(day, bucket) DO UPDATE SET used = used + 1, updated_ts = excluded.updated_ts
            """,
            (day, bucket, time.time()),
        )
        return used + 1


def release_budget(bucket: str) -> None:
    """Give back one reservation after a failed network call (never below 0)."""
    with _immediate() as conn:
        conn.execute(
            """
            UPDATE budget_usage SET used = MAX(used - 1, 0), updated_ts = ?
            WHERE day = ? AND bucket = ?
            """,
            (time.time(), utc_day(), bucket),
        )


def log_tool_call(
    connector: str,
    method: str,
    path: str,
    status_code: int | None,
    latency_ms: float,
    success: bool,
    error: str | None = None,
) -> None:
    with _immediate() as conn:
        conn.execute(
            """
            INSERT INTO tool_calls (ts, connector, method, path, status_code, latency_ms, success, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (time.time(), connector, method.upper(), path, status_code, latency_ms, int(success), error),
        )


def record_case(
    case_id: str,
    defendant: str,
    verdict: str | None,
    charges_total: int,
    charges_with_evidence: int,
    schema_valid: bool,
    version: int = 1,
    archive_pdf_path: str | None = None,
    archive_md_path: str | None = None,
) -> None:
    with _immediate() as conn:
        conn.execute(
            """
            INSERT INTO cases (case_id, created_ts, defendant, verdict, charges_total,
                               charges_with_evidence, schema_valid, version,
                               archive_pdf_path, archive_md_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                verdict = excluded.verdict,
                charges_total = excluded.charges_total,
                charges_with_evidence = excluded.charges_with_evidence,
                schema_valid = excluded.schema_valid,
                version = excluded.version,
                archive_pdf_path = excluded.archive_pdf_path,
                archive_md_path = excluded.archive_md_path
            """,
            (
                case_id,
                time.time(),
                defendant,
                verdict,
                charges_total,
                charges_with_evidence,
                int(schema_valid),
                version,
                archive_pdf_path,
                archive_md_path,
            ),
        )


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def get_hud_snapshot() -> HudSnapshot:
    conn = _connect()
    try:
        connectors: dict[str, ConnectorStats] = {
            name: {"calls": 0, "avg_latency_ms": 0.0, "success_pct": 0.0}
            for name in config.LOGICAL_CONNECTORS
        }
        for row in conn.execute(
            """
            SELECT connector, COUNT(*) AS calls, AVG(latency_ms) AS avg_ms, SUM(success) AS ok
            FROM tool_calls GROUP BY connector
            """
        ):
            calls = int(row["calls"])
            connectors[row["connector"]] = {
                "calls": calls,
                "avg_latency_ms": round(float(row["avg_ms"] or 0.0), 1),
                "success_pct": _pct(float(row["ok"] or 0), calls),
            }

        case_row: Any = conn.execute(
            """
            SELECT COUNT(*) AS n,
                   COALESCE(SUM(charges_total), 0) AS charges,
                   COALESCE(SUM(charges_with_evidence), 0) AS covered,
                   COALESCE(SUM(schema_valid), 0) AS valid
            FROM cases
            """
        ).fetchone()
        cases_total = int(case_row["n"])

        day = utc_day()
        used_by_bucket: dict[str, int] = {
            row["bucket"]: int(row["used"])
            for row in conn.execute("SELECT bucket, used FROM budget_usage WHERE day = ?", (day,))
        }
    finally:
        conn.close()

    budgets: dict[str, BudgetStatus] = {}
    for bucket, cap in BUCKET_LIMITS.items():
        used = used_by_bucket.get(bucket, 0)
        budgets[bucket] = {"used": used, "limit": cap, "remaining": max(cap - used, 0)}

    return {
        "connectors": connectors,
        "evidence_coverage_pct": _pct(float(case_row["covered"]), float(case_row["charges"])),
        "schema_valid_pct": _pct(float(case_row["valid"]), float(cases_total)),
        "cases_total": cases_total,
        "budgets": budgets,
        "budget_day_utc": day,
        "total_cost_usd": 0.00,
    }

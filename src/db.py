from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from typing import Any

from src import config

RECORD_COLUMNS = [
    "record_id",
    "record_type",
    "title_or_citation",
    "country",
    "city",
    "court_or_forum",
    "case_category",
    "applicable_laws_json",
    "date_filed",
    "date_decided",
    "judge_or_bench",
    "case_summary",
    "judge_decision",
    "outcome_label",
    "full_text",
]

DDL = """
CREATE TABLE IF NOT EXISTS legal_records (
  record_id TEXT PRIMARY KEY,
  record_type TEXT NOT NULL CHECK (record_type IN ('statute','judgment')),
  title_or_citation TEXT NOT NULL,
  country TEXT NOT NULL DEFAULT 'Pakistan',
  city TEXT,
  court_or_forum TEXT,
  case_category TEXT CHECK (case_category IN ('Property','Business/Contract','Tax','Criminal','Family','Civil')),
  applicable_laws_json TEXT NOT NULL DEFAULT '[]',
  date_filed TEXT,
  date_decided TEXT,
  judge_or_bench TEXT,
  case_summary TEXT,
  judge_decision TEXT,
  outcome_label INTEGER CHECK (outcome_label IN (0,1) OR outcome_label IS NULL),
  full_text TEXT,
  CHECK (record_type = 'judgment' OR outcome_label IS NULL)
);
CREATE INDEX IF NOT EXISTS idx_rec_type ON legal_records(record_type);
CREATE INDEX IF NOT EXISTS idx_rec_cat ON legal_records(case_category);
CREATE INDEX IF NOT EXISTS idx_rec_court ON legal_records(court_or_forum, case_category);
"""


def get_conn() -> sqlite3.Connection:
    """Open a WAL-mode SQLite connection to DB_PATH."""
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Ensure directories exist and create tables/indexes."""
    config.ensure_dirs()
    conn = get_conn()
    try:
        conn.executescript(DDL)
        conn.commit()
    finally:
        conn.close()


def normalise_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize and validate a legal_records dictionary."""
    out: dict[str, Any] = {col: rec.get(col) for col in RECORD_COLUMNS}

    rec_type = str(out.get("record_type") or "").strip().lower()
    if rec_type not in config.RECORD_TYPES:
        raise ValueError(f"Invalid record_type: {out.get('record_type')!r}")
    out["record_type"] = rec_type

    if not out.get("record_id"):
        raise ValueError("record_id is required")
    out["record_id"] = str(out["record_id"]).strip()

    if not out.get("title_or_citation"):
        raise ValueError("title_or_citation is required")
    out["title_or_citation"] = str(out["title_or_citation"]).strip()

    out["country"] = str(out.get("country") or config.COUNTRY).strip() or config.COUNTRY

    cat = out.get("case_category")
    out["case_category"] = cat if cat in config.CATEGORIES else None

    laws = out.get("applicable_laws_json")
    if laws is None and "applicable_laws" in rec:
        laws = rec.get("applicable_laws")
    if isinstance(laws, list):
        out["applicable_laws_json"] = json.dumps([str(x) for x in laws if str(x).strip()], ensure_ascii=False)
    elif isinstance(laws, str):
        s = laws.strip()
        if not s:
            out["applicable_laws_json"] = "[]"
        else:
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    out["applicable_laws_json"] = json.dumps(
                        [str(x) for x in parsed if str(x).strip()], ensure_ascii=False
                    )
                else:
                    out["applicable_laws_json"] = "[]"
            except json.JSONDecodeError:
                out["applicable_laws_json"] = "[]"
    else:
        out["applicable_laws_json"] = "[]"

    lbl = out.get("outcome_label")
    if rec_type == "statute":
        out["outcome_label"] = None
    else:
        if lbl in (0, 1):
            out["outcome_label"] = int(lbl)
        elif isinstance(lbl, bool):
            out["outcome_label"] = int(lbl)
        elif isinstance(lbl, str) and lbl.strip() in {"0", "1"}:
            out["outcome_label"] = int(lbl.strip())
        else:
            out["outcome_label"] = None

    return out


def upsert_record(conn: sqlite3.Connection, rec: dict[str, Any], replace: bool = True) -> None:
    """Insert or replace/ignore a normalized legal record."""
    norm = normalise_record(rec)
    placeholders = ", ".join(["?"] * len(RECORD_COLUMNS))
    cols = ", ".join(RECORD_COLUMNS)
    verb = "INSERT OR REPLACE" if replace else "INSERT OR IGNORE"
    sql = f"{verb} INTO legal_records ({cols}) VALUES ({placeholders})"
    conn.execute(sql, [norm[c] for c in RECORD_COLUMNS])


def fetch_records(
    conn: sqlite3.Connection, where: str = "", params: tuple[Any, ...] = ()
) -> list[dict[str, Any]]:
    """Fetch records matching optional SQL WHERE clause as plain dicts."""
    sql = f"SELECT {', '.join(RECORD_COLUMNS)} FROM legal_records"
    if where.strip():
        sql += f" WHERE {where}"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def count_records(
    conn: sqlite3.Connection, record_type: str | None = None, real_only: bool = False
) -> int:
    """Count rows in legal_records with optional record_type and real_only filters."""
    clauses = []
    params: list[Any] = []
    if record_type is not None:
        clauses.append("record_type = ?")
        params.append(record_type)
    if real_only:
        clauses.append("record_id NOT LIKE 'SYN-%'")
    sql = "SELECT COUNT(*) FROM legal_records"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    row = conn.execute(sql, tuple(params)).fetchone()
    return int(row[0]) if row else 0


def db_signature(conn: sqlite3.Connection) -> str:
    """Deterministic SHA-256 signature of count + sorted record_ids."""
    rows = conn.execute("SELECT record_id FROM legal_records ORDER BY record_id").fetchall()
    ids = [str(r[0]) for r in rows]
    payload = f"{len(ids)}|" + "|".join(ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def months_between(d1: str | None, d2: str | None) -> float | None:
    """Return elapsed months between ISO dates d1 and d2, or None if invalid/negative."""
    if not d1 or not d2:
        return None
    try:
        dt1 = datetime.strptime(str(d1)[:10], "%Y-%m-%d").date()
        dt2 = datetime.strptime(str(d2)[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None
    days = (dt2 - dt1).days
    if days < 0:
        return None
    return round(days / 30.4375, 1)

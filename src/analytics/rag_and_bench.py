from __future__ import annotations

import json
import math
import re
import sqlite3
from typing import Any

from src import config
from src.db import fetch_records, get_conn, init_db, months_between
from src.etl import indexer
from src.etl.auto_downloader import lookup_verified_sources
from src.etl.auto_reader import process_new_files
from src.intake.voice_and_parser import extract_sections
from src.llm_clients import gemini_generate_json
from src.schemas import CaseContext

logger = config.get_logger(__name__)


def normalize_section(s: str) -> str | None:
    """Normalize a statutory section string to canonical '<ActShort> s.<n>' form."""
    if not s:
        return None
    found = extract_sections(s)
    return found[0] if found else None


def _relevance_notes_llm(
    ctx: CaseContext, statutes: list[dict[str, Any]], warnings: list[str]
) -> dict[str, str]:
    if not statutes or not config.get_settings().has_gemini:
        return {}
    items = [
        {
            "record_id": s["record_id"],
            "title_or_citation": s["title_or_citation"],
            "case_summary": s["case_summary"],
        }
        for s in statutes
    ]
    prompt = (
        "Using ONLY the supplied Pakistani statute summaries and case facts below, return a JSON object "
        "mapping each record_id to a single concise sentence explaining why that provision may apply.\n\n"
        f"CASE SUMMARY: {ctx.raw_input_text[:1500]}\n"
        f"STATUTES: {json.dumps(items, ensure_ascii=False)}"
    )
    res = gemini_generate_json(prompt)
    if isinstance(res, dict):
        return {str(k): str(v) for k, v in res.items() if isinstance(v, str) and v.strip()}
    warnings.append("Gemini relevance note generation unavailable; used standard retrieval notes.")
    return {}


def match_statutes(ctx: CaseContext, k: int = 10) -> tuple[list[dict[str, Any]], list[str]]:
    """Match Pakistani statutes via explicit section lookup and FAISS semantic retrieval."""
    init_db()
    warnings: list[str] = []
    matched_by_id: dict[str, dict[str, Any]] = {}

    conn = get_conn()
    try:
        # 1. Explicit section matches
        for sec in ctx.extracted_sections:
            pattern = f'%"{sec}"%'
            rows = fetch_records(
                conn,
                "record_type = 'statute' AND applicable_laws_json LIKE ?",
                (pattern,),
            )
            for r in rows:
                rid = r["record_id"]
                if rid not in matched_by_id:
                    matched_by_id[rid] = {
                        "record_id": rid,
                        "title_or_citation": r["title_or_citation"],
                        "case_summary": r.get("case_summary") or "",
                        "applicable_laws": json.loads(r.get("applicable_laws_json") or "[]"),
                        "score": 1.0,
                        "match_type": "explicit",
                        "relevance_note": "Matched by explicit similarity; verify against the official text.",
                    }

        # 2. Semantic matches
        query = (ctx.raw_input_text + " " + " ".join(ctx.key_facts))[:2000].strip()
        if query:
            _, _, meta = indexer.load_index()
            embedder_name = meta.get("embedder") or indexer.get_embedder().name
            min_score = indexer.MIN_SCORE.get(embedder_name, 0.05)
            hits = indexer.search(query, record_type="statute", k=20)
            hit_ids = [h["record_id"] for h in hits if h["score"] >= min_score]
            if hit_ids:
                placeholders = ",".join(["?"] * len(hit_ids))
                rows = fetch_records(
                    conn,
                    f"record_id IN ({placeholders})",
                    tuple(hit_ids),
                )
                row_map = {r["record_id"]: r for r in rows}
                for h in hits:
                    rid = h["record_id"]
                    if rid in matched_by_id or h["score"] < min_score:
                        continue
                    r = row_map.get(rid)
                    if not r:
                        continue
                    score = float(h["score"])
                    if r.get("case_category") == ctx.case_category:
                        score += 0.08
                    matched_by_id[rid] = {
                        "record_id": rid,
                        "title_or_citation": r["title_or_citation"],
                        "case_summary": r.get("case_summary") or "",
                        "applicable_laws": json.loads(r.get("applicable_laws_json") or "[]"),
                        "score": round(min(score, 1.0), 4),
                        "match_type": "semantic",
                        "relevance_note": "Matched by semantic similarity; verify against the official text.",
                    }
    finally:
        conn.close()

    explicit = [m for m in matched_by_id.values() if m["match_type"] == "explicit"]
    semantic = sorted(
        [m for m in matched_by_id.values() if m["match_type"] == "semantic"],
        key=lambda x: x["score"],
        reverse=True,
    )
    ordered = (explicit + semantic)[:k]

    notes = _relevance_notes_llm(ctx, ordered, warnings)
    for item in ordered:
        if item["record_id"] in notes:
            item["relevance_note"] = notes[item["record_id"]]

    return ordered, warnings


def find_precedents(ctx: CaseContext, k: int = 8) -> list[dict[str, Any]]:
    """Retrieve and rerank similar judgments from FAISS + SQLite."""
    init_db()
    query = (ctx.raw_input_text + " " + " ".join(ctx.key_facts))[:2000].strip()
    if not query:
        return []
    hits = indexer.search(query, record_type="judgment", k=40)
    if not hits:
        return []

    conn = get_conn()
    try:
        hit_ids = [h["record_id"] for h in hits]
        placeholders = ",".join(["?"] * len(hit_ids))
        rows = fetch_records(conn, f"record_id IN ({placeholders})", tuple(hit_ids))
        row_map = {r["record_id"]: r for r in rows}
    finally:
        conn.close()

    scored: list[tuple[float, dict[str, Any]]] = []
    for h in hits:
        r = row_map.get(h["record_id"])
        if not r:
            continue
        score = float(h["score"])
        if r.get("case_category") == ctx.case_category:
            score += 0.08
        if ctx.city != config.UNKNOWN and r.get("city") == ctx.city:
            score += 0.04
        if ctx.court_jurisdiction != config.UNKNOWN and r.get("court_or_forum") == ctx.court_jurisdiction:
            score += 0.04
        scored.append((score, r))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_rows = [r for _, r in scored[:k]]

    timeline: list[dict[str, Any]] = []
    for r in top_rows:
        lbl = r.get("outcome_label")
        outcome = "Won" if lbl == 1 else ("Lost/Dismissed" if lbl == 0 else "Undetermined")
        rid = str(r["record_id"])
        timeline.append(
            {
                "record_id": rid,
                "citation": r.get("title_or_citation") or config.NOT_FOUND,
                "city": r.get("city") or config.NOT_FOUND,
                "court": r.get("court_or_forum") or config.NOT_FOUND,
                "date_filed": r.get("date_filed"),
                "date_decided": r.get("date_decided"),
                "duration_months": months_between(r.get("date_filed"), r.get("date_decided")),
                "judge_or_bench": r.get("judge_or_bench") or config.NOT_FOUND,
                "judge_decision": r.get("judge_decision") or config.NOT_FOUND,
                "outcome": outcome,
                "is_synthetic": rid.startswith("SYN-"),
            }
        )

    timeline.sort(
        key=lambda x: (x["date_decided"] is not None, x["date_decided"] or ""),
        reverse=True,
    )
    return timeline


_LOOKUP_GENERIC_WORDS = {
    "act", "and", "about", "bench", "book", "books", "case", "cases",
    "citation", "code", "commentary", "court", "courts", "decision",
    "decisions", "for", "from", "into", "judge", "judges", "judgment",
    "judgments", "justice", "law", "laws", "legal", "order", "ordinance",
    "prior", "record", "records", "reference", "references", "ruling",
    "rulings", "sec", "section", "sections", "statute", "statutes",
    "that", "the", "this", "under", "with",
}


def _lookup_record_matches_query(query: str, rec: dict[str, Any]) -> bool:
    """Verify strong lexical/entity relevance before accepting a semantic fallback hit."""
    haystack = " ".join(
        str(rec.get(k) or "")
        for k in (
            "title_or_citation",
            "judge_or_bench",
            "applicable_laws_json",
            "case_summary",
            "full_text",
        )
    )
    haystack_norm = re.sub(r"\s+", " ", haystack).lower()

    # 1. Explicit Pakistani law-report citation in query must literally match record text
    cit_matches = config.CITATION_REGEX.findall(query)
    if cit_matches:
        for cit in cit_matches:
            cit_norm = re.sub(r"\s+", " ", cit).strip().lower()
            if cit_norm and cit_norm in haystack_norm:
                return True
        return False

    # 2. Explicit section references (e.g. "s.999", "section 489-F") must match
    q_sections = extract_sections(query)
    if q_sections:
        laws_lower = (rec.get("applicable_laws_json") or "").lower()
        if not any(s.lower() in laws_lower or s.lower() in haystack_norm for s in q_sections):
            return False
    explicit_sec_nums = re.findall(r"(?i)\b(?:section|sec\.?|s\.)\s*(\d+[a-z0-9\-]*)", query)
    if explicit_sec_nums:
        if not any(re.search(r"\b" + re.escape(num.lower()) + r"\b", haystack_norm) for num in explicit_sec_nums):
            return False

    # 3. Any 4-digit year mentioned in query must appear in the record
    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    if years and not all(re.search(r"\b" + y + r"\b", haystack_norm) for y in years):
        return False

    # 4. Require strong overlap on distinctive (non-generic) query tokens
    raw_tokens = re.findall(r"[\w\-]+", query.lower())
    distinctive = [
        tok for tok in dict.fromkeys(raw_tokens)
        if (len(tok) >= 3 or tok.isdigit()) and tok not in _LOOKUP_GENERIC_WORDS
    ]
    if not distinctive:
        return False

    rec_tokens = set(re.findall(r"[\w\-]+", haystack_norm))
    matched_count = sum(1 for tok in distinctive if tok in rec_tokens)
    required = max(1, math.ceil(len(distinctive) * 0.6))
    return matched_count >= required


def verified_lookup(query: str, kind: str | None = None) -> dict[str, Any]:
    """
    Look up a requested case citation, statute/book reference, or prior judge decision.
    1. Search currently loaded/indexed verified records first (excluding SYN- synthetic rows).
    2. If missing, perform ONE single lookup strictly from SOURCE_REGISTRY verified sources.
    3. If found, parse & index it; if still not found, explicitly decline/refuse without guessing.
    """
    init_db()
    q = (query or "").strip()
    if not q:
        return {
            "found": False,
            "source": "none",
            "records": [],
            "message": config.NOT_FOUND,
            "refusal_reason": "Empty lookup query.",
        }

    def _search_local() -> list[dict[str, Any]]:
        conn = get_conn()
        try:
            like = f"%{q}%"
            where = (
                "record_id NOT LIKE 'SYN-%' AND ("
                "title_or_citation LIKE ? OR judge_or_bench LIKE ? OR "
                "applicable_laws_json LIKE ? OR full_text LIKE ?)"
            )
            params: list[Any] = [like, like, like, like]
            if kind in config.RECORD_TYPES:
                where = f"record_type = ? AND ({where})"
                params = [kind, *params]
            rows = fetch_records(conn, where, tuple(params))
            if rows:
                return rows[:5]
            q_sections = extract_sections(q)
            if q_sections:
                sec_clauses = " OR ".join("applicable_laws_json LIKE ?" for _ in q_sections)
                sec_params: list[Any] = [f'%"{sec}"%' for sec in q_sections]
                sec_where = f"record_id NOT LIKE 'SYN-%' AND ({sec_clauses})"
                if kind in config.RECORD_TYPES:
                    sec_where = f"record_type = ? AND ({sec_where})"
                    sec_params = [kind, *sec_params]
                sec_rows = fetch_records(conn, sec_where, tuple(sec_params))
                if sec_rows:
                    return sec_rows[:5]
        finally:
            conn.close()

        _, _, meta = indexer.load_index()
        embedder_name = meta.get("embedder") or indexer.get_embedder().name
        min_lookup_score = 0.50 if embedder_name == "sentence-transformers" else 0.45
        hits = indexer.search(q, record_type=kind, k=5)
        real_ids = [
            h["record_id"]
            for h in hits
            if not str(h["record_id"]).startswith("SYN-") and h["score"] >= min_lookup_score
        ]
        if not real_ids:
            return []
        conn = get_conn()
        try:
            ph = ",".join(["?"] * len(real_ids))
            rows = fetch_records(conn, f"record_id IN ({ph})", tuple(real_ids))
            row_map = {r["record_id"]: r for r in rows}
            ordered = [row_map[rid] for rid in real_ids if rid in row_map]
            return [r for r in ordered if _lookup_record_matches_query(q, r)]
        finally:
            conn.close()

    local = _search_local()
    if local:
        return {
            "found": True,
            "source": "local_verified_db",
            "records": local,
            "message": f"Found {len(local)} verified record(s).",
            "refusal_reason": None,
        }

    # Single verified-source lookup pass (strictly SOURCE_REGISTRY)
    dl = lookup_verified_sources(q, kind=kind)
    if dl.get("downloaded", 0) > 0:
        process_new_files()
        indexer.build_index()
        local_after = _search_local()
        if local_after:
            return {
                "found": True,
                "source": "verified_source_registry",
                "records": local_after,
                "message": f"Verified and indexed {len(local_after)} record(s) from registered legal portals.",
                "refusal_reason": None,
            }

    return {
        "found": False,
        "source": "refused_not_found",
        "records": [],
        "message": config.NOT_FOUND,
        "refusal_reason": (
            f"No verified record matching '{q}' was found in the local database or "
            "registered Pakistani legal sources (SOURCE_REGISTRY). Declining to speculate or fabricate."
        ),
    }


def _compute_cohort_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r.get("outcome_label") == 1)
    win_rate = (wins + 1) / (n + 2)
    durations = [
        d
        for d in (months_between(r.get("date_filed"), r.get("date_decided")) for r in rows)
        if d is not None
    ]
    avg_months = sum(durations) / len(durations) if durations else config.DEFAULT_BENCH_AVG_MONTHS
    return {"win_rate": float(win_rate), "avg_months": float(avg_months), "n": n}


def bench_stats(
    conn: sqlite3.Connection,
    court: str,
    category: str,
    exclude_record_id: str | None = None,
) -> dict[str, Any]:
    """Compute Laplace-smoothed historical win rate and duration with hierarchical cohort fallback."""
    clauses = ["record_type = 'judgment'", "outcome_label IS NOT NULL"]
    params: list[Any] = []
    if exclude_record_id:
        clauses.append("record_id != ?")
        params.append(exclude_record_id)
    base_where = " AND ".join(clauses)

    # Level 1: court + category
    if court and court != config.UNKNOWN and category in config.CATEGORIES:
        rows = fetch_records(
            conn,
            f"{base_where} AND court_or_forum = ? AND case_category = ?",
            (*params, court, category),
        )
        if len(rows) >= config.MIN_COHORT:
            s = _compute_cohort_stats(rows)
            s["level"] = "court+category"
            return s

    # Level 2: category
    if category in config.CATEGORIES:
        rows = fetch_records(
            conn,
            f"{base_where} AND case_category = ?",
            (*params, category),
        )
        if len(rows) >= config.MIN_COHORT:
            s = _compute_cohort_stats(rows)
            s["level"] = "category"
            return s

    # Level 3: global
    rows = fetch_records(conn, base_where, tuple(params))
    if len(rows) >= config.MIN_COHORT:
        s = _compute_cohort_stats(rows)
        s["level"] = "global"
        return s

    return {
        "win_rate": config.DEFAULT_BENCH_WIN_RATE_PCT / 100.0,
        "avg_months": config.DEFAULT_BENCH_AVG_MONTHS,
        "n": 0,
        "level": "default",
    }


def get_live_stats(conn: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Aggregate live dashboard KPIs and SQL group-by breakdowns."""
    init_db()
    owns = conn is None
    c = conn or get_conn()
    try:
        total_records = c.execute("SELECT COUNT(*) FROM legal_records").fetchone()[0]
        total_judgments = c.execute(
            "SELECT COUNT(*) FROM legal_records WHERE record_type = 'judgment'"
        ).fetchone()[0]
        total_statutes = c.execute(
            "SELECT COUNT(*) FROM legal_records WHERE record_type = 'statute'"
        ).fetchone()[0]
        real_judgments = c.execute(
            "SELECT COUNT(*) FROM legal_records WHERE record_type = 'judgment' AND record_id NOT LIKE 'SYN-%'"
        ).fetchone()[0]

        labelled = fetch_records(c, "record_type = 'judgment' AND outcome_label IS NOT NULL")
        if labelled:
            wins = sum(1 for r in labelled if r["outcome_label"] == 1)
            win_rate_pct = round(100.0 * wins / len(labelled), 1)
            durs = [
                d
                for d in (months_between(r.get("date_filed"), r.get("date_decided")) for r in labelled)
                if d is not None
            ]
            avg_months = round(sum(durs) / len(durs), 1) if durs else config.DEFAULT_BENCH_AVG_MONTHS
        else:
            win_rate_pct = 0.0
            avg_months = 0.0

        cat_rows = c.execute(
            """
            SELECT case_category, COUNT(*) AS total, SUM(outcome_label) AS wins
            FROM legal_records
            WHERE record_type = 'judgment' AND outcome_label IS NOT NULL AND case_category IS NOT NULL
            GROUP BY case_category
            ORDER BY total DESC
            """
        ).fetchall()
        by_category = [
            {
                "case_category": r["case_category"],
                "total": int(r["total"]),
                "wins": int(r["wins"] or 0),
                "win_rate_pct": round(100.0 * (r["wins"] or 0) / r["total"], 1) if r["total"] else 0.0,
            }
            for r in cat_rows
        ]

        city_rows = c.execute(
            """
            SELECT city, COUNT(*) AS total, SUM(outcome_label) AS wins
            FROM legal_records
            WHERE record_type = 'judgment' AND outcome_label IS NOT NULL AND city IS NOT NULL
            GROUP BY city
            ORDER BY total DESC
            """
        ).fetchall()
        by_city = [
            {
                "city": r["city"],
                "total": int(r["total"]),
                "win_rate_pct": round(100.0 * (r["wins"] or 0) / r["total"], 1) if r["total"] else 0.0,
            }
            for r in city_rows
        ]

        court_rows = fetch_records(
            c,
            "record_type = 'judgment' AND outcome_label IS NOT NULL AND court_or_forum IS NOT NULL",
        )
        court_groups: dict[str, list[float]] = {}
        court_counts: dict[str, int] = {}
        for r in court_rows:
            ct = r["court_or_forum"]
            court_counts[ct] = court_counts.get(ct, 0) + 1
            d = months_between(r.get("date_filed"), r.get("date_decided"))
            if d is not None:
                court_groups.setdefault(ct, []).append(d)
        by_court = [
            {
                "court_or_forum": ct,
                "total": cnt,
                "avg_months": round(sum(court_groups[ct]) / len(court_groups[ct]), 1)
                if court_groups.get(ct)
                else config.DEFAULT_BENCH_AVG_MONTHS,
            }
            for ct, cnt in sorted(court_counts.items(), key=lambda x: x[1], reverse=True)
        ]

        rec_rows = c.execute(
            """
            SELECT title_or_citation, court_or_forum, city, date_decided, outcome_label
            FROM legal_records
            WHERE record_type = 'judgment' AND outcome_label IS NOT NULL
            ORDER BY date_decided IS NULL, date_decided DESC
            LIMIT 10
            """
        ).fetchall()
        recent = [
            {
                "title_or_citation": r["title_or_citation"],
                "court_or_forum": r["court_or_forum"] or config.NOT_FOUND,
                "city": r["city"] or config.NOT_FOUND,
                "date_decided": r["date_decided"],
                "outcome": "Won" if r["outcome_label"] == 1 else "Lost/Dismissed",
            }
            for r in rec_rows
        ]

        return {
            "totals": {
                "records": int(total_records),
                "judgments": int(total_judgments),
                "statutes": int(total_statutes),
                "real_judgments": int(real_judgments),
                "win_rate_pct": float(win_rate_pct),
                "avg_months": float(avg_months),
            },
            "by_category": by_category,
            "by_city": by_city,
            "by_court": by_court,
            "recent": recent,
        }
    finally:
        if owns:
            c.close()

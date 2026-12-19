from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import docx
import pytest
from fastapi.testclient import TestClient

from src import config, db
from src.agents.debate_and_drafter import generate_draft, scrub_citations
from src.analytics.rag_and_bench import verified_lookup
from src.cloud_sync import sync_records_to_free_cloud
from src.etl.auto_downloader import seed_offline_bootstrap
from src.etl.auto_reader import process_new_files
from src.etl.bootstrap_data import STATUTE_SEED
from src.etl.indexer import build_index
from src.intake.role_interviewer import voice_allowed
from src.intake.voice_and_parser import extract_sections, parse_amount_pkr, parse_case_text
from src.ml.win_predictor import (
    FEATURE_COLUMNS,
    build_feature_row,
    context_to_case_features,
    predict,
    record_to_case_features,
    train_model,
)
from src.pipeline import run_analysis
from src.schemas import (
    BUNDLE_FIELDS,
    CASE_CONTEXT_FIELDS,
    PREDICTION_FIELDS,
    AnalysisBundle,
    CaseContext,
    PredictionOutput,
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DISABLE_NETWORK_DOWNLOADS", "1")
    monkeypatch.setenv("ADALAT_FORCE_HASHING_EMBEDDER", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")

    raw_dir = tmp_path / "raw_docs"
    dl_dir = tmp_path / "downloaded_docs"
    proc_dir = tmp_path / "processed"
    drafts_dir = tmp_path / "generated_drafts"
    models_dir = tmp_path / "models"
    faiss_dir = proc_dir / "faiss_index"

    monkeypatch.setattr(config, "RAW_DOCS_DIR", raw_dir)
    monkeypatch.setattr(config, "DOWNLOADED_DOCS_DIR", dl_dir)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "GENERATED_DRAFTS_DIR", drafts_dir)
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "DB_PATH", proc_dir / "adalat_ai.db")
    monkeypatch.setattr(config, "FAISS_DIR", faiss_dir)
    monkeypatch.setattr(config, "FAISS_INDEX_FILE", faiss_dir / "index.faiss")
    monkeypatch.setattr(config, "FAISS_IDMAP_FILE", faiss_dir / "id_map.json")
    monkeypatch.setattr(config, "FAISS_META_FILE", faiss_dir / "index_meta.json")
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", proc_dir / "download_manifest.json")
    monkeypatch.setattr(config, "PROCESSED_FILES_PATH", proc_dir / "processed_files.json")
    monkeypatch.setattr(config, "MODEL_PATH", models_dir / "win_predictor.joblib")
    monkeypatch.setattr(config, "MODEL_META_PATH", models_dir / "win_predictor_meta.json")

    config.ensure_dirs()
    yield


def test_schema_fields():
    assert set(CaseContext.model_fields) == CASE_CONTEXT_FIELDS
    assert set(PredictionOutput.model_fields) == PREDICTION_FIELDS
    assert set(AnalysisBundle.model_fields) == BUNDLE_FIELDS


def test_db_columns():
    db.init_db()
    conn = db.get_conn()
    try:
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(legal_records)").fetchall()]
        assert cols == db.RECORD_COLUMNS

        # Upsert normalizes statute outcome_label=1 to NULL
        db.upsert_record(
            conn,
            {
                "record_id": "STAT-TEST-1",
                "record_type": "statute",
                "title_or_citation": "Test Statute",
                "outcome_label": 1,
            },
        )
        conn.commit()
        row = conn.execute(
            "SELECT outcome_label FROM legal_records WHERE record_id='STAT-TEST-1'"
        ).fetchone()
        assert row["outcome_label"] is None

        # Raw SQL violates CHECK constraint
        with pytest.raises(Exception):
            conn.execute(
                "INSERT INTO legal_records (record_id, record_type, title_or_citation, outcome_label) "
                "VALUES ('STAT-BAD', 'statute', 'Bad', 1)"
            )
    finally:
        conn.close()


def test_bootstrap_counts():
    r1 = seed_offline_bootstrap()
    assert r1["statutes_added"] == len(STATUTE_SEED) == 47
    assert r1["judgments_added"] == 60

    conn = db.get_conn()
    try:
        j_rows = db.fetch_records(conn, "record_type='judgment'")
        assert len(j_rows) == 60
        assert all(str(r["record_id"]).startswith("SYN-") for r in j_rows)
    finally:
        conn.close()

    r2 = seed_offline_bootstrap()
    assert r2["statutes_added"] == 0
    assert r2["judgments_added"] == 0


def test_feature_alignment():
    seed_offline_bootstrap()
    conn = db.get_conn()
    try:
        rec = db.fetch_records(conn, "record_type='judgment'")[0]
    finally:
        conn.close()

    ctx = CaseContext(
        raw_input_text=rec["case_summary"],
        city=rec["city"] or config.UNKNOWN,
        court_jurisdiction=rec["court_or_forum"] or config.UNKNOWN,
        case_category=rec["case_category"] or "Civil",
    )
    cf_rec = record_to_case_features(rec)
    cf_ctx = context_to_case_features(ctx)
    assert set(cf_rec.keys()) == set(cf_ctx.keys())
    row = build_feature_row(cf_ctx, 0.5, 18.0)
    assert len(row) == len(FEATURE_COLUMNS) == 13


def test_predict_no_keys():
    seed_offline_bootstrap()
    train_model(force=True)
    ctx = CaseContext(
        raw_input_text="Property dispute in Lahore with registered sale deed and two witnesses.",
        city="Lahore",
        court_jurisdiction="Civil Court",
        case_category="Property",
        extracted_sections=["SRA s.42"],
        existing_evidence=["registered sale deed", "two witnesses"],
    ).set_role(config.ROLE_PLAINTIFF)

    out = predict(ctx)
    assert 0.0 <= out.win_probability_pct <= 100.0
    assert len(out.shap_drivers) > 0
    for d in out.shap_drivers:
        assert {"feature", "impact_pct", "direction"} <= set(d.keys())


def test_side_flip():
    seed_offline_bootstrap()
    train_model(force=True)
    base_kwargs = dict(
        raw_input_text="Property dispute in Lahore with registered sale deed and receipt.",
        city="Lahore",
        court_jurisdiction="Civil Court",
        case_category="Property",
        extracted_sections=["SRA s.12"],
        existing_evidence=["registered sale deed"],
    )
    p_ctx = CaseContext(**base_kwargs).set_role(config.ROLE_PLAINTIFF)
    d_ctx = CaseContext(**base_kwargs).set_role(config.ROLE_DEFENDANT)

    p_out = predict(p_ctx)
    d_out = predict(d_ctx)
    assert abs((p_out.win_probability_pct + d_out.win_probability_pct) - 100.0) <= 0.2


def test_voice_lock():
    assert voice_allowed(True) is False
    assert voice_allowed(False) is True


def test_advocate_gate():
    seed_offline_bootstrap()
    build_index()
    train_model()

    ctx = CaseContext(
        raw_input_text="Cheque bounced in Karachi for PKR 2,500,000.",
        city="Karachi",
        case_category="Criminal",
    ).set_role(config.ROLE_RESEARCHER)

    bundle = AnalysisBundle(case_context=ctx)
    with pytest.raises(PermissionError):
        generate_draft(bundle)

    out_bundle, warnings = run_analysis(ctx, generate_draft=True)
    assert out_bundle.draft_docx_path is None
    assert any("Advocate" in w for w in warnings)


def test_docx_created():
    seed_offline_bootstrap()
    build_index()
    train_model()

    ctx = CaseContext(
        raw_input_text="Cheque of PKR 2,500,000 bounced in Karachi under section 489-F PPC.",
        city="Karachi",
        case_category="Criminal",
        extracted_sections=["PPC s.489-F"],
    ).set_role(config.ROLE_ADVOCATE)

    bundle, _ = run_analysis(ctx, generate_draft=True)
    assert bundle.draft_docx_path is not None
    p = Path(bundle.draft_docx_path)
    assert p.exists() and p.parent == config.GENERATED_DRAFTS_DIR
    assert p.stat().st_size > 0
    doc = docx.Document(str(p))
    assert len(doc.paragraphs) > 0


def test_citation_scrub():
    cleaned = scrub_citations("see PLD 2099 SC 1 and SCMR 2088 999", set())
    assert "[citation removed: not in verified database]" in cleaned


def test_parse_amount_and_sections():
    assert parse_amount_pkr("Rs. 25 lakh") == 2_500_000.0
    assert parse_amount_pkr("PKR 3 crore") == 30_000_000.0
    assert "PPC s.489-F" in extract_sections("section 489-F PPC")
    assert parse_amount_pkr("۲۵ لاکھ روپے") == 2_500_000.0


def test_parse_case_text_offline():
    ctx, _ = parse_case_text(
        "Cheque of PKR 2,500,000 bounced in Karachi under section 489-F PPC; I have a signed agreement."
    )
    assert ctx.city == "Karachi"
    assert ctx.case_category in ("Criminal", "Business/Contract")
    assert "PPC s.489-F" in ctx.extracted_sections


def test_api_is_advocate_not_spoofable():
    from ui.api import app

    client = TestClient(app)
    resp = client.post(
        "/analyze",
        json={
            "case_context": {
                "raw_input_text": "Civil dispute in Lahore",
                "user_role": "Researcher / Student",
                "is_advocate": True,
            },
            "generate_draft": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["bundle"]["case_context"]["is_advocate"] is False
    assert data["bundle"]["draft_docx_path"] is None


def test_verified_lookup_refusal_and_selective_ingestion():
    seed_offline_bootstrap()
    build_index()

    # Missing citation must perform at most one lookup and refuse cleanly when not found
    with patch("src.analytics.rag_and_bench.lookup_verified_sources") as mock_lookup:
        mock_lookup.return_value = {"found": False, "downloaded": 0, "paths": [], "sources_checked": [], "warnings": []}
        res = verified_lookup("PLD 2099 SC 99999")
        assert mock_lookup.call_count == 1
        assert res["found"] is False
        assert res["message"] == config.NOT_FOUND
        assert "Declining" in (res["refusal_reason"] or "")

    # Selective storage: irrelevant tiny download is rejected and deleted, while valid legal text is indexed
    junk = config.DOWNLOADED_DOCS_DIR / "junk.html"
    junk.write_text("<html><body>404 Not Found</body></html>", encoding="utf-8")
    valid = config.RAW_DOCS_DIR / "valid_case.txt"
    valid.write_text(
        "IN THE LAHORE HIGH COURT, LAHORE\nPLD 2024 Lahore 123\n"
        "Petition under section 497 CrPC for grant of post-arrest bail in FIR under section 489-F PPC. "
        "The petitioner produced bank statements and a compromise deed. After hearing arguments, bail granted.\n" * 2,
        encoding="utf-8",
    )
    res_read = process_new_files()
    assert res_read["records"] == 1
    assert not junk.exists()  # irrelevant downloaded bloat cleaned up


def test_cloud_sync_graceful_fallback_when_unconfigured():
    res = sync_records_to_free_cloud([{"record_id": "DOC-1", "full_text": "x" * 100}])
    assert res["skipped"] is True
    assert res["synced"] == 0

from __future__ import annotations

import json
import sys
from typing import Any

from src import config
from src.agents.debate_and_drafter import generate_debate, generate_draft
from src.analytics.rag_and_bench import find_precedents, match_statutes
from src.cloud_sync import sync_records_to_free_cloud
from src.db import count_records, fetch_records, get_conn, init_db
from src.etl.auto_downloader import run_downloader, seed_offline_bootstrap
from src.etl.auto_reader import process_new_files
from src.etl.indexer import build_index
from src.intake.voice_and_parser import parse_case_text
from src.ml.win_predictor import load_model, train_model
from src.schemas import AnalysisBundle, CaseContext, PredictionOutput

logger = config.get_logger(__name__)


def ensure_ready(force: bool = False) -> dict[str, Any]:
    """
    Initialize DB, run downloader/bootstrap, ingest new files, build FAISS index,
    and train ML model if missing or stale. Never raises.
    """
    config.ensure_dirs()
    init_db()
    warnings: list[str] = []
    settings = config.get_settings()

    if not settings.has_gemini:
        warnings.append("GEMINI_API_KEY not set; using local parsing/heuristics and no vision OCR.")
    if not settings.has_groq:
        warnings.append("GROQ_API_KEY not set; voice transcription unavailable and using local/Gemini debate.")

    dl_res = {"statutes_added": 0, "judgments_added": 0}
    try:
        dl_res = run_downloader()
        warnings.extend(dl_res.get("warnings", []))
    except Exception as exc:
        logger.warning("Downloader error: %s", exc)
        warnings.append(f"Downloader warning: {exc}")

    try:
        read_res = process_new_files()
        warnings.extend(read_res.get("warnings", []))
    except Exception as exc:
        logger.warning("Reader error: %s", exc)
        warnings.append(f"Document reader warning: {exc}")

    conn = get_conn()
    try:
        real_j = count_records(conn, "judgment", real_only=True)
        boot_seeded = False
        if real_j < config.REAL_JUDGMENT_MIN:
            b = seed_offline_bootstrap(conn, force=False)
            if b["statutes_added"] > 0 or b["judgments_added"] > 0:
                boot_seeded = True
        elif dl_res.get("judgments_added", 0) > 0:
            boot_seeded = True

        total_records = count_records(conn)
        statutes_count = count_records(conn, "statute")
        judgments_count = count_records(conn, "judgment")
        real_judgments_count = count_records(conn, "judgment", real_only=True)
    finally:
        conn.close()

    idx_res = {"vectors": 0, "embedder": "none", "rebuilt": False}
    try:
        idx_res = build_index(force=force)
    except Exception as exc:
        logger.warning("Indexer error: %s", exc)
        warnings.append(f"Indexer warning: {exc}")

    model_meta = {"mode": "heuristic"}
    try:
        existing_model = None if force else load_model()
        if force or existing_model is None:
            model_meta = train_model(force=force)
        else:
            model_meta = train_model(force=False)
    except Exception as exc:
        logger.warning("Model training error: %s", exc)
        warnings.append(f"Model training warning: {exc}")

    # Optional free-tier cloud backup (strictly non-synthetic verified records only)
    try:
        conn = get_conn()
        try:
            real_recs = fetch_records(conn, "record_id NOT LIKE 'SYN-%'")
        finally:
            conn.close()
        sync_records_to_free_cloud(real_recs, warnings=warnings)
    except Exception as exc:
        logger.warning("Optional cloud sync skipped: %s", exc)

    return {
        "records": total_records,
        "statutes": statutes_count,
        "judgments": judgments_count,
        "real_judgments": real_judgments_count,
        "bootstrap_seeded": boot_seeded or (judgments_count > real_judgments_count),
        "index_vectors": int(idx_res.get("vectors", 0)),
        "embedder": idx_res.get("embedder", "none"),
        "model_mode": model_meta.get("mode", "heuristic"),
        "gemini": settings.has_gemini,
        "groq": settings.has_groq,
        "warnings": list(dict.fromkeys(warnings)),
    }


def run_analysis(ctx: CaseContext, generate_draft: bool = False) -> tuple[AnalysisBundle, list[str]]:
    """Run full legal analysis pipeline safely; never raises to caller."""
    warnings: list[str] = []

    if not config.DB_PATH.exists():
        try:
            ready = ensure_ready()
            warnings.extend(ready.get("warnings", []))
        except Exception as exc:
            warnings.append(f"Initialization warning: {exc}")

    statutes: list[dict[str, Any]] = []
    try:
        statutes, st_warn = match_statutes(ctx)
        warnings.extend(st_warn)
    except Exception as exc:
        logger.warning("match_statutes failed: %s", exc)
        warnings.append(f"Statute matching failed: {exc}")

    precedents: list[dict[str, Any]] = []
    try:
        precedents = find_precedents(ctx)
    except Exception as exc:
        logger.warning("find_precedents failed: %s", exc)
        warnings.append(f"Precedent retrieval failed: {exc}")

    prediction = PredictionOutput()
    try:
        from src.ml.win_predictor import predict

        prediction = predict(ctx, warnings=warnings)
    except Exception as exc:
        logger.warning("predict failed: %s", exc)
        warnings.append(f"Prediction failed: {exc}")

    debate: list[dict[str, str]] = []
    try:
        debate = generate_debate(ctx, statutes, precedents, prediction, warnings)
    except Exception as exc:
        logger.warning("generate_debate failed: %s", exc)
        warnings.append(f"Adversarial debate failed: {exc}")

    bundle = AnalysisBundle(
        case_context=ctx,
        matched_statutes=statutes,
        precedent_timeline=precedents,
        prediction=prediction,
        adversarial_debate=debate,
        draft_docx_path=None,
    )

    if generate_draft:
        if ctx.is_advocate:
            try:
                from src.agents.debate_and_drafter import generate_draft as _gen_draft

                bundle.draft_docx_path = _gen_draft(bundle)
            except Exception as exc:
                logger.warning("Draft generation failed: %s", exc)
                warnings.append(f"Draft generation failed: {exc}")
        else:
            warnings.append("Drafting is available only to the Advocate / Lawyer role.")
            bundle.draft_docx_path = None

    return bundle, list(dict.fromkeys(warnings))


def main(argv: list[str]) -> None:
    """CLI entrypoint supporting `bootstrap` and `smoke` subcommands."""
    cmd = argv[1] if len(argv) > 1 else "bootstrap"
    if cmd == "bootstrap":
        summary = ensure_ready()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    if cmd == "smoke":
        ensure_ready()
        sample = (
            "Cheque of PKR 2,500,000 (۲۵ لاکھ روپے) bounced in Karachi under section 489-F PPC. "
            "I hold the signed agreement, bank dishonour memo, and two eyewitnesses."
        )
        ctx, p_warn = parse_case_text(sample, language_preference="English")
        ctx.set_role(config.ROLE_ADVOCATE)
        bundle, a_warn = run_analysis(ctx, generate_draft=True)
        out = {
            "bundle_keys": list(bundle.model_dump().keys()),
            "draft_docx_path": bundle.draft_docx_path,
            "win_probability_pct": bundle.prediction.win_probability_pct,
            "matched_statutes_count": len(bundle.matched_statutes),
            "precedent_timeline_count": len(bundle.precedent_timeline),
            "adversarial_debate_count": len(bundle.adversarial_debate),
            "warnings": p_warn + a_warn,
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return
    raise SystemExit(f"Unknown subcommand: {cmd}. Use 'bootstrap' or 'smoke'.")


if __name__ == "__main__":
    main(sys.argv)

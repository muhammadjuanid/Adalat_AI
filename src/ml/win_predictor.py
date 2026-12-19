from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config
from src.analytics.rag_and_bench import bench_stats
from src.db import db_signature, fetch_records, get_conn, init_db
from src.intake.role_interviewer import is_primary_party_side
from src.intake.voice_and_parser import parse_amount_pkr
from src.schemas import CaseContext, PredictionOutput

logger = config.get_logger(__name__)

FEATURE_COLUMNS = [
    "category_id",
    "city_id",
    "court_id",
    "amount_log",
    "amount_missing",
    "num_sections",
    "num_evidence",
    "within_limitation",
    "procedural_defect",
    "has_documentary_evidence",
    "has_witness_evidence",
    "bench_win_rate",
    "bench_avg_months",
]

FEATURE_DISPLAY = {
    "category_id": "Case category",
    "city_id": "City",
    "court_id": "Court / forum",
    "amount_log": "Disputed amount",
    "amount_missing": "Amount not stated",
    "num_sections": "Number of legal sections cited",
    "num_evidence": "Breadth of evidence",
    "within_limitation": "Within limitation period",
    "procedural_defect": "Procedural defect",
    "has_documentary_evidence": "Documentary evidence",
    "has_witness_evidence": "Witness evidence",
    "bench_win_rate": "Forum historical win rate",
    "bench_avg_months": "Forum average duration",
}


def _count_distinct_evidence_kw(text: str) -> int:
    if not text:
        return 0
    lower = text.lower()
    hits = 0
    for kw in (*config.DOC_EVIDENCE_KW, *config.WITNESS_KW):
        if kw.isascii():
            if re.search(r"\b" + re.escape(kw) + r"\b", lower):
                hits += 1
        elif kw in text:
            hits += 1
    return min(hits, 6)


def context_to_case_features(ctx: CaseContext) -> dict[str, Any]:
    """Convert a CaseContext into canonical case_features dictionary."""
    evidence_text = " ".join([ctx.raw_input_text] + ctx.existing_evidence + ctx.key_facts)
    return {
        "category": ctx.case_category if ctx.case_category in config.CATEGORIES else "Civil",
        "city": ctx.city if ctx.city in config.CITIES else config.UNKNOWN,
        "court": ctx.court_jurisdiction if ctx.court_jurisdiction in config.COURTS else config.UNKNOWN,
        "amount_pkr": ctx.disputed_amount_pkr,
        "num_sections": len(ctx.extracted_sections),
        "num_evidence": _count_distinct_evidence_kw(evidence_text),
        "within_limitation": bool(ctx.within_limitation_period),
        "procedural_defect": bool(ctx.procedural_defect_flag),
        "has_documentary_evidence": config.contains_any(evidence_text, config.DOC_EVIDENCE_KW),
        "has_witness_evidence": config.contains_any(evidence_text, config.WITNESS_KW),
    }


def record_to_case_features(rec: dict[str, Any]) -> dict[str, Any]:
    """Convert a SQLite legal_records judgment dict into canonical case_features dictionary."""
    summary = rec.get("case_summary") or ""
    try:
        laws = json.loads(rec.get("applicable_laws_json") or "[]")
        n_laws = len(laws) if isinstance(laws, list) else 0
    except Exception:
        n_laws = 0
    cat = rec.get("case_category")
    return {
        "category": cat if cat in config.CATEGORIES else "Civil",
        "city": rec.get("city") if rec.get("city") in config.CITIES else config.UNKNOWN,
        "court": rec.get("court_or_forum") if rec.get("court_or_forum") in config.COURTS else config.UNKNOWN,
        "amount_pkr": parse_amount_pkr(summary),
        "num_sections": n_laws,
        "num_evidence": _count_distinct_evidence_kw(summary),
        "within_limitation": not config.contains_any(summary, config.LIMITATION_BARRED_KW),
        "procedural_defect": config.contains_any(summary, config.DEFECT_KW),
        "has_documentary_evidence": config.contains_any(summary, config.DOC_EVIDENCE_KW),
        "has_witness_evidence": config.contains_any(summary, config.WITNESS_KW),
    }


def build_feature_row(
    cf: dict[str, Any], bench_win_rate: float, bench_avg_months: float
) -> list[float]:
    """Assemble the exact 13-element float feature vector matching FEATURE_COLUMNS."""
    amount = cf.get("amount_pkr")
    has_amt = amount is not None and float(amount) > 0
    return [
        float(config.CATEGORY_TO_ID.get(cf.get("category", "Civil"), config.CATEGORY_TO_ID["Civil"])),
        float(config.CITY_TO_ID.get(cf.get("city", config.UNKNOWN), len(config.CITIES))),
        float(config.COURT_TO_ID.get(cf.get("court", config.UNKNOWN), len(config.COURTS))),
        float(math.log1p(float(amount))) if has_amt else 0.0,
        0.0 if has_amt else 1.0,
        float(cf.get("num_sections", 0)),
        float(cf.get("num_evidence", 0)),
        float(bool(cf.get("within_limitation", True))),
        float(bool(cf.get("procedural_defect", False))),
        float(bool(cf.get("has_documentary_evidence", False))),
        float(bool(cf.get("has_witness_evidence", False))),
        float(bench_win_rate),
        float(bench_avg_months),
    ]


def _save_meta(meta: dict[str, Any]) -> None:
    config.ensure_dirs()
    tmp = config.MODEL_META_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, config.MODEL_META_PATH)


def _new_classifier() -> tuple[Any, str]:
    try:
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        return clf, "xgboost"
    except Exception as exc:
        logger.warning("XGBoost unavailable (%s); falling back to GradientBoostingClassifier.", exc)
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(random_state=42), "gradient_boosting"


def train_model(force: bool = False) -> dict[str, Any]:
    """Train win-probability classifier over labelled judgments and persist artifact + meta."""
    config.ensure_dirs()
    init_db()
    conn = get_conn()
    try:
        sig = db_signature(conn)
        if not force and config.MODEL_META_PATH.exists() and config.MODEL_PATH.exists():
            try:
                old_meta = json.loads(config.MODEL_META_PATH.read_text(encoding="utf-8"))
                if (
                    old_meta.get("mode") == "model"
                    and old_meta.get("db_signature") == sig
                    and old_meta.get("feature_columns") == FEATURE_COLUMNS
                ):
                    return old_meta
            except Exception:
                pass

        rows = fetch_records(conn, "record_type = 'judgment' AND outcome_label IS NOT NULL")
        n_total = len(rows)
        y_list = [int(r["outcome_label"]) for r in rows]
        if n_total < 20 or len(set(y_list)) < 2:
            meta = {
                "mode": "heuristic",
                "reason": "Insufficient labelled data (< 20 or single class)",
                "n_train": n_total,
                "n_real": sum(1 for r in rows if not str(r["record_id"]).startswith("SYN-")),
                "n_synthetic": sum(1 for r in rows if str(r["record_id"]).startswith("SYN-")),
                "db_signature": sig,
                "feature_columns": FEATURE_COLUMNS,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            _save_meta(meta)
            return meta

        X_rows: list[list[float]] = []
        weights: list[float] = []
        n_real = 0
        n_syn = 0
        for r in rows:
            rid = str(r["record_id"])
            is_syn = rid.startswith("SYN-")
            if is_syn:
                n_syn += 1
            else:
                n_real += 1
            cf = record_to_case_features(r)
            bs = bench_stats(
                conn,
                r.get("court_or_forum") or config.UNKNOWN,
                cf["category"],
                exclude_record_id=rid,
            )
            X_rows.append(build_feature_row(cf, bs["win_rate"], bs["avg_months"]))
            weights.append(0.5 if is_syn else 1.0)
    finally:
        conn.close()

    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int32)
    w = np.asarray(weights, dtype=np.float32)

    acc: float | None = None
    auc: float | None = None
    try:
        if n_total >= 40:
            X_tr, X_te, y_tr, y_te, w_tr, _ = train_test_split(
                X, y, w, test_size=0.2, stratify=y, random_state=42
            )
            eval_clf, _ = _new_classifier()
            eval_clf.fit(X_tr, y_tr, sample_weight=w_tr)
            preds = eval_clf.predict(X_te)
            acc = round(float(accuracy_score(y_te, preds)), 4)
            if len(set(y_te)) > 1:
                probs = eval_clf.predict_proba(X_te)[:, 1]
                auc = round(float(roc_auc_score(y_te, probs)), 4)
        else:
            minority = min(int(np.sum(y == 0)), int(np.sum(y == 1)))
            if minority >= 2:
                folds = min(5, minority)
                skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
                scores: list[float] = []
                for tr_idx, te_idx in skf.split(X, y):
                    c_cv, _ = _new_classifier()
                    c_cv.fit(X[tr_idx], y[tr_idx], sample_weight=w[tr_idx])
                    scores.append(float(accuracy_score(y[te_idx], c_cv.predict(X[te_idx]))))
                acc = round(float(np.mean(scores)), 4)
    except Exception as exc:
        logger.warning("Evaluation step skipped: %s", exc)

    clf, algo = _new_classifier()
    clf.fit(X, y, sample_weight=w)
    background = [float(x) for x in np.median(X, axis=0)]

    meta = {
        "mode": "model",
        "algo": algo,
        "n_train": n_total,
        "n_real": n_real,
        "n_synthetic": n_syn,
        "accuracy": acc,
        "auc": auc,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "db_signature": sig,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(
        {"model": clf, "feature_columns": FEATURE_COLUMNS, "background": background, "meta": meta},
        config.MODEL_PATH,
    )
    _save_meta(meta)
    return meta


def load_model() -> dict[str, Any] | None:
    """Load persisted classifier artifact if valid and schema-aligned."""
    if not config.MODEL_PATH.exists():
        return None
    try:
        bundle = joblib.load(config.MODEL_PATH)
        if not isinstance(bundle, dict):
            return None
        if bundle.get("feature_columns") != FEATURE_COLUMNS:
            return None
        if bundle.get("model") is None:
            return None
        return bundle
    except Exception as exc:
        logger.warning("Failed to load model: %s", exc)
        return None


def _heuristic_predict(row: list[float]) -> tuple[float, list[tuple[str, float]]]:
    # row indices: 5=num_sections, 7=within_lim, 8=defect, 9=docs, 10=witness, 11=bench_win_rate
    num_sec = row[5]
    within_lim = row[7]
    defect = row[8]
    docs = row[9]
    witness = row[10]
    bench_wr = row[11]

    terms = [
        ("has_documentary_evidence", 1.1 * docs),
        ("has_witness_evidence", 0.5 * witness),
        ("within_limitation", -1.7 * (1.0 - within_lim)),
        ("procedural_defect", -1.5 * defect),
        ("num_sections", 0.1 * min(num_sec, 4.0)),
        ("bench_win_rate", 1.2 * (bench_wr - 0.5)),
    ]
    z = -0.2 + sum(v for _, v in terms)
    p = 1.0 / (1.0 + math.exp(-z))
    return float(p), terms


def _format_drivers(
    raw_pairs: list[tuple[str, float]], primary: bool
) -> list[dict[str, Any]]:
    total_abs = sum(abs(v) for _, v in raw_pairs)
    drivers: list[dict[str, Any]] = []
    for fname, val in raw_pairs:
        signed = float(val) if primary else -float(val)
        impact = round(100.0 * abs(signed) / total_abs, 1) if total_abs > 1e-12 else 0.0
        direction = "increases" if signed >= 0 else "decreases"
        drivers.append(
            {
                "feature": FEATURE_DISPLAY.get(fname, fname),
                "impact_pct": impact,
                "direction": direction,
            }
        )
    drivers.sort(key=lambda d: d["impact_pct"], reverse=True)
    return drivers[:6]


def predict(ctx: CaseContext, warnings: list[str] | None = None) -> PredictionOutput:
    """Predict user-perspective win probability, SHAP/ablation drivers, and what-if levers."""
    try:
        init_db()
        conn = get_conn()
        try:
            bench = bench_stats(conn, ctx.court_jurisdiction, ctx.case_category)
        finally:
            conn.close()

        cf = context_to_case_features(ctx)
        row = build_feature_row(cf, bench["win_rate"], bench["avg_months"])
        bundle = load_model()
        primary = is_primary_party_side(ctx)

        def _predict_prob(r: list[float]) -> float:
            if bundle is not None:
                return float(bundle["model"].predict_proba(np.asarray([r], dtype=np.float32))[0][1])
            p, _ = _heuristic_predict(r)
            return p

        if bundle is not None:
            model = bundle["model"]
            background = bundle.get("background") or row
            p_primary = _predict_prob(row)
            mode_is_heuristic = False
            try:
                import shap

                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(np.asarray([row], dtype=np.float32))
                if isinstance(sv, list):
                    arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float)
                else:
                    arr = np.asarray(sv, dtype=float)
                if arr.ndim == 3:
                    vec = arr[0, :, 1] if arr.shape[2] > 1 else arr[0, :, 0]
                elif arr.ndim == 2:
                    vec = arr[0]
                else:
                    vec = arr.flatten()
                pairs = list(zip(FEATURE_COLUMNS, [float(v) for v in vec]))
            except Exception:
                if warnings is not None:
                    warnings.append("SHAP unavailable; used ablation-based explanation.")
                pairs = []
                for idx, fname in enumerate(FEATURE_COLUMNS):
                    abl = list(row)
                    abl[idx] = float(background[idx])
                    p_abl = _predict_prob(abl)
                    pairs.append((fname, p_primary - p_abl))
            drivers = _format_drivers(pairs, primary)
        else:
            mode_is_heuristic = True
            p_primary, h_terms = _heuristic_predict(row)
            drivers = _format_drivers(h_terms, primary)

        win_pct = round(100.0 * p_primary if primary else 100.0 * (1.0 - p_primary), 1)
        win_pct = max(0.0, min(100.0, win_pct))
        bench_win_pct = round(
            100.0 * bench["win_rate"] if primary else 100.0 * (1.0 - bench["win_rate"]), 1
        )
        bench_avg_m = round(float(bench["avg_months"]), 1)

        # What-if counterfactuals on controllable features
        what_ifs: list[tuple[float, str]] = []

        def _user_pct(p_prim: float) -> float:
            return 100.0 * p_prim if primary else 100.0 * (1.0 - p_prim)

        base_user_pct = _user_pct(p_primary)

        if not cf["has_documentary_evidence"]:
            cf_doc = dict(cf)
            cf_doc["has_documentary_evidence"] = True
            cf_doc["num_evidence"] = min(int(cf_doc["num_evidence"]) + 1, 6)
            r_doc = build_feature_row(cf_doc, bench["win_rate"], bench["avg_months"])
            delta = _user_pct(_predict_prob(r_doc)) - base_user_pct
            if delta >= 1.0:
                what_ifs.append(
                    (
                        delta,
                        f"Obtain and file documentary proof (agreements, receipts, registered deeds, bank records): about +{delta:.1f} points",
                    )
                )

        if not cf["has_witness_evidence"]:
            cf_wit = dict(cf)
            cf_wit["has_witness_evidence"] = True
            cf_wit["num_evidence"] = min(int(cf_wit["num_evidence"]) + 1, 6)
            r_wit = build_feature_row(cf_wit, bench["win_rate"], bench["avg_months"])
            delta = _user_pct(_predict_prob(r_wit)) - base_user_pct
            if delta >= 1.0:
                what_ifs.append(
                    (
                        delta,
                        f"Secure a credible witness or affidavit: about +{delta:.1f} points",
                    )
                )

        if cf["procedural_defect"]:
            cf_def = dict(cf)
            cf_def["procedural_defect"] = False
            r_def = build_feature_row(cf_def, bench["win_rate"], bench["avg_months"])
            delta = _user_pct(_predict_prob(r_def)) - base_user_pct
            if delta >= 1.0:
                what_ifs.append(
                    (
                        delta,
                        f"Cure or avoid the procedural defect (jurisdiction, verification, maintainability): about +{delta:.1f} points",
                    )
                )

        what_ifs.sort(key=lambda x: x[0], reverse=True)
        what_if_list = [msg for _, msg in what_ifs] if what_ifs else [config.NOT_FOUND]

        n_bench = int(bench["n"])
        gap = abs(win_pct - 50.0)
        if mode_is_heuristic:
            conf = "Low"
        elif n_bench >= 15 and gap >= 20.0:
            conf = "High"
        elif n_bench >= 8 and gap >= 10.0:
            conf = "Medium"
        else:
            conf = "Low"

        return PredictionOutput(
            win_probability_pct=win_pct,
            confidence_tier=conf,
            shap_drivers=drivers,
            what_if_improvements=what_if_list,
            bench_win_rate_pct=bench_win_pct,
            bench_avg_months=bench_avg_m,
        )
    except Exception as exc:
        logger.warning("Prediction failed: %s", exc)
        if warnings is not None:
            warnings.append(f"Prediction failed: {exc}")
        return PredictionOutput()

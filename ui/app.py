from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.graph_objects as go
import streamlit as st

from src import config
from src.agents.debate_and_drafter import deterministic_debate, generate_draft, select_draft_type
from src.etl.auto_downloader import sha256_bytes
from src.etl.auto_reader import extract_text_from_bytes
from src.intake.role_interviewer import apply_answer, get_questions, voice_allowed
from src.intake.voice_and_parser import parse_case_text, transcribe_audio
from src.schemas import AnalysisBundle, CaseContext, PredictionOutput

try:
    from src.analytics.rag_and_bench import get_live_stats, verified_lookup
except (ImportError, OSError) as _rag_import_err:
    _RAG_FALLBACK_REASON = str(_rag_import_err)

    def get_live_stats(*_args, **_kwargs) -> dict:  # type: ignore[misc]
        """Lightweight offline stub when native ML/SciPy DLLs are blocked."""
        return {
            "totals": {
                "records": 0,
                "judgments": 0,
                "statutes": 0,
                "real_judgments": 0,
                "win_rate_pct": 0.0,
                "avg_months": 0.0,
            },
            "by_category": [],
            "by_city": [],
            "by_court": [],
            "recent": [],
        }

    def verified_lookup(query: str, kind: str | None = None) -> dict:  # type: ignore[misc]
        """Offline refusal stub when verified lookup dependencies are blocked."""
        return {
            "found": False,
            "source": "offline_stub",
            "records": [],
            "message": config.NOT_FOUND,
            "refusal_reason": (
                f"Offline stub active (dependency blocked: {_RAG_FALLBACK_REASON}). "
                "Refusing unverified lookup."
            ),
        }

try:
    from src.pipeline import ensure_ready, run_analysis
except (ImportError, OSError) as _pipe_import_err:
    _PIPE_FALLBACK_REASON = str(_pipe_import_err)

    def ensure_ready(force: bool = False) -> dict:  # type: ignore[misc]
        """Lightweight offline readiness stub with real_judgments=0."""
        s = config.get_settings()
        return {
            "records": 0,
            "statutes": 0,
            "judgments": 0,
            "real_judgments": 0,
            "bootstrap_seeded": True,
            "index_vectors": 0,
            "embedder": "offline_stub",
            "model_mode": "heuristic",
            "gemini": s.has_gemini,
            "groq": s.has_groq,
            "warnings": [
                f"Analytics/ML dependencies blocked ({_PIPE_FALLBACK_REASON}); "
                "running offline UI stub with Synthetic-Only Baseline (real_judgments=0)."
            ],
        }

    def run_analysis(ctx: CaseContext, generate_draft: bool = False) -> tuple[AnalysisBundle, list[str]]:  # type: ignore[misc]
        """Lightweight offline analysis stub when pipeline ML imports are blocked."""
        warnings = [
            f"Analytics/ML dependencies blocked ({_PIPE_FALLBACK_REASON}); "
            "using offline Synthetic-Only Baseline stub."
        ]
        bundle = AnalysisBundle(
            case_context=ctx,
            prediction=PredictionOutput(),
            adversarial_debate=deterministic_debate(ctx, [], []),
            draft_docx_path=None,
        )
        if generate_draft:
            if ctx.is_advocate:
                try:
                    bundle.draft_docx_path = generate_draft(bundle)
                except Exception as exc:
                    warnings.append(f"Draft generation failed: {exc}")
            else:
                warnings.append("Drafting is available only to the Advocate / Lawyer role.")
        return bundle, warnings

st.set_page_config(page_title="Adalat AI", layout="wide")

_SAMPLE_CASES = {
    "EN": (
        "A cheque of PKR 2,500,000 issued towards repayment of a business loan was dishonoured in Karachi. "
        "I hold the signed loan agreement, original dishonoured cheque, bank return memo, and two eyewitnesses. "
        "I need relief under section 489-F PPC."
    ),
    "UR": (
        "کراچی میں ۲۵ لاکھ روپے کا چیک کاروباری قرض کی واپسی کے لیے دیا گیا جو باؤنس ہو گیا۔ "
        "میرے پاس دستخط شدہ معاہدہ، اصل چیک، بینک میمو اور دو گواہ موجود ہیں۔ دفعہ 489-F PPC کے تحت کارروائی درکار ہے۔"
    ),
}

_STATE_DEFAULTS = {
    "lang": "EN",
    "stage": "intake",
    "ctx": None,
    "case_text": "",
    "voice_transcript": None,
    "intake_locked": False,
    "qa_index": 0,
    "bundle": None,
    "warnings": [],
    "draft_path": None,
    "_seen_audio_hashes": set(),
    "_seen_doc_hashes": set(),
}


def _init_state() -> None:
    for k, v in _STATE_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = set() if isinstance(v, set) else (list(v) if isinstance(v, list) else v)


def _reset_session() -> None:
    lang = st.session_state.get("lang", "EN")
    for k in (
        "stage",
        "ctx",
        "case_text",
        "voice_transcript",
        "intake_locked",
        "qa_index",
        "bundle",
        "warnings",
        "draft_path",
        "_seen_audio_hashes",
        "_seen_doc_hashes",
    ):
        default = _STATE_DEFAULTS[k]
        st.session_state[k] = set() if isinstance(default, set) else (list(default) if isinstance(default, list) else default)
    #st.session_state["lang"] = lang


@st.cache_resource
def _ready() -> dict:
    return ensure_ready()

def _inject_rtl_if_urdu(lang: str) -> None:
    if lang == "UR":
        st.markdown(
                """
                <style>
                @import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
                [data-testid="stAppViewContainer"] .main .block-container {
                    direction: rtl;
                    text-align: right;
                    font-family: 'Noto Nastaliq Urdu', serif;
                }
                [data-testid="stAppViewContainer"] .main .block-container :is(h1, h2, h3, p, label, .stMarkdown) {
                    line-height: 1.85;
                }
                [data-testid="stSidebar"] {
                    direction: ltr;
                    text-align: left;
                }
                [data-testid="stAppViewContainer"] :is(textarea, input, button, [data-testid="stFileUploaderDropzone"], [data-testid="stDataFrame"]) {
                    direction: ltr;
                    text-align: left;
                    font-family: system-ui, -apple-system, sans-serif;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

def _render_table(rows: list[dict]) -> None:
    """Render tabular records via st.dataframe, falling back to Markdown table if pandas DLL is unavailable."""
    if not rows:
        return
    try:
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            column_config={
                "outcome": st.column_config.TextColumn("outcome", width="medium"),
            },
        )
    except Exception:
        headers = list(rows[0].keys())
        lines = [
            "| " + " | ".join(str(h) for h in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for r in rows:
            vals = [str(r.get(h, "") or "").replace("|", "/").replace("\n", " ") for h in headers]
            lines.append("| " + " | ".join(vals) + " |")
        st.markdown("\n".join(lines))


@st.fragment(run_every=30)
def _render_live_analytics(lang: str) -> None:
    st.subheader(config.t(lang, "analytics_header"))
    col_hdr, col_btn = st.columns([5, 1])
    with col_hdr:
        st.caption("Pakistan Courts & Statutes · SQLite + FAISS Live Store")
    with col_btn:
        if st.button("Refresh", key="refresh_live_stats"):
            st.rerun()

    stats = get_live_stats()
    totals = stats["totals"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(config.t(lang, "kpi_records"), totals["records"])
    k2.metric(config.t(lang, "kpi_judgments"), totals["judgments"])
    k3.metric(config.t(lang, "kpi_statutes"), totals["statutes"])
    k4.metric(config.t(lang, "kpi_win_rate"), f"{totals['win_rate_pct']}%")
    k5.metric("Avg. duration (mo)", f"{totals['avg_months']}")

    c1, c2, c3 = st.columns(3)
    with c1:
        if stats["by_category"]:
            fig = go.Figure(
                go.Bar(
                    x=[r["case_category"] for r in stats["by_category"]],
                    y=[r["win_rate_pct"] for r in stats["by_category"]],
                    marker_color="#0B6E4F",
                )
            )
            fig.update_layout(title="Win rate by category (%)", height=280, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch", key="live_cat_chart")
    with c2:
        if stats["by_city"]:
            fig = go.Figure(
                go.Bar(
                    x=[r["city"] for r in stats["by_city"]],
                    y=[r["win_rate_pct"] for r in stats["by_city"]],
                    marker_color="#15803D",
                )
            )
            fig.update_layout(title="Win rate by city (%)", height=280, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch", key="live_city_chart")
    with c3:
        if stats["by_court"]:
            fig = go.Figure(
                go.Bar(
                    x=[r["court_or_forum"] for r in stats["by_court"]],
                    y=[r["avg_months"] for r in stats["by_court"]],
                    marker_color="#0F766E",
                )
            )
            fig.update_layout(title="Average duration by court (months)", height=280, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch", key="live_court_chart")

    if stats["recent"]:
        st.caption("Recent decisions")
        _render_table(stats["recent"])


def _synthetic_baseline_notice(lang: str, real_j: int) -> str:
    if lang == "UR":
        if real_j <= 0:
            return (
                "صرف مصنوعی بنیادی ڈیٹا (قانونی انحصار کے لیے نہیں) — "
                "۰ اصل فیصلے لوڈ ہیں؛ تجزیہ صرف مصنوعی نمونوں پر مبنی ہے۔"
            )
        return (
            f"صرف مصنوعی بنیادی ڈیٹا (قانونی انحصار کے لیے نہیں) — "
            f"{real_j}/{config.REAL_JUDGMENT_MIN} اصل فیصلے موجود ہیں؛ {config.t(lang, 'synthetic_badge')}۔"
        )
    if real_j <= 0:
        return (
            "Synthetic-Only Baseline (Not for legal reliance) — "
            "0 real judgments loaded; estimates rely solely on synthetic bootstrap samples."
        )
    return (
        f"Synthetic-Only Baseline (Not for legal reliance) — "
        f"{real_j}/{config.REAL_JUDGMENT_MIN} real judgments loaded; {config.t(lang, 'synthetic_badge')}."
    )


def _render_sidebar(lang: str, ready_info: dict) -> None:
    with st.sidebar:
        st.markdown(f"## ⚖️ {config.t(lang, 'app_title')}.")
        st.caption("PAKISTAN LEGAL INTELLIGENCE")
        st.info("Pakistan jurisdiction only · Grounded in Pakistani statutes, courts, and procedure.")

        real_j = int(ready_info.get("real_judgments", 0))
        if real_j < config.REAL_JUDGMENT_MIN:
            st.warning(f"⚠️ {_synthetic_baseline_notice(lang, real_j)}")
            st.caption(config.t(lang, "synthetic_badge"))

        with st.expander("Verified source lookup", expanded=False):
            q = st.text_input("Citation, section, or judge name", key="verified_lookup_q")
            kind = st.selectbox("Record type", ["Any", "statute", "judgment"], key="verified_lookup_kind")
            if st.button("Lookup verified record", key="verified_lookup_btn"):
                res = verified_lookup(q, kind=None if kind == "Any" else kind)
                if res["found"]:
                    st.success(res["message"])
                    for rec in res["records"][:3]:
                        st.write(f"**{rec['title_or_citation']}** ({rec['record_type']})")
                else:
                    st.error(res["refusal_reason"] or config.t(lang, "not_found"))

        if st.button(config.t(lang, "reset"), key="sidebar_reset_btn", width="stretch"):
            _reset_session()
            st.rerun()


def _render_intake_stage(lang: str) -> None:
    st.subheader(config.t(lang, "step_intake"))
    lang_pref = "Urdu" if lang == "UR" else "English"

    col_left, col_right = st.columns([2, 1])

    with col_left:
        if st.button(
            "Load sample Pakistani case" if lang == "EN" else "نمونہ مقدمہ لوڈ کریں",
            key="load_sample_btn",
        ):
            st.session_state.case_text = _SAMPLE_CASES[lang]
            st.rerun()

        st.text_area(
            config.t(lang, "case_box_label"),
            key="case_text",
            height=200,
            help=config.t(lang, "case_box_help"),
        )

    with col_right:
        if voice_allowed(st.session_state.intake_locked):
            rec_audio = st.audio_input(config.t(lang, "voice_label"), key="voice_rec")
            up_audio = st.file_uploader(
                config.t(lang, "voice_label"),
                type=["wav", "mp3", "m4a", "ogg"],
                key="voice_up",
            )
            audio_blob = rec_audio or up_audio
            if audio_blob is not None:
                raw_bytes = audio_blob.getvalue()
                h = sha256_bytes(raw_bytes)
                if h not in st.session_state._seen_audio_hashes:
                    st.session_state._seen_audio_hashes.add(h)
                    fname = getattr(audio_blob, "name", None) or "recording.wav"
                    transcript, status = transcribe_audio(raw_bytes, fname, lang_pref)
                    if status == "ok":
                        st.session_state.voice_transcript = transcript
                        existing = (st.session_state.case_text or "").strip()
                        st.session_state.case_text = f"{existing}\n{transcript}".strip() if existing else transcript
                        st.success("Voice transcribed into editable case box.")
                        st.rerun()
                    elif status == "no_key":
                        st.warning(config.t(lang, "no_key_msg"))
                    else:
                        st.warning(f"Voice status: {status}")
        else:
            st.info(config.t(lang, "voice_locked_msg"))

        doc_file = st.file_uploader(
            config.t(lang, "upload_label"),
            type=["pdf", "png", "jpg", "jpeg", "webp"],
            key="doc_up",
        )
        if doc_file is not None:
            doc_bytes = doc_file.getvalue()
            dh = sha256_bytes(doc_bytes)
            if dh not in st.session_state._seen_doc_hashes:
                st.session_state._seen_doc_hashes.add(dh)
                extracted, method = extract_text_from_bytes(doc_bytes, doc_file.name, language_hint=lang_pref)
                if extracted.strip():
                    existing = (st.session_state.case_text or "").strip()
                    st.session_state.case_text = f"{existing}\n{extracted}".strip() if existing else extracted
                    st.success(f"Extracted via {method}")
                    st.rerun()
                else:
                    st.warning("Could not extract text (OCR requires Gemini key for scanned files).")

    can_submit = bool((st.session_state.case_text or "").strip())
    if st.button(
        config.t(lang, "submit_case"),
        type="primary",
        disabled=not can_submit,
        key="submit_case_btn",
    ):
        ctx, p_warnings = parse_case_text(
            st.session_state.case_text,
            voice_transcript=st.session_state.voice_transcript,
            language_preference=lang_pref,
        )
        st.session_state.ctx = ctx
        st.session_state.warnings = p_warnings
        st.session_state.intake_locked = True
        st.session_state.qa_index = 0
        st.session_state.stage = "role"
        st.rerun()


def _render_role_stage(lang: str) -> None:
    st.subheader(config.t(lang, "role_header"))
    # Voice strictly locked after intake submission
    if not voice_allowed(st.session_state.intake_locked):
        st.info(config.t(lang, "voice_locked_msg"))

    ctx: CaseContext = st.session_state.ctx
    role_map = config.ROLE_LABELS[lang]
    current_idx = config.ROLES.index(ctx.user_role) if ctx.user_role in config.ROLES else 0
    selected_role = st.selectbox(
        config.t(lang, "role_select"),
        options=list(config.ROLES),
        index=current_idx,
        format_func=lambda r: role_map.get(r, r),
        key="role_selectbox",
    )
    if selected_role != ctx.user_role:
        ctx.set_role(selected_role)
        st.session_state.ctx = ctx
        st.session_state.qa_index = 0

    questions = get_questions(selected_role, lang)
    idx = int(st.session_state.qa_index)

    if questions and idx < len(questions):
        q = questions[idx]
        st.markdown(f"**Q{idx + 1}/{len(questions)}:** {q['text']}")
        ans_val = ""
        if q["type"] == "yesno":
            yn = st.radio(
                config.t(lang, "answer_label"),
                options=["Yes", "No"],
                horizontal=True,
                key=f"qa_radio_{selected_role}_{q['question_id']}",
            )
            ans_val = "yes" if yn == "Yes" else "no"
        elif q["type"] == "choice" and q.get("choices"):
            ans_val = st.radio(
                config.t(lang, "answer_label"),
                options=q["choices"],
                key=f"qa_choice_{selected_role}_{q['question_id']}",
            )
        else:
            ans_val = st.text_input(
                config.t(lang, "answer_label"),
                key=f"qa_input_{selected_role}_{q['question_id']}",
            )

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button(config.t(lang, "next_question"), type="primary", key="next_q_btn"):
                apply_answer(ctx, q["question_id"], ans_val, lang=lang)
                st.session_state.ctx = ctx
                st.session_state.qa_index = idx + 1
                st.rerun()
        with c2:
            if st.button("Skip to analysis", key="skip_q_btn"):
                st.session_state.qa_index = len(questions)
                st.rerun()
    else:
        st.success("Role context ready.")

    if idx >= len(questions) or not questions:
        if st.button(config.t(lang, "analyze"), type="primary", key="analyze_btn"):
            st.session_state.bundle = None
            st.session_state.draft_path = None
            st.session_state.stage = "analysis"
            st.rerun()


def _render_analysis_stage(lang: str, ready_info: dict) -> None:
    st.subheader(config.t(lang, "analysis_header"))
    ctx: CaseContext = st.session_state.ctx

    if st.session_state.bundle is None:
        with st.spinner("Running Pakistani legal analysis..."):
            bundle, a_warnings = run_analysis(ctx, generate_draft=False)
            st.session_state.bundle = bundle
            st.session_state.warnings = list(dict.fromkeys([*st.session_state.warnings, *a_warnings]))

    bundle: AnalysisBundle = st.session_state.bundle
    pred = bundle.prediction

    real_j = int(ready_info.get("real_judgments", 0))
    if real_j < config.REAL_JUDGMENT_MIN:
        st.warning(f"⚠️ {_synthetic_baseline_notice(lang, real_j)} · {config.t(lang, 'synthetic_badge')}")

    if st.session_state.warnings:
        with st.expander("Warnings / Fallback notices", expanded=False):
            for w in st.session_state.warnings:
                st.write(f"- {w}")

    # Top KPI row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(config.t(lang, "win_prob"), f"{pred.win_probability_pct:.1f}%")
    m2.metric(config.t(lang, "confidence"), pred.confidence_tier)
    m3.metric(config.t(lang, "bench_win"), f"{pred.bench_win_rate_pct:.1f}%")
    m4.metric(config.t(lang, "bench_avg_months"), f"{pred.bench_avg_months:.1f}")

    col_shap, col_whatif = st.columns([3, 2])
    with col_shap:
        st.markdown(f"### {config.t(lang, 'shap_header')}")
        if pred.shap_drivers:
            sorted_drivers = sorted(
                pred.shap_drivers,
                key=lambda r: r["impact_pct"] if r["direction"] == "increases" else -r["impact_pct"],
            )
            signed_vals = [
                r["impact_pct"] if r["direction"] == "increases" else -r["impact_pct"]
                for r in sorted_drivers
            ]
            colors = [
                "#0B6E4F" if r["direction"] == "increases" else "#DC2626"
                for r in sorted_drivers
            ]
            fig_shap = go.Figure(
                go.Bar(
                    x=signed_vals,
                    y=[r["feature"] for r in sorted_drivers],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_shap.update_layout(
                height=300,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="Relative impact (%)",
                showlegend=False,
            )
            st.plotly_chart(fig_shap, width="stretch", key="shap_bar_chart")

    with col_whatif:
        st.markdown(f"### {config.t(lang, 'what_if_header')}")
        for item in pred.what_if_improvements:
            st.write(f"- {item}")

# Matched statutes
lang = st.session_state.get("lang", "en")
st.markdown(f"### {config.t(lang, 'statutes_header')}")
matched_statutes = (
    getattr(bundle, "matched_statutes", None)
    if "bundle" in locals() or "bundle" in globals()
    else None
)
if matched_statutes:    
    statute_rows = [
        {
            "title_or_citation": s.get("title_or_citation"),
            "relevance_note": s.get("relevance_note"),
            "score": s.get("score"),
        }
        for s in matched_statutes
    ]

    non_applicable_phrases = (
        "does not apply",
        "generally not applicable",
        "not applicable",
    )
    filtered_rows = [
        r
        for r in statute_rows
        if not any(
            phrase in str(r.get("relevance_note") or "").lower()
            for phrase in non_applicable_phrases
        )
    ]

    show_all_statutes = st.checkbox(
        "Show non-applicable statutes",
        value=False,
        key="show_non_applicable_statutes",
    )

    rows_to_render = statute_rows if show_all_statutes else filtered_rows
    if rows_to_render:
        _render_table(rows_to_render)
    else:
        st.info(
            "No directly applicable statutes matched; toggle above to view all."
        )
else:
    st.info(config.t(lang, "not_found"))
    
# Precedents & timeline
st.markdown(f"### {config.t(lang, 'precedents_header')}")
precedent_timeline = (
    getattr(bundle, "precedent_timeline", None)
    if "bundle" in locals() or "bundle" in globals()
    else None
)
if precedent_timeline:
    cols = (
        "citation",
        "city",
        "court",
        "date_filed",
        "date_decided",
        "duration_months",
        "judge_or_bench",
        "judge_decision",
        "outcome",
    )
    prec_rows = [
        {**{c: p.get(c) for c in cols}, "Synthetic": bool(p.get("is_synthetic"))}
        for p in precedent_timeline
    ]
    _render_table(prec_rows)
else:
    st.info(config.t(lang, "not_found"))

st.markdown(f"### {config.t(lang, 'timeline_header')}")
dated = [
    p
    for p in (precedent_timeline or [])
    if p.get("date_filed") and p.get("date_decided")
]
if dated:
    fig_tl = go.Figure()
    outcome_colors = {"Won": "#0B6E4F", "Lost/Dismissed": "#DC2626", "Undetermined": "#64748B"}
    for p in dated:
        col = outcome_colors.get(p.get("outcome", "Undetermined"), "#64748B")
        fig_tl.add_trace(
            go.Scatter(
                x=[p["date_filed"], p["date_decided"]],
                y=[p["citation"], p["citation"]],
                mode="lines+markers",
                name=p.get("outcome", ""),
                line=dict(color=col, width=6),
                marker=dict(color=col, size=8),
                showlegend=False,
            )
        )
    fig_tl.update_yaxes(autorange="reversed")
    fig_tl.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_tl, width="stretch", key="precedent_timeline_chart")
else:        st.info(config.t(lang, "not_found"))

    # Adversarial debate
st.markdown(f"### {config.t(lang, 'debate_header')}")
adversarial_debate = (
    getattr(bundle, "adversarial_debate", None)
    if "bundle" in locals() or "bundle" in globals()
    else None
) or []
for i, item in enumerate(adversarial_debate):
    with st.expander(f"{i + 1}. {item.get('issue', 'Issue')}", expanded=(i == 0)):
        st.markdown(f"**Opposing attack:** {item.get('opposing_attack', '')}")
        st.markdown(f"**Cross-examination question:** {item.get('cross_exam_question', '')}")
        st.markdown(f"**Defense rebuttal:** {item.get('defense_rebuttal', '')}")
    # Advocate-only drafting block
    st.markdown(f"### {config.t(lang, 'draft_header')}")
    if ctx.is_advocate:
        default_dt = select_draft_type(ctx)
        dt_idx = config.DRAFT_TYPES.index(default_dt) if default_dt in config.DRAFT_TYPES else 0
        chosen_dt = st.selectbox(
            "Draft type",
            options=list(config.DRAFT_TYPES),
            index=dt_idx,
            key="draft_type_select",
        )
        if st.button(config.t(lang, "draft_button"), type="primary", key="generate_draft_btn"):
            path = generate_draft(bundle, draft_type=chosen_dt)
            bundle.draft_docx_path = path
            st.session_state.bundle = bundle
            st.session_state.draft_path = path
            st.success("Preliminary Word draft generated for advocate review.")

        if st.session_state.draft_path and Path(st.session_state.draft_path).exists():
            dpath = Path(st.session_state.draft_path)
            st.download_button(
                config.t(lang, "download_draft"),
                data=dpath.read_bytes(),
                file_name=dpath.name,
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                key="download_docx_btn",
            )
    else:
        st.info(config.t(lang, "draft_locked"))


def main() -> None:
    _init_state()
    ready_info = _ready()

    h_left, h_right = st.columns([5, 1])
    with h_left:
        st.title(f"⚖️ {config.t(st.session_state.lang, 'app_title')}")
        st.caption(config.t(st.session_state.lang, "tagline"))
    with h_right:
        st.radio("EN / اردو", list(config.UI_LANGS), horizontal=True, key="lang")

    lang = st.session_state.lang
    _inject_rtl_if_urdu(lang)
    st.info(config.DISCLAIMER[lang])
    real_j = int(ready_info.get("real_judgments", 0))
    if real_j < config.REAL_JUDGMENT_MIN:
        st.warning(f"⚠️ {_synthetic_baseline_notice(lang, real_j)}")

    if ready_info.get("warnings"):
        with st.expander("System startup notices", expanded=False):
            for w in ready_info["warnings"]:
                st.write(f"- {w}")

    _render_sidebar(lang, ready_info)

    # Stepper banner
    s1, s2, s3 = st.columns(3)
    stage = st.session_state.stage
    s1.markdown(f"{'🟢' if stage == 'intake' else '✅'} **{config.t(lang, 'step_intake')}**")
    s2.markdown(f"{'🟢' if stage == 'role' else ('✅' if stage == 'analysis' else '⚪')} **{config.t(lang, 'role_header')}**")
    s3.markdown(f"{'🟢' if stage == 'analysis' else '⚪'} **{config.t(lang, 'analysis_header')}**")
    st.divider()

    try:
        if stage == "intake":
            _render_intake_stage(lang)
        elif stage == "role":
            _render_role_stage(lang)
        elif stage == "analysis":
            _render_analysis_stage(lang, ready_info)
    except Exception as exc:
        st.error(f"{config.t(lang, 'error_generic')} ({exc})")

    st.divider()
    _render_live_analytics(lang)


if __name__ == "__main__":
    main()

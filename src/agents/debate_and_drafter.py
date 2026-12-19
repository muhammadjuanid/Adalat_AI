from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement

from src import config
from src.intake.role_interviewer import resolve_side
from src.llm_clients import gemini_generate_json, gemini_generate_text, groq_chat_json, groq_chat_text
from src.schemas import AnalysisBundle, CaseContext, PredictionOutput

logger = config.get_logger(__name__)

_DEBATE_KEYS = ("issue", "opposing_attack", "cross_exam_question", "defense_rebuttal")


def _norm_cit(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def build_allowed_citations(
    statutes: list[dict[str, Any]], precedents: list[dict[str, Any]]
) -> set[str]:
    """Build normalized allow-list of verified citations from matched statutes and non-synthetic precedents."""
    allowed: set[str] = set()
    for s in statutes or []:
        title = str(s.get("title_or_citation") or "")
        if title:
            allowed.add(_norm_cit(title))
            for m in config.CITATION_REGEX.finditer(title):
                allowed.add(_norm_cit(m.group(0)))
        for law in s.get("applicable_laws") or []:
            if law:
                allowed.add(_norm_cit(str(law)))
    for p in precedents or []:
        rid = str(p.get("record_id") or "")
        if rid.startswith("SYN-") or p.get("is_synthetic"):
            continue
        cit = str(p.get("citation") or "")
        if cit and cit != config.NOT_FOUND:
            allowed.add(_norm_cit(cit))
            for m in config.CITATION_REGEX.finditer(cit):
                allowed.add(_norm_cit(m.group(0)))
    return allowed


def scrub_citations(text: str, allowed: set[str]) -> str:
    """Replace any unverified reporter citation outside the allowed set."""
    if not text:
        return ""
    norm_allowed = {_norm_cit(a) for a in allowed if a}

    def _repl(match: re.Match[str]) -> str:
        tok = _norm_cit(match.group(0))
        if tok in norm_allowed:
            return match.group(0)
        return "[citation removed: not in verified database]"

    return config.CITATION_REGEX.sub(_repl, text)


def deterministic_debate(
    ctx: CaseContext, statutes: list[dict[str, Any]], precedents: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Build 3 to 5 deterministic adversarial debate items from verified statutes and flags."""
    items: list[dict[str, str]] = []
    ev_str = ", ".join(ctx.existing_evidence[:3]) if ctx.existing_evidence else "the evidence to be produced"

    for s in statutes[:3]:
        title = str(s.get("title_or_citation") or "Applicable Pakistani Provision")
        heading = title.split("—")[-1].strip() if "—" in title else title
        items.append(
            {
                "issue": heading,
                "opposing_attack": f"The opposing side may argue that {heading} is not satisfied on the available evidence.",
                "cross_exam_question": f"Which document or witness proves each ingredient of {heading}?",
                "defense_rebuttal": f"Rely on {ev_str} and the statutory text of {title}.",
            }
        )

    if not ctx.within_limitation_period:
        items.append(
            {
                "issue": "Limitation Act bar",
                "opposing_attack": "The opposing side may contend the claim or application is time-barred under the Limitation Act 1908.",
                "cross_exam_question": "On what exact date did the cause of action accrue and when was the matter filed?",
                "defense_rebuttal": "Establish continuing cause of action, acknowledgment, or condonation grounds strictly supported by dated records.",
            }
        )

    if ctx.procedural_defect_flag:
        items.append(
            {
                "issue": "Maintainability and jurisdiction",
                "opposing_attack": "The opposing side may seek dismissal or rejection for want of jurisdiction, improper verification, or procedural defect.",
                "cross_exam_question": "Does the chosen forum have pecuniary and territorial jurisdiction and is verification compliant with CPC?",
                "defense_rebuttal": "Cure technical verification defects if permissible or demonstrate territorial/subject-matter jurisdiction on record.",
            }
        )

    fallbacks = [
        {
            "issue": "Burden of proof and documentary admissibility",
            "opposing_attack": "The opposing counsel may object under Qanun-e-Shahadat Order 1984 that unattested or photocopy documents are inadmissible.",
            "cross_exam_question": "Are the originals available and can two attesting witnesses confirm execution where required?",
            "defense_rebuttal": f"Produce primary originals or certified copies and corroborate with {ev_str}.",
        },
        {
            "issue": "Forum jurisdiction and cause of action",
            "opposing_attack": "The opposing side may challenge whether the facts disclose a valid cause of action before this forum.",
            "cross_exam_question": "Which specific obligation was breached within the territorial limits of this court?",
            "defense_rebuttal": "Point to the specific transaction, location, and statutory forum competence.",
        },
        {
            "issue": "Proportionality of relief sought",
            "opposing_attack": "The opposing side may argue the relief or quantum claimed is excessive or unsupported by calculation.",
            "cross_exam_question": "How is the exact PKR figure or interim relief substantiated by contemporaneous records?",
            "defense_rebuttal": "Present an itemised breakdown tied to receipts, bank statements, and statutory entitlement.",
        },
    ]

    for fb in fallbacks:
        if len(items) >= 3:
            break
        items.append(fb)

    return items[:5]


def generate_debate(
    ctx: CaseContext,
    statutes: list[dict[str, Any]],
    precedents: list[dict[str, Any]],
    prediction: PredictionOutput,
    warnings: list[str],
) -> list[dict[str, str]]:
    """Generate 3-5 adversarial debate items via Groq -> Gemini -> deterministic fallback."""
    allowed = build_allowed_citations(statutes, precedents)
    side = resolve_side(ctx)
    ctx_summary = ctx.model_dump(exclude={"raw_input_text"})
    ctx_summary["raw_input_text_snippet"] = ctx.raw_input_text[:3000]

    payload = {
        "user_side": side,
        "case": ctx_summary,
        "statutes": [
            {"title": s.get("title_or_citation"), "summary": s.get("case_summary")}
            for s in statutes[:8]
        ],
        "precedents": [
            {
                "citation": "illustrative sample" if p.get("is_synthetic") else p.get("citation"),
                "outcome": p.get("outcome"),
                "duration_months": p.get("duration_months"),
            }
            for p in precedents[:6]
        ],
        "prediction": {
            "win_probability_pct": prediction.win_probability_pct,
            "shap_drivers": prediction.shap_drivers,
        },
    }

    system_prompt = (
        "You are an adversarial legal analyst for Pakistani courts. Use ONLY the supplied statutes and precedents. "
        "Output a JSON object {\"items\":[{\"issue\",\"opposing_attack\",\"cross_exam_question\",\"defense_rebuttal\"}]} "
        "with 3 to 5 items. Argue against the user's position in opposing_attack and supply defense_rebuttal for the user's side. "
        "Never invent case citations, case numbers, dates or judge names."
    )
    user_prompt = f"Analyze this Pakistani case context as JSON:\n{json.dumps(payload, ensure_ascii=False)}"

    raw_items: list[Any] | None = None
    res = groq_chat_json(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    )
    if isinstance(res, dict) and isinstance(res.get("items"), list):
        raw_items = res["items"]
    elif isinstance(res, list):
        raw_items = res

    if raw_items is None:
        res_g = gemini_generate_json(f"{system_prompt}\n\n{user_prompt}")
        if isinstance(res_g, dict) and isinstance(res_g.get("items"), list):
            raw_items = res_g["items"]
        elif isinstance(res_g, list):
            raw_items = res_g

    valid: list[dict[str, str]] = []
    if raw_items:
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            cleaned = {}
            ok = True
            for k in _DEBATE_KEYS:
                val = str(it.get(k) or "").strip()
                if not val:
                    ok = False
                    break
                cleaned[k] = scrub_citations(val, allowed)
            if ok:
                valid.append(cleaned)
            if len(valid) >= 5:
                break

    if len(valid) < 3:
        if not valid:
            warnings.append("LLM debate unavailable; used deterministic adversarial analysis.")
        det = deterministic_debate(ctx, statutes, precedents)
        for d in det:
            if len(valid) >= 3:
                break
            valid.append({k: scrub_citations(v, allowed) for k, v in d.items()})

    return valid[:5]


def select_draft_type(ctx: CaseContext) -> str:
    """Select default Pakistani court draft type from category, side, and facts."""
    facts_text = " ".join([ctx.raw_input_text] + ctx.key_facts).lower()
    if "notice" in facts_text and any(
        phrase in facts_text for phrase in ("no suit", "not yet filed", "before filing", "legal notice")
    ):
        if "suit filed" not in facts_text and "plaint filed" not in facts_text:
            return "Legal Notice"

    cat = ctx.case_category
    side = resolve_side(ctx)
    if cat == "Tax":
        return "Tax Appeal Memorandum"
    if cat == "Family":
        return "Family Petition"
    if cat == "Criminal":
        return "Bail Application" if side == "primary" else "General Legal Memorandum"
    return "Plaint" if side == "primary" else "Written Statement"


def _default_prayer(draft_type: str) -> str:
    prayers = {
        "Bail Application": "It is therefore respectfully prayed that the petitioner/accused be admitted to bail on such terms as this Hon'ble Court deems fit.",
        "Plaint": "It is therefore respectfully prayed that this Hon'ble Court may graciously pass a decree in favour of the Plaintiff for the relief claimed with costs.",
        "Written Statement": "It is therefore respectfully prayed that the suit of the Plaintiff be dismissed with costs as being non-maintainable and devoid of merit.",
        "Legal Notice": "You are hereby called upon to comply with the lawful demand within 15 days of receipt of this notice, failing which appropriate legal proceedings shall be initiated at your risk and cost.",
        "Tax Appeal Memorandum": "It is respectfully prayed that the impugned order be set aside/modified in accordance with law and the appeal be allowed.",
        "Family Petition": "It is respectfully prayed that the Family Court may grant the statutory relief sought in the interest of justice and welfare.",
    }
    return prayers.get(
        draft_type,
        "It is respectfully prayed that appropriate relief be granted in accordance with Pakistani law.",
    )


def _set_rtl_paragraph(paragraph: Any) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    pPr.append(bidi)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in paragraph.runs:
        run.font.name = "Jameel Noori Nastaleeq"


def build_docx(bundle: AnalysisBundle, draft_type: str, out_path: Path | str) -> None:
    """Build a structured preliminary .docx legal draft strictly from verified inputs."""
    ctx = bundle.case_context
    allowed = build_allowed_citations(bundle.matched_statutes, bundle.precedent_timeline)

    document = docx.Document()
    for section in document.sections:
        header = section.header
        hp = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
        hp.text = "DRAFT FOR ADVOCATE REVIEW - AI-generated"
        footer = section.footer
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        fp.text = config.DISCLAIMER["EN"]

    court_line = f"IN THE {ctx.court_jurisdiction.upper()}"
    if ctx.city and ctx.city != config.UNKNOWN:
        court_line += f", AT {ctx.city.upper()}"
    document.add_heading(court_line, level=1)
    document.add_heading(draft_type, level=0)

    # Parties
    document.add_heading("Parties", level=2)
    parties_text = config.NOT_PROVIDED
    for qa in ctx.role_qa_pairs:
        if "part" in (qa.get("question") or "").lower() and qa.get("answer"):
            parties_text = qa["answer"]
            break
    document.add_paragraph(parties_text)

    # Facts
    document.add_heading("Facts", level=2)
    facts = ctx.key_facts if ctx.key_facts else ([ctx.raw_input_text[:800]] if ctx.raw_input_text else [config.NOT_PROVIDED])
    for idx, f in enumerate(facts, 1):
        document.add_paragraph(f"{idx}. {f}")

    # Applicable Law
    document.add_heading("Applicable Law", level=2)
    if bundle.matched_statutes:
        for st_item in bundle.matched_statutes:
            title = st_item.get("title_or_citation") or ""
            note = st_item.get("relevance_note") or ""
            document.add_paragraph(f"- {title}: {note}")
    else:
        document.add_paragraph(config.NOT_FOUND)

    # Verified Non-Synthetic Precedents (only if non-synthetic exist)
    real_precs = [
        p for p in bundle.precedent_timeline if not p.get("is_synthetic") and p.get("citation") != config.NOT_FOUND
    ]
    if real_precs:
        document.add_heading("Verified Precedents", level=2)
        for p in real_precs[:5]:
            document.add_paragraph(
                f"- {p['citation']} ({p['court']}, {p['city']}) — {p['outcome']}"
            )

    # Grounds
    document.add_heading("Grounds", level=2)
    grounds: list[str] = []
    if bundle.matched_statutes:
        stat_text = json.dumps(
            [{"title": s.get("title_or_citation"), "summary": s.get("case_summary")} for s in bundle.matched_statutes[:6]],
            ensure_ascii=False,
        )
        g_prompt = (
            "Draft 3 to 5 concise numbered legal grounds for a Pakistani "
            f"{draft_type} using ONLY the supplied statutes and facts. "
            "Never invent citations, case numbers, or dates.\n\n"
            f"FACTS: {json.dumps(facts, ensure_ascii=False)}\nSTATUTES: {stat_text}"
        )
        llm_grounds = gemini_generate_text(g_prompt) or groq_chat_text(
            [{"role": "user", "content": g_prompt}]
        )
        if llm_grounds:
            for line in llm_grounds.splitlines():
                ln = line.strip()
                if ln:
                    grounds.append(scrub_citations(ln, allowed))

    if not grounds:
        if bundle.matched_statutes:
            for idx, s in enumerate(bundle.matched_statutes[:5], 1):
                grounds.append(
                    f"{idx}. That the matter squarely attracts {s.get('title_or_citation')} in light of the facts stated above."
                )
        else:
            grounds.append("1. That the petitioner/party has a prima facie arguable case on the facts and record.")

    for g in grounds:
        document.add_paragraph(g)

    # Prayer
    document.add_heading("Prayer", level=2)
    document.add_paragraph(_default_prayer(draft_type))

    # Verification
    document.add_heading("Verification", level=2)
    document.add_paragraph(
        "Verified on solemn affirmation that the contents of the above paragraphs are true and correct to the best of knowledge and belief, and nothing material has been concealed."
    )

    # Signature block
    side = resolve_side(ctx)
    party_lbl = "Petitioner / Plaintiff" if side == "primary" else "Respondent / Defendant"
    document.add_paragraph(f"\nAdvocate for the {party_lbl}")
    document.add_paragraph(f"Name: {config.NOT_PROVIDED}")
    document.add_paragraph(f"Enrolment No.: {config.NOT_PROVIDED}")

    # Optional Urdu Summary
    if ctx.language_preference == "Urdu":
        u_prompt = (
            "Translate the following brief legal case facts into formal Urdu (2-4 sentences). "
            "Do not add new facts or citations.\n\n" + " ".join(facts[:5])
        )
        ur_summary = gemini_generate_text(u_prompt) or groq_chat_text(
            [{"role": "user", "content": u_prompt}]
        )
        if ur_summary:
            document.add_heading("Urdu Summary", level=2)
            p_ur = document.add_paragraph(scrub_citations(ur_summary, allowed))
            _set_rtl_paragraph(p_ur)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(out))
    if not out.exists() or out.stat().st_size <= 0:
        raise IOError(f"Failed to write non-empty draft file at {out}")


def generate_draft(bundle: AnalysisBundle, draft_type: str | None = None) -> str:
    """Generate a .docx draft strictly gated to Advocate / Lawyer role."""
    if not bundle.case_context.is_advocate:
        raise PermissionError("Drafting is available only to the Advocate / Lawyer role.")

    config.ensure_dirs()
    chosen_type = draft_type if draft_type in config.DRAFT_TYPES else select_draft_type(bundle.case_context)
    slug = re.sub(r"[^a-z0-9]+", "_", chosen_type.lower()).strip("_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = config.GENERATED_DRAFTS_DIR / f"{bundle.case_context.case_id}_{slug}_{ts}.docx"
    build_docx(bundle, chosen_type, out_path)
    return str(out_path)

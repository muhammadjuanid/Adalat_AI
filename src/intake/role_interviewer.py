from __future__ import annotations

from typing import Literal

from src import config
from src.intake.voice_and_parser import parse_amount_pkr
from src.schemas import CaseContext


def get_questions(role: str, lang: str = "EN") -> list[dict]:
    """Return role-specific typed follow-up questions in EN or UR."""
    items = config.ROLE_QUESTIONS.get(role, [])
    text_key = "text_ur" if lang == "UR" else "text_en"
    return [
        {
            "question_id": q["question_id"],
            "text": q[text_key],
            "type": q["type"],
            "maps_to": q["maps_to"],
            "choices": q.get("choices"),
        }
        for q in items
    ]


def parse_yes_no(answer: str) -> bool | None:
    """Parse English, Urdu, and Roman-Urdu yes/no answers."""
    if answer is None:
        return None
    s = str(answer).strip().lower()
    if s in {"yes", "y", "ہاں", "haan", "han", "true", "1"}:
        return True
    if s in {"no", "n", "نہیں", "nahi", "nahin", "false", "0"}:
        return False
    return None


def apply_answer(
    ctx: CaseContext, question_id: str, answer: str, lang: str = "EN"
) -> CaseContext:
    """Record a typed Q&A answer on ctx and map structured updates onto CaseContext."""
    ans_str = "" if answer is None else str(answer).strip()
    q_meta = None
    for q_list in config.ROLE_QUESTIONS.values():
        for q in q_list:
            if q["question_id"] == question_id:
                q_meta = q
                break
        if q_meta:
            break

    q_text = ""
    if q_meta:
        q_text = q_meta["text_ur"] if lang == "UR" else q_meta["text_en"]

    pair = {"question_id": question_id, "question": q_text, "answer": ans_str}
    ctx.role_qa_pairs = [p for p in ctx.role_qa_pairs if p.get("question_id") != question_id]
    ctx.role_qa_pairs.append(pair)

    if not q_meta or not ans_str:
        return ctx

    maps_to = q_meta.get("maps_to")
    q_type = q_meta.get("type")

    if maps_to == "key_facts" and q_type == "text":
        if ans_str not in ctx.key_facts:
            ctx.key_facts.append(ans_str)
    elif maps_to == "existing_evidence" and q_type == "text":
        if ans_str not in ctx.existing_evidence:
            ctx.existing_evidence.append(ans_str)
    elif maps_to == "within_limitation_period" and q_type == "yesno":
        yn = parse_yes_no(ans_str)
        if yn is not None:
            # d3 asks if filed AFTER time limit -> yes means NOT within limitation
            ctx.within_limitation_period = (not yn) if question_id == "d3" else yn
    elif maps_to == "procedural_defect_flag" and q_type == "yesno":
        yn = parse_yes_no(ans_str)
        if yn is not None:
            ctx.procedural_defect_flag = yn
    elif maps_to == "disputed_amount_pkr" and q_type == "amount":
        amt = parse_amount_pkr(ans_str)
        if amt is None:
            # Also try plain numeric string (e.g., "500000")
            try:
                raw_num = float(ans_str.replace(",", ""))
                if raw_num >= 0:
                    amt = raw_num
            except ValueError:
                amt = None
        if amt is not None:
            ctx.disputed_amount_pkr = amt

    return ctx


def resolve_side(ctx: CaseContext) -> Literal["primary", "opposing"]:
    """Determine whether the user stands on the primary or opposing party side."""
    is_criminal = ctx.case_category == "Criminal"
    role = ctx.user_role

    if role == config.ROLE_DEFENDANT:
        return "primary" if is_criminal else "opposing"
    if role == config.ROLE_PLAINTIFF:
        return "opposing" if is_criminal else "primary"
    if role == config.ROLE_ADVOCATE:
        a2_ans = ""
        for p in ctx.role_qa_pairs:
            if p.get("question_id") == "a2":
                a2_ans = (p.get("answer") or "").strip()
                break
        if a2_ans.startswith("Defendant"):
            return "primary" if is_criminal else "opposing"
        if a2_ans.startswith("Plaintiff"):
            return "opposing" if is_criminal else "primary"
        return "primary"
    return "primary"


def is_primary_party_side(ctx: CaseContext) -> bool:
    """Convenience boolean wrapper for resolve_side(ctx) == 'primary'."""
    return resolve_side(ctx) == "primary"


def voice_allowed(intake_locked: bool) -> bool:
    """Voice input is strictly allowed only before initial intake is locked."""
    return not intake_locked

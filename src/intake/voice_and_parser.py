from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from src import config
from src.llm_clients import gemini_generate_json, groq_transcribe
from src.schemas import CaseContext

logger = config.get_logger(__name__)

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_MULTIPLIERS = {
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "لاکھ": 1e5,
    "crore": 1e7,
    "crores": 1e7,
    "کروڑ": 1e7,
    "million": 1e6,
    "billion": 1e9,
}

_ACT_MAP = {
    "ppc": "PPC",
    "pakistan penal code": "PPC",
    "crpc": "CrPC",
    "cr.p.c": "CrPC",
    "cpc": "CPC",
    "c.p.c": "CPC",
    "contract act": "Contract Act",
    "tpa": "TPA",
    "transfer of property act": "TPA",
    "sra": "SRA",
    "specific relief act": "SRA",
    "ito": "ITO",
    "income tax ordinance": "ITO",
    "sta": "STA",
    "sales tax act": "STA",
    "qso": "QSO",
    "qanun-e-shahadat": "QSO",
    "fca": "FCA",
    "family courts act": "FCA",
    "limitation act": "Limitation Act",
    "registration act": "Registration Act",
    "mflo": "MFLO",
    "dmma": "DMMA",
    "gwa": "GWA",
}


class ExtractedCase(BaseModel):
    city: str = config.UNKNOWN
    court_jurisdiction: str = config.UNKNOWN
    case_category: str = "Civil"
    extracted_sections: List[str] = Field(default_factory=list)
    disputed_amount_pkr: Optional[float] = None
    key_facts: List[str] = Field(default_factory=list)
    existing_evidence: List[str] = Field(default_factory=list)
    within_limitation_period: bool = True
    procedural_defect_flag: bool = False


def transcribe_audio(
    audio_bytes: bytes, filename: str, language_preference: str = "English"
) -> tuple[str, str]:
    """Transcribe first-entry audio via Groq Whisper. Never raises."""
    ext = Path(filename or "").suffix.lower()
    if ext not in config.SUPPORTED_AUDIO_EXT:
        return "", "unsupported_format"
    if len(audio_bytes) > config.MAX_AUDIO_BYTES:
        return "", "too_large"
    settings = config.get_settings()
    if not settings.has_groq:
        return "", "no_key"
    lang_code = {"Urdu": "ur", "Roman Urdu": "ur", "English": "en"}.get(language_preference, "en")
    try:
        txt = groq_transcribe(
            audio_bytes,
            filename,
            language=lang_code,
            prompt="Pakistani legal case description in Urdu or English.",
        )
        if txt is None:
            return "", "error:transcription_failed"
        cleaned = txt.strip()
        if not cleaned:
            return "", "empty"
        return cleaned, "ok"
    except Exception as exc:
        logger.warning("transcribe_audio error: %s", exc)
        return "", f"error:{exc}"


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic and Eastern Arabic-Indic digits to ASCII 0-9."""
    return (text or "").translate(_ARABIC_INDIC)


def parse_amount_pkr(text: str) -> float | None:
    """Parse the largest PKR monetary amount from English/Urdu/Roman-Urdu text."""
    if not text:
        return None
    norm = normalize_digits(text).lower()
    amounts: list[float] = []

    p1 = re.compile(
        r"(?:pkr|rs\.?|rupees|روپے)\s*([\d,]+(?:\.\d+)?)\s*(crore|crores|کروڑ|lakh|lakhs|lac|لاکھ|million|billion)?"
    )
    for m in p1.finditer(norm):
        try:
            val = float(m.group(1).replace(",", ""))
            mult = _MULTIPLIERS.get((m.group(2) or "").strip(), 1.0)
            amounts.append(val * mult)
        except ValueError:
            continue

    p2 = re.compile(
        r"([\d,]+(?:\.\d+)?)\s*(crore|crores|کروڑ|lakh|lakhs|lac|لاکھ|million|billion)\s*(?:pkr|rs\.?|rupees|روپے)?"
    )
    for m in p2.finditer(norm):
        try:
            val = float(m.group(1).replace(",", ""))
            mult = _MULTIPLIERS.get((m.group(2) or "").strip(), 1.0)
            amounts.append(val * mult)
        except ValueError:
            continue

    p3 = re.compile(r"([\d,]+(?:\.\d+)?)\s*روپے")
    for m in p3.finditer(norm):
        try:
            amounts.append(float(m.group(1).replace(",", "")))
        except ValueError:
            continue

    return max(amounts) if amounts else None


def extract_sections(text: str) -> list[str]:
    """Extract canonical '<ActShort> s.<n>' citations preserving order."""
    if not text:
        return []
    norm = normalize_digits(text)
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        if val not in seen:
            seen.add(val)
            out.append(val)

    pat_sec = re.compile(
        r"(?i)\b(?:section|sec\.?|s\.)\s*(\d+[A-Za-z\-]*(?:\(\d+\))?)\s*(?:of\s+(?:the\s+)?)?"
        r"(PPC|Pakistan Penal Code|CrPC|Cr\.P\.C|CPC|C\.P\.C|Contract Act|TPA|Transfer of Property Act|"
        r"SRA|Specific Relief Act|ITO|Income Tax Ordinance|STA|Sales Tax Act|QSO|Qanun-e-Shahadat|"
        r"FCA|Family Courts Act|Limitation Act|Registration Act|MFLO|DMMA|GWA)\b"
    )
    for m in pat_sec.finditer(norm):
        act = _ACT_MAP.get(m.group(2).lower().strip())
        if act:
            _add(f"{act} s.{m.group(1)}")

    pat_order = re.compile(r"(?i)\b(?:order|o\.)\s*([IVXL]+)\s*(?:rule|r\.)\s*(\d+)")
    for m in pat_order.finditer(norm):
        _add(f"CPC s.O.{m.group(1).upper()} R.{m.group(2)}")

    if re.search(r"\b489-?F\b", norm, re.I):
        _add("PPC s.489-F")

    return out


def guess_category(text: str) -> str:
    """Keyword-score Pakistani legal categories; defaults to 'Civil'."""
    if not text:
        return "Civil"
    lower = text.lower()
    kw_map = {
        "Criminal": ["fir", "bail", "accused", "ppc", "crpc", "murder", "theft", "489-f", "489f", "bounced", "cheque", "arrest", "challan", "ضمانت", "ملزم", "ایف آئی آر", "چیک"],
        "Property": ["property", "land", "sale deed", "possession", "registry", "fard", "immovable", "plot", "tenant", "eviction", "tpa", "جائیداد", "ملکیت", "فرد", "رجسٹری"],
        "Tax": ["tax", "atir", "fbr", "assessment", "sales tax", "income tax", "ito", "sta", "audit", "inland revenue"],
        "Family": ["marriage", "khula", "talaq", "dower", "haq mehr", "maintenance", "custody", "family court", "mflo", "nikah", "نکاح", "طلاق", "خلع", "نان نفقہ"],
        "Business/Contract": ["contract", "agreement", "breach", "company", "invoice", "partnership", "business", "negotiable", "معاہدہ"],
        "Civil": ["plaint", "suit", "injunction", "declaration", "civil", "cpc", "decree", "damages", "دعویٰ"],
    }
    scores = {cat: sum(1 for kw in kws if (kw in text if not kw.isascii() else re.search(r"\b" + re.escape(kw) + r"\b", lower) is not None)) for cat, kws in kw_map.items()}
    best_cat, best_score = max(scores.items(), key=lambda kv: kv[1])
    return best_cat if best_score > 0 else "Civil"


def detect_city(text: str) -> str:
    """Detect a Pakistani city from CITIES or CITY_ALIASES; returns UNKNOWN if none."""
    if not text:
        return config.UNKNOWN
    lower = text.lower()
    for city in config.CITIES:
        if re.search(r"\b" + re.escape(city.lower()) + r"\b", lower):
            return city
    for alias, canon in config.CITY_ALIASES.items():
        if alias in text:
            return canon
    return config.UNKNOWN


def resolve_court(text: str, city: str, category: str) -> str:
    """Resolve Pakistani court or forum from text keywords, city, and category."""
    lower = (text or "").lower()
    for kw, canon in config.COURT_KEYWORDS.items():
        if kw in lower:
            if canon == "":
                return config.CITY_TO_HIGH_COURT.get(city, "Lahore High Court")
            return canon
    return config.CATEGORY_DEFAULT_COURT.get(category, "Civil Court")


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?۔])\s+|\n+", text.strip())
    return [p.strip()[:240] for p in parts if p.strip()]


def parse_case_text(
    raw_text: str,
    voice_transcript: str | None = None,
    language_preference: str = "English",
) -> tuple[CaseContext, list[str]]:
    """Parse intake text into a validated CaseContext plus warnings."""
    warnings: list[str] = []
    text = (raw_text or "").strip()
    if not text and voice_transcript:
        text = voice_transcript.strip()
    if not text:
        return CaseContext(language_preference=language_preference if language_preference in config.LANGUAGES else "English"), ["Empty input"]

    if config.FOREIGN_LAW_HINTS.search(text):
        warnings.append("Input mentions non-Pakistani law; analysis uses Pakistani law only.")

    llm_data: dict | None = None
    if config.get_settings().has_gemini:
        prompt = (
            "You are a Pakistani legal intake parser. Extract structured fields ONLY from the user text below "
            "as JSON matching: city, court_jurisdiction, case_category (one of Property, Business/Contract, Tax, "
            "Criminal, Family, Civil), extracted_sections (list of canonical '<ActShort> s.<n>' strings), "
            "disputed_amount_pkr (number or null), key_facts (list of short strings), existing_evidence "
            "(list of short strings), within_limitation_period (bool), procedural_defect_flag (bool).\n"
            "Rules: Pakistani law only; NEVER guess or invent facts/citations. "
            "If city is not stated use 'Unknown'; if amount not stated use null; "
            "if limitation unknown use true; if defect unknown use false.\n\n"
            f"CASE TEXT:\n{text[:config.MAX_INPUT_CHARS_FOR_LLM]}"
        )
        res = gemini_generate_json(prompt, schema=ExtractedCase)
        if isinstance(res, dict):
            llm_data = res
        else:
            warnings.append("Gemini parser unavailable; used local deterministic intake parser.")

    sents = _split_sentences(text)
    local_city = detect_city(text)
    local_cat = guess_category(text)
    local_secs = extract_sections(text)
    local_amt = parse_amount_pkr(text)
    local_within_lim = not config.contains_any(text, config.LIMITATION_BARRED_KW)
    local_defect = config.contains_any(text, config.DEFECT_KW)
    local_facts = sents[:5]
    local_evidence = [
        s for s in sents if config.contains_any(s, config.DOC_EVIDENCE_KW) or config.contains_any(s, config.WITNESS_KW)
    ][:6]

    if llm_data is not None:
        cat = llm_data.get("case_category")
        if cat not in config.CATEGORIES:
            cat = local_cat
        city = llm_data.get("city")
        if city not in config.CITIES:
            city = local_city
        gemini_secs = [s for s in (llm_data.get("extracted_sections") or []) if isinstance(s, str) and s.strip()]
        # Re-normalize gemini sections and merge with local regex sections
        normalized_gemini: list[str] = []
        for s in gemini_secs:
            ex = extract_sections(s)
            normalized_gemini.append(ex[0] if ex else s.strip())
        merged_secs = list(dict.fromkeys([*normalized_gemini, *local_secs]))
        court = llm_data.get("court_jurisdiction")
        if court not in config.COURTS:
            court = resolve_court(text, city, cat)
        amt = llm_data.get("disputed_amount_pkr")
        if amt is None:
            amt = local_amt
        facts = llm_data.get("key_facts") or local_facts
        ev = llm_data.get("existing_evidence") or local_evidence
        within_lim = bool(llm_data.get("within_limitation_period", local_within_lim))
        defect = bool(llm_data.get("procedural_defect_flag", local_defect))
    else:
        cat = local_cat
        city = local_city
        merged_secs = local_secs
        court = resolve_court(text, city, cat)
        amt = local_amt
        facts = local_facts
        ev = local_evidence
        within_lim = local_within_lim
        defect = local_defect

    lang_pref = language_preference if language_preference in config.LANGUAGES else "English"
    ctx = CaseContext(
        raw_input_text=text,
        voice_transcript=voice_transcript,
        city=city,
        court_jurisdiction=court,
        case_category=cat,
        extracted_sections=merged_secs,
        disputed_amount_pkr=amt,
        key_facts=facts,
        existing_evidence=ev,
        within_limitation_period=within_lim,
        procedural_defect_flag=defect,
        language_preference=lang_pref,
    )
    return ctx, warnings

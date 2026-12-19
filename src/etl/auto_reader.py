from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import docx
try:
    import pymupdf as fitz  # type: ignore
except ImportError:
    import fitz  # type: ignore
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from src import config
from src.db import fetch_records, get_conn, init_db, upsert_record
from src.etl.auto_downloader import load_json, save_json_atomic, sha256_bytes
from src.llm_clients import gemini_generate_json, gemini_ocr_pages

logger = config.get_logger(__name__)

_PAK_LEGAL_RELEVANCE_KW = [
    "pakistan",
    "court",
    "section",
    "act",
    "ordinance",
    "petition",
    "appeal",
    "plaint",
    "bail",
    "judgment",
    "decree",
    "fir",
    "ppc",
    "crpc",
    "cpc",
    "qso",
    "عدالت",
    "قانون",
    "مقدمہ",
    "درخواست",
    "ضمانت",
]

_ACT_NORMALIZE = {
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


class _ExtractedRecordSchema(BaseModel):
    title_or_citation: str | None = None
    record_type: str | None = None
    city: str | None = None
    court_or_forum: str | None = None
    case_category: str | None = None
    applicable_laws: list[str] = Field(default_factory=list)
    date_filed: str | None = None
    date_decided: str | None = None
    judge_or_bench: str | None = None
    case_summary: str | None = None
    judge_decision: str | None = None
    outcome_label: int | None = None


def extract_html(data: bytes) -> str:
    """Extract clean readable text from HTML bytes."""
    try:
        soup = BeautifulSoup(data, "html.parser")
        for tag_name in ("script", "style", "nav", "footer", "header", "form", "noscript"):
            for tag in soup.find_all(tag_name):
                tag.decompose()
        raw = soup.get_text("\n")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return "\n".join(lines)
    except Exception as exc:
        logger.warning("HTML extraction failed: %s", exc)
        return ""


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def extract_pdf(data: bytes) -> tuple[str, str]:
    """Extract digital text from PDF bytes, falling back to Gemini OCR if scanned."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.warning("PDF open failed: %s", exc)
        return "", "none"

    try:
        if doc.needs_pass:
            logger.warning("Encrypted PDF skipped.")
            return "", "none"
        page_texts: list[str] = []
        for page in doc:
            page_texts.append(page.get_text("text") or "")
        digital = "\n".join(page_texts).strip()
        num_pages = max(len(page_texts), 1)
        avg_chars = len(digital) / num_pages
        if avg_chars >= 80:
            return digital, "pymupdf"

        # Scanned PDF path
        settings = config.get_settings()
        if not settings.has_gemini:
            return digital, "pymupdf" if digital else "none"

        images: list[bytes] = []
        for page in doc[: config.OCR_MAX_PAGES]:
            pix = page.get_pixmap(dpi=150)
            images.append(pix.tobytes("png"))
        ocr_text = gemini_ocr_pages(images)
        if ocr_text and len(ocr_text.strip()) > len(digital):
            return ocr_text.strip(), "gemini_vision"
        return digital, "pymupdf" if digital else "none"
    except Exception as exc:
        logger.warning("PDF extraction error: %s", exc)
        return "", "none"
    finally:
        doc.close()


def extract_text_from_bytes(
    data: bytes, filename: str, language_hint: str = "English"
) -> tuple[str, str]:
    """Extract text from PDF, image, HTML, TXT, or DOCX bytes without raising."""
    if not data:
        return "", "none"
    ext = Path(filename).suffix.lower()
    try:
        if ext == ".pdf":
            return extract_pdf(data)
        if ext in config.SUPPORTED_IMAGE_EXT:
            ocr = gemini_ocr_pages([data], language_hint=language_hint)
            if ocr and ocr.strip():
                return ocr.strip(), "gemini_vision"
            return "", "none"
        if ext in (".html", ".htm"):
            txt = extract_html(data)
            return (txt, "html") if txt.strip() else ("", "none")
        if ext == ".txt":
            txt = _decode_text(data).strip()
            return (txt, "txt") if txt else ("", "none")
        if ext == ".docx":
            document = docx.Document(io.BytesIO(data))
            txt = "\n".join(p.text for p in document.paragraphs if p.text.strip()).strip()
            return (txt, "docx") if txt else ("", "none")
    except Exception as exc:
        logger.warning("extract_text_from_bytes failed for %s: %s", filename, exc)
    return "", "none"


def classify_document(text: str, source_kind: str | None, filename: str) -> str:
    """Classify extracted text as 'statute' or 'judgment'."""
    if source_kind == "statute":
        return "statute"
    head = (text or "")[:3000]
    has_statute_hdr = bool(
        re.search(r"(?i)\b(act|ordinance|code|order)\b.*\b(preamble|whereas|short title)\b", head, re.S)
    )
    has_litigation_parties = bool(re.search(r"\b(Petitioner|Appellant|Respondent|JUDGMENT)\b", head))
    if has_statute_hdr and not has_litigation_parties:
        return "statute"
    return "judgment"


def _heuristic_extract_sections(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        if val not in seen:
            seen.add(val)
            found.append(val)

    pat_sec = re.compile(
        r"(?i)\b(?:section|sec\.?|s\.)\s*(\d+[A-Za-z\-]*(?:\(\d+\))?)\s*(?:of\s+(?:the\s+)?)?"
        r"(PPC|Pakistan Penal Code|CrPC|Cr\.P\.C|CPC|C\.P\.C|Contract Act|TPA|Transfer of Property Act|"
        r"SRA|Specific Relief Act|ITO|Income Tax Ordinance|STA|Sales Tax Act|QSO|Qanun-e-Shahadat|"
        r"FCA|Family Courts Act|Limitation Act|Registration Act|MFLO|DMMA|GWA)"
    )
    for m in pat_sec.finditer(text):
        sec_num = m.group(1)
        act_raw = m.group(2).lower().strip()
        act_short = _ACT_NORMALIZE.get(act_raw)
        if act_short:
            _add(f"{act_short} s.{sec_num}")

    pat_order = re.compile(r"(?i)\b(?:order|o\.)\s*([IVXL]+)\s*(?:rule|r\.)\s*(\d+)")
    for m in pat_order.finditer(text):
        _add(f"CPC s.O.{m.group(1).upper()} R.{m.group(2)}")

    if re.search(r"\b489-?F\b", text, re.I):
        _add("PPC s.489-F")
    return found


def _heuristic_city(text: str) -> str | None:
    lower = text.lower()
    for city in config.CITIES:
        if re.search(r"\b" + re.escape(city.lower()) + r"\b", lower):
            return city
    for alias, canon in config.CITY_ALIASES.items():
        if alias in text:
            return canon
    return None


def _heuristic_court(text: str, city: str | None) -> str | None:
    lower = text.lower()
    for kw, canon in config.COURT_KEYWORDS.items():
        if kw in lower:
            if canon == "":
                return config.CITY_TO_HIGH_COURT.get(city or "", "Lahore High Court")
            return canon
    return None


def _heuristic_category(text: str) -> str:
    lower = text.lower()
    scores = {
        "Criminal": sum(
            lower.count(w)
            for w in ("fir", "bail", "accused", "ppc", "crpc", "murder", "theft", "489-f", "challan", "ضمانت", "ملزم")
        ),
        "Property": sum(
            lower.count(w)
            for w in ("property", "land", "sale deed", "possession", "registry", "fard", "immovable", "tpa", "جائیداد", "ملکیت")
        ),
        "Tax": sum(
            lower.count(w)
            for w in ("tax", "atir", "fbr", "assessment", "sales tax", "income tax", "ito", "audit")
        ),
        "Family": sum(
            lower.count(w)
            for w in ("marriage", "khula", "talaq", "dower", "maintenance", "custody", "family court", "mflo", "نکاح", "نان نفقہ")
        ),
        "Business/Contract": sum(
            lower.count(w)
            for w in ("contract", "agreement", "breach", "company", "cheque", "invoice", "negotiable", "معاہدہ")
        ),
        "Civil": sum(
            lower.count(w)
            for w in ("plaint", "suit", "injunction", "declaration", "civil", "cpc", "decree", "دعویٰ")
        ),
    }
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "Civil"


def _extract_dates(text: str) -> tuple[str | None, str | None]:
    dates: list[str] = []
    for m in re.finditer(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b", text):
        cand = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        try:
            datetime.strptime(cand, "%Y-%m-%d")
            dates.append(cand)
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{2})[./](\d{2})[./](20\d{2}|19\d{2})\b", text):
        cand = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
        try:
            datetime.strptime(cand, "%Y-%m-%d")
            dates.append(cand)
        except ValueError:
            pass
    if not dates:
        return None, None
    if len(dates) == 1:
        return None, dates[0]
    distinct = list(dict.fromkeys(dates))
    if len(distinct) >= 2:
        return distinct[0], distinct[-1]
    return None, distinct[-1]


def build_record_from_text(
    text: str,
    sha: str,
    source_kind: str | None,
    filename: str,
    warnings: list[str],
) -> dict[str, Any]:
    """Build a legal_records dict from extracted document text using Gemini or heuristics."""
    record_id = f"DOC-{sha[:16]}"
    rec_type = classify_document(text, source_kind, filename)
    clean_text = text[:200000]

    # Heuristic defaults
    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
    first_line = (lines[0] if lines else filename)[:200]
    cit_match = config.CITATION_REGEX.search(clean_text[:3000])
    heur_title = cit_match.group(0) if cit_match else first_line
    heur_city = _heuristic_city(clean_text)
    heur_court = _heuristic_court(clean_text, heur_city)
    heur_cat = _heuristic_category(clean_text)
    heur_laws = _heuristic_extract_sections(clean_text)
    heur_filed, heur_decided = _extract_dates(clean_text)

    tail = clean_text[-2500:]
    heur_outcome: int | None = None
    heur_decision: str | None = None
    if rec_type == "judgment":
        win_m = re.search(
            r"(?i)\b(appeal allowed|petition allowed|bail granted|acquitted|decreed|suit decreed|petition accepted)\b",
            tail,
        )
        loss_m = re.search(
            r"(?i)\b(dismissed|rejected|bail declined|convicted|appeal dismissed|suit dismissed)\b",
            tail,
        )
        matched = win_m or loss_m
        if matched:
            heur_outcome = 1 if win_m else 0
            # Extract containing sentence
            sents = re.split(r"(?<=[.!?۔])\s+|\n", tail)
            for s in sents:
                if matched.group(0).lower() in s.lower():
                    heur_decision = s.strip()[:500]
                    break

    heur_summary = " ".join(lines[:6])[:1200]

    if config.get_settings().has_gemini:
        prompt = (
            "Extract Pakistani legal metadata from the document text below as JSON with keys: "
            "title_or_citation, record_type ('statute' or 'judgment'), city, court_or_forum, case_category "
            "(one of Property, Business/Contract, Tax, Criminal, Family, Civil), "
            "applicable_laws (list of canonical '<ActShort> s.<n>' strings), date_filed (YYYY-MM-DD or null), "
            "date_decided (YYYY-MM-DD or null), judge_or_bench, case_summary, judge_decision, outcome_label (1, 0, or null).\n"
            "Rules: case_summary must narrate facts and issues only and must NOT reveal the final outcome; "
            "use null for anything not literally present in the text; never invent citations, dates or judge names.\n\n"
            f"TEXT:\n{clean_text[:config.MAX_INPUT_CHARS_FOR_LLM]}"
        )
        parsed = gemini_generate_json(prompt, schema=_ExtractedRecordSchema)
        if isinstance(parsed, dict):
            rt = parsed.get("record_type")
            if rt in config.RECORD_TYPES:
                rec_type = rt
            city = parsed.get("city") if parsed.get("city") in config.CITIES else heur_city
            court = (
                parsed.get("court_or_forum")
                if parsed.get("court_or_forum") in config.COURTS
                else heur_court
            )
            cat = (
                parsed.get("case_category")
                if parsed.get("case_category") in config.CATEGORIES
                else heur_cat
            )
            laws = list(dict.fromkeys([*(parsed.get("applicable_laws") or []), *heur_laws]))
            return {
                "record_id": record_id,
                "record_type": rec_type,
                "title_or_citation": (parsed.get("title_or_citation") or heur_title)[:200],
                "country": "Pakistan",
                "city": city,
                "court_or_forum": court,
                "case_category": cat,
                "applicable_laws_json": json.dumps(laws, ensure_ascii=False),
                "date_filed": parsed.get("date_filed") or heur_filed,
                "date_decided": parsed.get("date_decided") or heur_decided,
                "judge_or_bench": parsed.get("judge_or_bench"),
                "case_summary": parsed.get("case_summary") or heur_summary,
                "judge_decision": None if rec_type == "statute" else (parsed.get("judge_decision") or heur_decision),
                "outcome_label": None if rec_type == "statute" else parsed.get("outcome_label", heur_outcome),
                "full_text": clean_text,
            }
        warnings.append(f"Gemini metadata extraction unavailable for {filename}; used local heuristics.")

    return {
        "record_id": record_id,
        "record_type": rec_type,
        "title_or_citation": heur_title,
        "country": "Pakistan",
        "city": heur_city,
        "court_or_forum": heur_court,
        "case_category": heur_cat,
        "applicable_laws_json": json.dumps(heur_laws, ensure_ascii=False),
        "date_filed": heur_filed,
        "date_decided": heur_decided,
        "judge_or_bench": None,
        "case_summary": heur_summary,
        "judge_decision": None if rec_type == "statute" else heur_decision,
        "outcome_label": None if rec_type == "statute" else heur_outcome,
        "full_text": clean_text,
    }


def _is_relevant_legal_document(text: str, is_downloaded: bool) -> bool:
    """Reject empty/boilerplate/irrelevant downloads so only useful Pakistani legal docs are stored."""
    if len(text.strip()) < 200:
        return False
    if not is_downloaded:
        return True
    lower = text.lower()
    if any(err in lower[:800] for err in ("404 not found", "access denied", "enable javascript", "cloudflare")):
        return False
    return config.contains_any(text, _PAK_LEGAL_RELEVANCE_KW) or bool(config.CITATION_REGEX.search(text))


def process_new_files(progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Ingest unprocessed files from raw_docs and downloaded_docs into SQLite."""
    config.ensure_dirs()
    init_db()
    processed_log: dict[str, Any] = load_json(config.PROCESSED_FILES_PATH, {})
    manifest: dict[str, Any] = load_json(config.DOWNLOAD_MANIFEST_PATH, {})

    url_kind_by_path = {
        str(v.get("path")): v.get("kind")
        for v in manifest.values()
        if isinstance(v, dict) and v.get("path")
    }

    candidates: list[tuple[Path, bool]] = []
    for folder, is_dl in ((config.RAW_DOCS_DIR, False), (config.DOWNLOADED_DOCS_DIR, True)):
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.is_file() and not p.name.startswith("."):
                    candidates.append((p, is_dl))

    processed = 0
    skipped = 0
    records_added = 0
    warnings: list[str] = []

    conn = get_conn()
    try:
        existing_sigs = {
            sha256_bytes(((r.get("title_or_citation") or "") + "|" + (r.get("full_text") or "")[:1000]).encode("utf-8"))
            for r in fetch_records(conn)
            if not str(r.get("record_id", "")).startswith("SYN-")
        }

        for path, is_dl in candidates:
            if progress:
                progress(f"Reading {path.name}...")
            try:
                data = path.read_bytes()
            except Exception as exc:
                warnings.append(f"Could not read {path.name}: {exc}")
                skipped += 1
                continue

            sha = sha256_bytes(data)
            if sha in processed_log:
                skipped += 1
                continue

            text, method = extract_text_from_bytes(data, path.name)
            if path.suffix.lower() == ".pdf" and method != "gemini_vision" and len(text.strip()) < 80:
                if not config.get_settings().has_gemini:
                    warnings.append("Scanned PDF needs Gemini key for OCR")

            if len(text.strip()) < 200 or not _is_relevant_legal_document(text, is_dl):
                if is_dl:
                    # Clean up irrelevant/unusable downloaded bloat
                    try:
                        path.unlink(missing_ok=True)
                    except Exception:
                        pass
                processed_log[sha] = {
                    "path": str(path),
                    "processed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "record_ids": [],
                    "method": "none",
                }
                save_json_atomic(config.PROCESSED_FILES_PATH, processed_log)
                skipped += 1
                continue

            source_kind = url_kind_by_path.get(str(path))
            rec = build_record_from_text(text, sha, source_kind, path.name, warnings)

            content_sig = sha256_bytes(
                ((rec.get("title_or_citation") or "") + "|" + (rec.get("full_text") or "")[:1000]).encode("utf-8")
            )
            if content_sig in existing_sigs:
                processed_log[sha] = {
                    "path": str(path),
                    "processed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "record_ids": [],
                    "method": method,
                }
                save_json_atomic(config.PROCESSED_FILES_PATH, processed_log)
                skipped += 1
                continue

            upsert_record(conn, rec, replace=True)
            conn.commit()
            existing_sigs.add(content_sig)

            processed_log[sha] = {
                "path": str(path),
                "processed_at_utc": datetime.now(timezone.utc).isoformat(),
                "record_ids": [rec["record_id"]],
                "method": method,
            }
            save_json_atomic(config.PROCESSED_FILES_PATH, processed_log)
            processed += 1
            records_added += 1
    finally:
        conn.close()

    return {
        "processed": processed,
        "skipped": skipped,
        "records": records_added,
        "warnings": list(dict.fromkeys(warnings)),
    }

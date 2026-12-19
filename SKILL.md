---
name: adalat-ai
description: Build, wire and verify "Adalat AI", a 100% free-tier Pakistani legal intelligence, predictive litigation and live dashboard platform (ETL, SQLite, FAISS, ML/SHAP, Gemini/Groq, DOCX drafter, Streamlit and optional FastAPI/React). Use for any task that creates or modifies this project.
---

# Adalat AI: Build Specification (SKILL.md)

Everything below is normative. Field names, types, constants, file paths and function signatures are **exact**. Do not rename, add or drop fields. Do not leave stubs. If something here seems to conflict, the **Shared Contracts** (section 4) win.

## 1. Mission and Hard Rules

1. **100% free-tier.** Allowed services: Gemini API (`google-genai`, `gemini-2.5-flash`), Groq API (`groq`; `whisper-large-v3-turbo`, `llama-3.3-70b-versatile`). Everything else is local: SQLite, FAISS (`faiss-cpu`), `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, scikit-learn, XGBoost, SHAP, python-docx. No paid API, no cloud DB, no GPU.
2. **Never crash.** Missing/placeholder API key, HTTP 429/5xx, DNS failure, failed model download, corrupt PDF, empty DB: each degrades to a deterministic local fallback and appends a human-readable string to a `warnings: list[str]`.
3. **Pakistan only.** Statutes: PPC, CrPC, CPC, Contract Act 1872, Transfer of Property Act 1882, Specific Relief Act 1877, Qanun-e-Shahadat Order 1984, Family Courts Act 1964, Income Tax Ordinance 2001, Sales Tax Act 1990 (plus Limitation Act 1908, Registration Act 1908, MFLO 1961, Dissolution of Muslim Marriages Act 1939, Guardians and Wards Act 1890). Forums: Supreme Court of Pakistan, High Courts, ATIR, Civil/Sessions/Banking/Family Courts.
4. **Anti-hallucination.** Never invent citations, case numbers, dates or judge names. Unknown text field -> `"Not found in verified database"` (`NOT_FOUND`); unknown non-text field -> `None`. LLM output is post-filtered by `scrub_citations()` (section 8.4). LLM prompts always say: *use ONLY the supplied statutes and precedents*.
5. **Voice is first-entry only.** Voice (recording or `.wav .mp3 .m4a .ogg`) is allowed only at initial case intake, is transcribed and placed into an **editable** box (`case_text` in Streamlit, element id `case-text` in React; model field `raw_input_text`). Role follow-up questions are typed only. `voice_allowed()` enforces this (section 9).
6. **Advocate-gated drafting.** DOCX drafts are generated only when `CaseContext.is_advocate is True`. The backend enforces this, not just the UI.
7. **Synthetic data honesty.** Bootstrap judgments are synthetic, carry `record_id` prefix `SYN-`, citation text `SYN-NNN (synthetic training sample)`, are never cited in drafts, and the UI shows `synthetic_badge` whenever real judgments `< 30`.

## 2. Directory Structure (create exactly)

```
adalat_ai/
├── SKILL.md
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── config.py                      # paths, constants, settings, UI strings, role questions
│   ├── schemas.py                     # Pydantic models (shared contracts)
│   ├── db.py                          # SQLite DDL + helpers
│   ├── llm_clients.py                 # Gemini + Groq wrappers with retry/throttle/fallback
│   ├── pipeline.py                    # ensure_ready(), run_analysis(), CLI
│   ├── etl/
│   │   ├── __init__.py
│   │   ├── auto_downloader.py         # crawl + download + dedupe + bootstrap seeding
│   │   ├── bootstrap_data.py          # statute seed table + synthetic judgment generator
│   │   ├── auto_reader.py             # text extraction (fitz/bs4/Gemini vision) -> legal_records
│   │   └── indexer.py                 # FAISS build/load/search
│   ├── intake/
│   │   ├── __init__.py
│   │   ├── voice_and_parser.py        # Whisper transcription + case parsing
│   │   └── role_interviewer.py        # 4 roles, typed Q&A, side resolution
│   ├── analytics/
│   │   ├── __init__.py
│   │   └── rag_and_bench.py           # retrieval, bench stats, live stats
│   ├── ml/
│   │   ├── __init__.py
│   │   └── win_predictor.py           # features, train, predict, SHAP, what-if
│   └── agents/
│       ├── __init__.py
│       └── debate_and_drafter.py      # adversarial debate + DOCX drafter
├── ui/
│   ├── app.py                         # Streamlit UI (primary)
│   └── api.py                         # optional FastAPI for the React workspace
├── tests/
│   └── test_contracts.py
├── data/
│   ├── raw_docs/.gitkeep              # user drops files here
│   ├── downloaded_docs/.gitkeep
│   ├── processed/.gitkeep             # adalat_ai.db, faiss_index/, *.json
│   └── generated_drafts/.gitkeep
└── models/.gitkeep                    # win_predictor.joblib, win_predictor_meta.json
```

Run everything from the project root (`adalat_ai/`). Imports are absolute from `src` (`from src.config import ...`). `ui/app.py` and `ui/api.py` must start with:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

## 3. `requirements.txt` and `.env.example`

`requirements.txt`:

```
google-genai>=1.0.0
groq>=0.11.0
python-dotenv>=1.0.1
pydantic>=2.6
requests>=2.31
beautifulsoup4>=4.12
PyMuPDF>=1.24
python-docx>=1.1
numpy>=1.26
pandas>=2.1
scikit-learn>=1.4
xgboost>=2.0
shap>=0.45
joblib>=1.3
faiss-cpu>=1.8.0
sentence-transformers>=2.7.0
streamlit>=1.40
plotly>=5.20
fastapi>=0.110
uvicorn[standard]>=0.29
python-multipart>=0.0.9
pytest>=8.0
```

Optional CPU-only torch (smaller install): `pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.

`.env.example`:

```
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
GEMINI_MODEL=gemini-2.5-flash
GROQ_WHISPER_MODEL=whisper-large-v3-turbo
GROQ_LLM_MODEL=llama-3.3-70b-versatile
GEMINI_MIN_INTERVAL_SEC=6.5
GROQ_MIN_INTERVAL_SEC=2.5
HTTP_DELAY_SEC=2.0
MAX_DOWNLOADS_PER_SOURCE=8
MAX_FILE_BYTES=26214400
DISABLE_NETWORK_DOWNLOADS=0
LOG_LEVEL=INFO
```

A key that is empty, whitespace, or equals one of the placeholder strings above is treated as **missing**. `GEMINI_API_KEY` falls back to `GOOGLE_API_KEY`. Free-tier quotas change over time, so intervals are configurable and the throttle plus retry logic must not hardcode quota numbers.

## 4. Shared Contracts (single source of truth)

### 4.1 `src/config.py` constants (exact values)

```python
from __future__ import annotations
import os, re
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw_docs"
DOWNLOADED_DOCS_DIR = PROJECT_ROOT / "data" / "downloaded_docs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
GENERATED_DRAFTS_DIR = PROJECT_ROOT / "data" / "generated_drafts"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROCESSED_DIR / "adalat_ai.db"
FAISS_DIR = PROCESSED_DIR / "faiss_index"
FAISS_INDEX_FILE = FAISS_DIR / "index.faiss"
FAISS_IDMAP_FILE = FAISS_DIR / "id_map.json"      # list of {"record_id","record_type"} aligned with vector rows
FAISS_META_FILE = FAISS_DIR / "index_meta.json"
DOWNLOAD_MANIFEST_PATH = PROCESSED_DIR / "download_manifest.json"
PROCESSED_FILES_PATH = PROCESSED_DIR / "processed_files.json"
MODEL_PATH = MODELS_DIR / "win_predictor.joblib"
MODEL_META_PATH = MODELS_DIR / "win_predictor_meta.json"

def ensure_dirs() -> None:
    for d in (RAW_DOCS_DIR, DOWNLOADED_DOCS_DIR, PROCESSED_DIR, FAISS_DIR, GENERATED_DRAFTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

COUNTRY = "Pakistan"
NOT_FOUND = "Not found in verified database"
NOT_PROVIDED = "Not provided"
UNKNOWN = "Unknown"

RECORD_TYPES = ("statute", "judgment")
CATEGORIES = ("Property", "Business/Contract", "Tax", "Criminal", "Family", "Civil")
CATEGORY_TO_ID = {c: i for i, c in enumerate(CATEGORIES)}

ROLE_DEFENDANT = "Defendant / Accused"
ROLE_PLAINTIFF = "Plaintiff / Petitioner"
ROLE_ADVOCATE = "Advocate / Lawyer"
ROLE_RESEARCHER = "Researcher / Student"
ROLES = (ROLE_DEFENDANT, ROLE_PLAINTIFF, ROLE_ADVOCATE, ROLE_RESEARCHER)
ROLE_LABELS = {  # display labels; the stored value is always the English key
    "EN": {r: r for r in ROLES},
    "UR": {ROLE_DEFENDANT: "مدعا علیہ / ملزم", ROLE_PLAINTIFF: "مدعی / درخواست گزار",
           ROLE_ADVOCATE: "وکیل", ROLE_RESEARCHER: "محقق / طالب علم"},
}
LANGUAGES = ("English", "Urdu", "Roman Urdu")
UI_LANGS = ("EN", "UR")

CITIES = ("Karachi", "Lahore", "Islamabad", "Rawalpindi", "Peshawar", "Quetta",
          "Faisalabad", "Multan", "Hyderabad", "Sialkot", "Gujranwala")
CITY_TO_ID = {c: i for i, c in enumerate(CITIES)}
CITY_ALIASES = {"کراچی": "Karachi", "لاہور": "Lahore", "اسلام آباد": "Islamabad", "راولپنڈی": "Rawalpindi",
                "پشاور": "Peshawar", "کوئٹہ": "Quetta", "فیصل آباد": "Faisalabad", "ملتان": "Multan",
                "حیدرآباد": "Hyderabad", "سیالکوٹ": "Sialkot", "گوجرانوالہ": "Gujranwala"}

COURTS = ("Supreme Court of Pakistan", "Lahore High Court", "Sindh High Court", "Islamabad High Court",
          "Peshawar High Court", "Balochistan High Court", "Appellate Tribunal Inland Revenue (ATIR)",
          "District & Sessions Court", "Civil Court", "Banking Court", "Family Court")
COURT_TO_ID = {c: i for i, c in enumerate(COURTS)}
CATEGORY_DEFAULT_COURT = {"Property": "Civil Court", "Business/Contract": "Civil Court",
                          "Tax": "Appellate Tribunal Inland Revenue (ATIR)",
                          "Criminal": "District & Sessions Court", "Family": "Family Court", "Civil": "Civil Court"}
CITY_TO_HIGH_COURT = {"Karachi": "Sindh High Court", "Hyderabad": "Sindh High Court",
                      "Lahore": "Lahore High Court", "Faisalabad": "Lahore High Court", "Multan": "Lahore High Court",
                      "Rawalpindi": "Lahore High Court", "Sialkot": "Lahore High Court", "Gujranwala": "Lahore High Court",
                      "Islamabad": "Islamabad High Court", "Peshawar": "Peshawar High Court", "Quetta": "Balochistan High Court"}
COURT_KEYWORDS = {  # lowercase substring -> canonical court (checked in order)
    "supreme court": "Supreme Court of Pakistan", "lahore high court": "Lahore High Court",
    "sindh high court": "Sindh High Court", "islamabad high court": "Islamabad High Court",
    "peshawar high court": "Peshawar High Court", "balochistan high court": "Balochistan High Court",
    "high court": "", "atir": "Appellate Tribunal Inland Revenue (ATIR)", "tribunal": "Appellate Tribunal Inland Revenue (ATIR)",
    "banking court": "Banking Court", "family court": "Family Court", "sessions": "District & Sessions Court",
    "civil court": "Civil Court", "civil judge": "Civil Court"}  # "" means: resolve via CITY_TO_HIGH_COURT

DEFAULT_BENCH_WIN_RATE_PCT = 50.0
DEFAULT_BENCH_AVG_MONTHS = 18.0
MIN_COHORT = 3
REAL_JUDGMENT_MIN = 30
BOOTSTRAP_JUDGMENT_COUNT = 60
BOOTSTRAP_MAX_DATE = "2025-12-31"
MAX_INPUT_CHARS_FOR_LLM = 15000

SUPPORTED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg"}
SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_DOC_EXT = {".pdf", ".html", ".htm", ".txt", ".docx"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024
OCR_MAX_PAGES = 12

DOC_EVIDENCE_KW = ["document", "documents", "documentary", "agreement", "deed", "receipt", "cheque", "invoice",
                   "registered", "bank statement", "contract", "ملکیت", "دستاویز", "معاہدہ", "رسید", "چیک"]
WITNESS_KW = ["witness", "witnesses", "eyewitness", "eyewitnesses", "testimony", "affidavit", "گواہ", "حلف نامہ"]
LIMITATION_BARRED_KW = ["time-barred", "barred by limitation", "limitation expired", "میعاد ختم"]
DEFECT_KW = ["non-maintainable", "defective", "without jurisdiction", "lack of jurisdiction",
             "improper verification", "not properly verified", "misjoinder", "عدم دائرہ اختیار"]
FOREIGN_LAW_HINTS = re.compile(r"\b(IPC|Indian Penal|Indian Contract|UK law|US law|American law)\b", re.I)
CITATION_REGEX = re.compile(r"\b(?:PLD|SCMR|CLC|YLR|PTD|MLD|PCrLJ|CLD|PLJ|GBLR|PTCL)\s*\d{0,4}\s*[A-Za-z]*\s*\d{1,5}\b")

DRAFT_TYPES = ("Bail Application", "Written Statement", "Plaint", "Legal Notice",
               "Tax Appeal Memorandum", "Family Petition", "General Legal Memorandum")
DISCLAIMER = {"EN": "AI-generated estimate for information only; not legal advice. Verify with a licensed advocate.",
              "UR": "یہ اے آئی سے تیار کردہ تخمینہ صرف معلومات کے لیے ہے، قانونی مشورہ نہیں۔ لائسنس یافتہ وکیل سے تصدیق کریں۔"}

PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your_groq_api_key_here", "none", "null"}

def _key(*names: str) -> str:
    for n in names:
        v = (os.getenv(n) or "").strip()
        if v.lower() not in PLACEHOLDER_KEYS:
            return v
    return ""

@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    groq_api_key: str
    gemini_model: str
    groq_whisper_model: str
    groq_llm_model: str
    gemini_min_interval: float
    groq_min_interval: float
    http_delay: float
    max_downloads_per_source: int
    max_file_bytes: int
    disable_network_downloads: bool
    @property
    def has_gemini(self) -> bool: return bool(self.gemini_api_key)
    @property
    def has_groq(self) -> bool: return bool(self.groq_api_key)

def get_settings() -> Settings:  # re-read env each call so tests can monkeypatch
    f = lambda k, d: float(os.getenv(k, d) or d)
    return Settings(
        gemini_api_key=_key("GEMINI_API_KEY", "GOOGLE_API_KEY"), groq_api_key=_key("GROQ_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"),
        groq_llm_model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
        gemini_min_interval=f("GEMINI_MIN_INTERVAL_SEC", "6.5"), groq_min_interval=f("GROQ_MIN_INTERVAL_SEC", "2.5"),
        http_delay=f("HTTP_DELAY_SEC", "2.0"), max_downloads_per_source=int(os.getenv("MAX_DOWNLOADS_PER_SOURCE", "8")),
        max_file_bytes=int(os.getenv("MAX_FILE_BYTES", "26214400")),
        disable_network_downloads=os.getenv("DISABLE_NETWORK_DOWNLOADS", "0") == "1")
```

Also in `config.py`: `SOURCE_REGISTRY` (section 6.1), `UI_STRINGS` (section 10.2), `ROLE_QUESTIONS` (section 7.2), `EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"`, `EMBEDDING_DIM = 384`.

### 4.2 SQLite `legal_records` (exact columns, `src/db.py`)

```python
RECORD_COLUMNS = ["record_id", "record_type", "title_or_citation", "country", "city", "court_or_forum",
                  "case_category", "applicable_laws_json", "date_filed", "date_decided", "judge_or_bench",
                  "case_summary", "judge_decision", "outcome_label", "full_text"]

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
```

Semantics:
- `applicable_laws_json`: JSON list of strings in the canonical form `"<ActShort> s.<number>"`, e.g. `["PPC s.489-F","CrPC s.497"]`. `ActShort` in {`PPC, CrPC, CPC, Contract Act, TPA, SRA, QSO, FCA, ITO, STA, Limitation Act, Registration Act, MFLO, DMMA, GWA`}.
- Dates: ISO `YYYY-MM-DD` or `NULL`.
- `outcome_label`: `NULL` for statutes and for judgments whose outcome could not be determined (those are excluded from training and bench stats). **Perspective rule:** `1` = the **primary party** obtained substantial relief, `0` = lost/dismissed. The primary party is the plaintiff/petitioner/appellant/complainant for `Property, Business/Contract, Tax, Family, Civil`, and the **accused/applicant** for `Criminal` (bail granted, acquittal, quashment = `1`).

`db.py` functions (exact names/signatures):

```python
def get_conn() -> sqlite3.Connection   # sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False); row_factory=sqlite3.Row; PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON
def init_db() -> None                  # ensure_dirs(); executescript(DDL)
def upsert_record(conn, rec: dict, replace: bool = True) -> None   # fills missing keys: country='Pakistan', applicable_laws_json='[]', others None; INSERT OR REPLACE (or INSERT OR IGNORE if replace=False); validates record_type, case_category, outcome_label via normalise_record()
def normalise_record(rec: dict) -> dict # coerces invalid category->None, outcome_label not in (0,1,None)->None, statute outcome->None, json-dumps list laws
def fetch_records(conn, where: str = "", params: tuple = ()) -> list[dict]
def count_records(conn, record_type: str | None = None, real_only: bool = False) -> int  # real_only excludes record_id LIKE 'SYN-%'
def db_signature(conn) -> str          # sha256 of count + sorted record_ids joined by '|'
def months_between(d1: str | None, d2: str | None) -> float | None  # round((d2-d1).days/30.4375, 1); None on parse error or negative
```

### 4.3 Pydantic models (`src/schemas.py`, Pydantic v2, exact)

```python
from __future__ import annotations
import uuid
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from src.config import CATEGORIES, UNKNOWN, ROLE_ADVOCATE

RoleLiteral = Literal["Defendant / Accused", "Plaintiff / Petitioner", "Advocate / Lawyer", "Researcher / Student"]
LangLiteral = Literal["English", "Urdu", "Roman Urdu"]

CASE_CONTEXT_FIELDS = {"case_id", "raw_input_text", "voice_transcript", "city", "court_jurisdiction", "case_category",
    "extracted_sections", "disputed_amount_pkr", "key_facts", "existing_evidence", "within_limitation_period",
    "procedural_defect_flag", "user_role", "is_advocate", "role_qa_pairs", "language_preference"}
PREDICTION_FIELDS = {"win_probability_pct", "confidence_tier", "shap_drivers", "what_if_improvements",
                     "bench_win_rate_pct", "bench_avg_months"}
BUNDLE_FIELDS = {"case_context", "matched_statutes", "precedent_timeline", "prediction", "adversarial_debate", "draft_docx_path"}

class CaseContext(BaseModel):
    model_config = ConfigDict(extra="ignore")
    case_id: str = Field(default_factory=lambda: f"CASE-{uuid.uuid4().hex[:12].upper()}")
    raw_input_text: str = ""
    voice_transcript: Optional[str] = None
    city: str = UNKNOWN
    court_jurisdiction: str = UNKNOWN
    case_category: str = "Civil"
    extracted_sections: List[str] = Field(default_factory=list)
    disputed_amount_pkr: Optional[float] = None
    key_facts: List[str] = Field(default_factory=list)
    existing_evidence: List[str] = Field(default_factory=list)
    within_limitation_period: bool = True
    procedural_defect_flag: bool = False
    user_role: Optional[RoleLiteral] = None
    is_advocate: bool = False
    role_qa_pairs: List[Dict[str, str]] = Field(default_factory=list)   # each: {"question_id","question","answer"}
    language_preference: LangLiteral = "English"

    @field_validator("case_category", mode="before")
    @classmethod
    def _cat(cls, v): return v if v in CATEGORIES else "Civil"
    @field_validator("disputed_amount_pkr", mode="before")
    @classmethod
    def _amt(cls, v):
        try: return None if v in (None, "") or float(v) < 0 else float(v)
        except (TypeError, ValueError): return None
    @field_validator("extracted_sections", "key_facts", "existing_evidence", mode="before")
    @classmethod
    def _lst(cls, v):
        if v is None: return []
        if isinstance(v, str): return [v] if v.strip() else []
        return [str(x) for x in v if str(x).strip()]
    @field_validator("role_qa_pairs", mode="before")
    @classmethod
    def _qa(cls, v): return [{str(k): str(val) for k, val in d.items()} for d in (v or []) if isinstance(d, dict)]
    @model_validator(mode="after")
    def _sync_advocate(self):
        self.is_advocate = self.user_role == ROLE_ADVOCATE
        return self
    def set_role(self, role: Optional[str]) -> "CaseContext":
        self.user_role = role if role in (None, *RoleLiteral.__args__) else None
        self.is_advocate = self.user_role == ROLE_ADVOCATE
        return self

class PredictionOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    win_probability_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    confidence_tier: str = "Low"                       # "High" | "Medium" | "Low"
    shap_drivers: List[Dict[str, Any]] = Field(default_factory=list)  # {"feature": str, "impact_pct": float, "direction": "increases"|"decreases"}
    what_if_improvements: List[str] = Field(default_factory=list)
    bench_win_rate_pct: float = 50.0
    bench_avg_months: float = 18.0

class AnalysisBundle(BaseModel):
    model_config = ConfigDict(extra="ignore")
    case_context: CaseContext
    matched_statutes: List[Dict[str, Any]] = Field(default_factory=list)
    precedent_timeline: List[Dict[str, Any]] = Field(default_factory=list)
    prediction: PredictionOutput = Field(default_factory=PredictionOutput)
    adversarial_debate: List[Dict[str, str]] = Field(default_factory=list)
    draft_docx_path: Optional[str] = None
```

Rules: always create contexts with `CaseContext.model_validate(dict)` or `CaseContext(**kw)`; change roles with `set_role()` (never plain attribute assignment) so `is_advocate` stays in sync. Always read dicts with the exact keys below; never `d["x"]` on an LLM-originated dict without validation first.

Exact dict keys:
- `matched_statutes[i]`: `record_id, title_or_citation, case_summary, applicable_laws (list[str]), score (float), match_type ("explicit"|"semantic"), relevance_note (str)`.
- `precedent_timeline[i]`: `citation, city, court, date_filed (str|None), date_decided (str|None), duration_months (float|None), judge_or_bench, judge_decision, outcome ("Won"|"Lost/Dismissed"|"Undetermined")`, plus the extra key `record_id` (allowed, ignored by the UI table) and `is_synthetic` (bool). `citation/city/court/judge_or_bench/judge_decision` default to `NOT_FOUND`.
- `shap_drivers[i]`: `feature` (display name from `FEATURE_DISPLAY`), `impact_pct` (float, sums to ~100 across drivers), `direction`.
- `adversarial_debate[i]`: `issue, opposing_attack, cross_exam_question, defense_rebuttal` (all `str`, 3 to 5 items).

`src/pipeline.py::run_analysis(ctx: CaseContext, generate_draft: bool = False) -> tuple[AnalysisBundle, list[str]]` returns the bundle plus `warnings`. The bundle schema itself never carries warnings.

## 5. Build Order (do exactly this order; run the verification gate after each step)

1. `config.py`, `schemas.py`, `db.py` -> `pytest tests/test_contracts.py -k "schema or db"`.
2. `bootstrap_data.py`, `auto_downloader.seed_offline_bootstrap`, `indexer.py` -> `python -m src.pipeline bootstrap` works with **no keys and no network**.
3. `llm_clients.py`, `auto_reader.py`.
4. `voice_and_parser.py`, `role_interviewer.py`.
5. `rag_and_bench.py`, `win_predictor.py`.
6. `debate_and_drafter.py`, `pipeline.py`.
7. `ui/app.py`, `ui/api.py`.
8. Full `pytest -q`, then manual UI check (section 12).

## 6. ETL Layer

### 6.1 `src/etl/auto_downloader.py`

`SOURCE_REGISTRY` (in `config.py`) is a list of dicts `{"source_id","kind","entry_url","allowed_host"}`. These are **crawl entry pages**, not deep links; the crawler discovers PDF links on them. Any may be unreachable; that is expected and must only produce a manifest entry with a failure status.

```python
SOURCE_REGISTRY = [
  {"source_id": "pakistancode",  "kind": "statute",  "entry_url": "https://pakistancode.gov.pk/english/index.php", "allowed_host": "pakistancode.gov.pk"},
  {"source_id": "supremecourt",  "kind": "judgment", "entry_url": "https://www.supremecourt.gov.pk/",              "allowed_host": "supremecourt.gov.pk"},
  {"source_id": "lhc",           "kind": "judgment", "entry_url": "https://www.lhc.gov.pk/",                       "allowed_host": "lhc.gov.pk"},
  {"source_id": "ihc",           "kind": "judgment", "entry_url": "https://www.ihc.gov.pk/",                       "allowed_host": "ihc.gov.pk"},
  {"source_id": "peshawarhc",    "kind": "judgment", "entry_url": "https://peshawarhighcourt.gov.pk/",             "allowed_host": "peshawarhighcourt.gov.pk"},
]
```

Functions:

```python
def sha256_bytes(b: bytes) -> str
def load_json(path, default) -> Any            # returns default on missing/corrupt file, never raises
def save_json_atomic(path, obj) -> None        # write to .tmp then os.replace
def polite_get(url: str, *, session, stream=False) -> requests.Response | None
    # headers {"User-Agent": "AdalatAI/1.0 (open legal research; respects robots.txt)"}; timeout=(10, 45);
    # 3 retries, backoff 2s,4s,8s on ConnectionError/Timeout/429/5xx; sleeps settings.http_delay between ANY two requests;
    # returns None on final failure (never raises)
def robots_allows(url: str, session) -> bool   # urllib.robotparser; if robots.txt unreachable -> True
def discover_links(entry_url: str, allowed_host: str, session) -> list[str]
    # fetch HTML, BeautifulSoup(html, "html.parser"), collect <a href> resolved with urljoin, same host (or subdomain),
    # endswith .pdf (case-insensitive), dedupe, preserve order
def download_all(progress=None) -> dict         # returns {"downloaded": int, "skipped_duplicate": int, "failed": int, "warnings": list[str]}
def seed_offline_bootstrap(conn=None, force: bool = False) -> dict   # {"statutes_added": int, "judgments_added": int}
def run_downloader() -> dict                    # download_all() unless settings.disable_network_downloads; then seed if real judgments < REAL_JUDGMENT_MIN
```

Behaviour:
- For each source, take at most `max_downloads_per_source` links. Skip when `robots_allows` is false. Reject responses whose `Content-Type` is not `application/pdf`/`text/html` or whose size exceeds `max_file_bytes` (use `Content-Length` and a streamed byte counter).
- Name files `data/downloaded_docs/{source_id}_{sha256[:16]}.pdf`. Dedupe: if `sha256` already in the manifest (or equals any file hashed in `data/raw_docs/`), increment `skipped_duplicate`.
- `download_manifest.json`: `{ "<sha256>": {"url","source_id","kind","path","bytes","fetched_at_utc","status"} }`. `status` is `ok | duplicate | failed:<reason> | blocked_by_robots | too_large | wrong_type`. Failures are recorded keyed by `sha256("fail|"+url)` so they are not retried within the same run.
- `seed_offline_bootstrap`: always `INSERT OR IGNORE` the statute table (6.4) so statutes exist even offline; insert the synthetic judgments only when `count_records(conn,"judgment",real_only=True) < REAL_JUDGMENT_MIN` (or `force=True`). Idempotent.

### 6.2 `src/etl/auto_reader.py`

```python
def extract_text_from_bytes(data: bytes, filename: str, language_hint: str = "English") -> tuple[str, str]
    # returns (text, method) where method in {"pymupdf","html","txt","docx","gemini_vision","none"}; never raises
def extract_pdf(data: bytes) -> tuple[str, str]
def extract_html(data: bytes) -> str
def gemini_ocr_pages(images_png: list[bytes]) -> str
def classify_document(text: str, source_kind: str | None, filename: str) -> str   # "statute" | "judgment"
def build_record_from_text(text: str, sha: str, source_kind: str | None, filename: str, warnings: list[str]) -> dict   # a legal_records dict
def process_new_files(progress=None) -> dict   # {"processed": int, "skipped": int, "records": int, "warnings": list[str]}
```

Rules:
- **PDF:** open with `fitz.open(stream=data, filetype="pdf")`. If `doc.needs_pass` -> skip (`status "encrypted"`). Take text per page; if average characters per page `< 80` the PDF is scanned -> rasterize up to `OCR_MAX_PAGES` pages at 150 dpi (`page.get_pixmap(dpi=150).tobytes("png")`) and call `gemini_ocr_pages`. If Gemini is unavailable, return whatever digital text exists plus warning `"Scanned PDF needs Gemini key for OCR"`.
- **Images** (`.png .jpg .jpeg .webp`): single-page `gemini_ocr_pages([data])`; the prompt asks to transcribe verbatim Urdu (Nastaliq) and English text, preserving line order, and to output **only** the transcription.
- **HTML:** `BeautifulSoup(data, "html.parser")`; `decompose()` `script, style, nav, footer, header, form, noscript`; `get_text("\n")`; collapse blank lines.
- **TXT:** decode `utf-8`, fallback `utf-16`, fallback `latin-1` with `errors="replace"`. **DOCX:** `python-docx` paragraphs joined by newline.
- `process_new_files`: iterate `data/raw_docs/*` and `data/downloaded_docs/*`; hash each file; skip if hash in `processed_files.json`; extract; if `len(text.strip()) < 200` -> mark processed with method `"none"` and skip; otherwise build a record and `upsert_record`; write `processed_files.json` entry `{sha: {"path","processed_at_utc","record_ids","method"}}` after **each** file (crash-safe).
- `build_record_from_text`: `record_id = "DOC-" + sha[:16]`. With Gemini: one JSON call (`gemini_generate_json`) using the schema `{title_or_citation, record_type, city, court_or_forum, case_category, applicable_laws (list[str] in canonical "<ActShort> s.<n>" form), date_filed, date_decided, judge_or_bench, case_summary, judge_decision, outcome_label}`; the prompt states: *`case_summary` must narrate facts and issues only and must NOT reveal the final outcome; use null for anything not literally present in the text; never invent citations, dates or judge names.* Without Gemini (heuristics): title = first non-empty line (<= 200 chars); citation only if `CITATION_REGEX` literally matches; court via `COURT_KEYWORDS`; city via `CITIES` + `CITY_ALIASES` substring; category via keyword scoring (section 7.3 `guess_category`); laws via `extract_sections()` (section 7.3); dates via regex `\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b` or `dd.mm.yyyy`/`dd/mm/yyyy` converted to ISO, `date_decided` = last match, `date_filed` = first only when two distinct dates exist; outcome via last 2500 chars: phrases `appeal allowed|petition allowed|bail granted|acquitted|decreed|suit decreed|petition accepted` -> `1`, `dismissed|rejected|bail declined|convicted|appeal dismissed|suit dismissed` -> `0`, else `None`; `judge_decision` = the sentence containing the matched phrase, else `NOT_FOUND`-equivalent `None`. `full_text` truncated to 200,000 characters.
- `classify_document`: statute if `source_kind == "statute"` or the text's first 3000 chars contain `(?i)\b(act|ordinance|code|order)\b.*\b(preamble|whereas|short title)\b` and contain none of `Petitioner|Appellant|Respondent|JUDGMENT`; else judgment.

### 6.3 `src/etl/indexer.py` (FAISS)

```python
class Embedder:
    name: str            # "sentence-transformers" | "hashing_fallback"
    dim: int             # 384 in both cases
    def encode(self, texts: list[str]) -> np.ndarray   # float32, shape (n, 384), L2-normalised
def get_embedder() -> Embedder                          # cached singleton
def record_embedding_text(rec: dict) -> str
def build_index(force: bool = False) -> dict            # {"vectors": int, "embedder": str, "rebuilt": bool}
def load_index() -> tuple[faiss.Index | None, list[dict], dict]     # (index, id_map, meta)
def search(query: str, record_type: str | None = None, k: int = 20) -> list[dict]   # [{"record_id","record_type","score"}]
```

- `get_embedder`: try `SentenceTransformer(EMBEDDING_MODEL)` (wrap in try/except for **any** exception including offline/HF download failure); on failure use `sklearn.feature_extraction.text.HashingVectorizer(n_features=384, analyzer="char_wb", ngram_range=(2, 4), alternate_sign=False, norm="l2")` converted to dense float32. Hashing vectors are deterministic and need no download; this is the offline fallback.
- `record_embedding_text`: statute -> `f"{title} {case_category} {case_summary} {full_text[:1200]}"`; judgment -> `f"{title} {case_category} {city} {court} {case_summary} {(judge_decision or '')[:500]}"`; all `None` -> `""`.
- Index type: `faiss.IndexFlatIP(384)` (cosine because vectors are normalised). `faiss.write_index(index, str(FAISS_INDEX_FILE))`. `id_map.json` rows align with vector rows. `index_meta.json`: `{"embedder","dim","count","db_signature","built_at_utc"}`.
- `build_index`: if not `force` and meta exists with matching `db_signature`, `embedder` name and `count` -> return `rebuilt: False`. If DB is empty -> do nothing, return `vectors: 0` (no crash).
- `search`: if the index is missing/empty, returns `[]`. Over-fetch `min(k*5, count)` then filter by `record_type`, return the first `k`.
- Thresholds exposed as `MIN_SCORE = {"sentence-transformers": 0.20, "hashing_fallback": 0.05}`.

### 6.4 `src/etl/bootstrap_data.py`

**Statute seed.** `STATUTE_SEED` is a list of tuples `(act_short, act_full, section, heading, category, summary)`. Generate records with:
- `record_id = f"STAT-{act_short.replace(' ','')}-{section}"` (e.g., `STAT-PPC-489-F`)
- `title_or_citation = f"{act_short} s.{section} — {heading}"`
- `record_type="statute"`, `court_or_forum=None`, `city=None`, `applicable_laws_json=json.dumps([f"{act_short} s.{section}"])`, `case_summary=summary + " (Paraphrase for retrieval; verify against the official text.)"`, `full_text=f"{act_full}, section {section}: {heading}. {summary}"`, `outcome_label=None`, dates/judge/decision `None`.

Seed rows (exact):

| act_short | act_full | section | heading | category | summary |
|---|---|---|---|---|---|
| PPC | Pakistan Penal Code 1860 | 302 | Punishment of qatl-i-amd | Criminal | Intentional murder (qatl-i-amd); punishable by qisas, death or imprisonment for life as ta'zir depending on the clause applied. |
| PPC | Pakistan Penal Code 1860 | 324 | Attempt to commit qatl-i-amd | Criminal | Attempt to commit intentional murder with intent or knowledge likely to cause death. |
| PPC | Pakistan Penal Code 1860 | 379 | Punishment for theft | Criminal | Dishonest taking of movable property out of possession without consent; imprisonment, fine or both. |
| PPC | Pakistan Penal Code 1860 | 406 | Punishment for criminal breach of trust | Criminal | Dishonest misappropriation of property entrusted to a person; imprisonment, fine or both. |
| PPC | Pakistan Penal Code 1860 | 420 | Cheating and dishonestly inducing delivery of property | Criminal | Deceiving a person and dishonestly inducing delivery of property or alteration of a valuable security. |
| PPC | Pakistan Penal Code 1860 | 489-F | Dishonestly issuing a cheque | Criminal | Dishonestly issuing a cheque towards repayment of a loan or fulfilment of an obligation that is dishonoured on presentation; imprisonment, fine or both. |
| CrPC | Code of Criminal Procedure 1898 | 154 | Information in cognizable cases | Criminal | Recording of the First Information Report on information of a cognizable offence. |
| CrPC | Code of Criminal Procedure 1898 | 173 | Report of police officer on completion of investigation | Criminal | Police report (challan) submitted to the magistrate after investigation. |
| CrPC | Code of Criminal Procedure 1898 | 497 | When bail may be taken in non-bailable offence | Criminal | Court discretion to grant or refuse bail in non-bailable offences, including the further-inquiry ground. |
| CrPC | Code of Criminal Procedure 1898 | 498 | Power to direct admission to bail | Criminal | High Court or Court of Session may direct admission to bail, including pre-arrest bail. |
| CrPC | Code of Criminal Procedure 1898 | 561-A | Saving of inherent powers of High Court | Criminal | Inherent power of the High Court to prevent abuse of process and secure the ends of justice. |
| TPA | Transfer of Property Act 1882 | 54 | Sale defined | Property | Transfer of ownership in exchange for a price; immovable property of value of one hundred rupees or more requires a registered instrument. |
| TPA | Transfer of Property Act 1882 | 53-A | Part performance | Property | Protection of a transferee who has taken possession under a written contract and performed or is willing to perform it. |
| TPA | Transfer of Property Act 1882 | 41 | Transfer by ostensible owner | Property | Protection of a transferee in good faith for consideration from a person who is the ostensible owner with the owner's consent. |
| Registration Act | Registration Act 1908 | 17 | Documents of which registration is compulsory | Property | Compulsory registration of specified instruments affecting immovable property. |
| SRA | Specific Relief Act 1877 | 8 | Recovery of specific immovable property | Property | Person entitled to the possession of specific immovable property may recover it in the manner provided by the Code of Civil Procedure. |
| SRA | Specific Relief Act 1877 | 9 | Suit by person dispossessed of immovable property | Property | Summary suit for recovery of possession by a person dispossessed otherwise than in due course of law, within six months. |
| SRA | Specific Relief Act 1877 | 12 | Specific performance of contracts | Property | Circumstances in which specific performance of a contract is enforceable by the court. |
| SRA | Specific Relief Act 1877 | 42 | Discretion of court as to declaration of status or right | Civil | Suit for a declaration of legal character or right to property. |
| SRA | Specific Relief Act 1877 | 54 | Perpetual injunctions when granted | Civil | Perpetual injunction to prevent breach of an obligation existing in favour of the applicant. |
| Limitation Act | Limitation Act 1908 | 113 (Art.) | Suit for specific performance of a contract | Property | Three years from the date fixed for performance, or when the plaintiff has notice of refusal. |
| Contract Act | Contract Act 1872 | 10 | What agreements are contracts | Business/Contract | Agreements made by free consent of competent parties for a lawful consideration and object are contracts. |
| Contract Act | Contract Act 1872 | 23 | What considerations and objects are lawful | Business/Contract | Consideration or object is unlawful if forbidden by law, defeats law, is fraudulent, or is immoral or against public policy. |
| Contract Act | Contract Act 1872 | 73 | Compensation for loss or damage caused by breach | Business/Contract | Party suffering a breach is entitled to compensation for loss naturally arising from the breach. |
| Contract Act | Contract Act 1872 | 74 | Compensation for breach where penalty stipulated | Business/Contract | Reasonable compensation not exceeding the amount named when a sum is stipulated as payable on breach. |
| CPC | Code of Civil Procedure 1908 | 9 | Courts to try all civil suits | Civil | Civil courts have jurisdiction over all suits of a civil nature unless barred. |
| CPC | Code of Civil Procedure 1908 | 12(2) | Challenge to judgment obtained by fraud or misrepresentation | Civil | Application to set aside a judgment or decree obtained by fraud, misrepresentation or want of jurisdiction. |
| CPC | Code of Civil Procedure 1908 | O.VII R.11 | Rejection of plaint | Civil | Plaint is rejected for no cause of action, undervaluation, insufficient stamp or when barred by law. |
| CPC | Code of Civil Procedure 1908 | O.XXXIX R.1-2 | Temporary injunctions | Civil | Interim injunction to restrain waste, alienation or injury to property pending suit. |
| CPC | Code of Civil Procedure 1908 | O.XXXVII | Summary procedure on negotiable instruments | Business/Contract | Summary suits on bills, hundis and promissory notes with leave to defend. |
| QSO | Qanun-e-Shahadat Order 1984 | 17 | Competence and number of witnesses | Civil | Competence of witnesses and the required number for financial and future obligations. |
| QSO | Qanun-e-Shahadat Order 1984 | 79 | Proof of execution of document required by law to be attested | Civil | Attested documents must be proved by calling at least two attesting witnesses. |
| ITO | Income Tax Ordinance 2001 | 122 | Amendment of assessments | Tax | Commissioner's power to amend assessments within the prescribed period. |
| ITO | Income Tax Ordinance 2001 | 127 | Appeal to the Commissioner (Appeals) | Tax | First appeal against an assessment order. |
| ITO | Income Tax Ordinance 2001 | 131 | Appeal to the Appellate Tribunal | Tax | Second appeal before the Appellate Tribunal Inland Revenue. |
| ITO | Income Tax Ordinance 2001 | 133 | Reference to the High Court | Tax | Reference on a question of law arising from the Tribunal's order. |
| ITO | Income Tax Ordinance 2001 | 177 | Audit | Tax | Commissioner's power to call for records and conduct an audit. |
| STA | Sales Tax Act 1990 | 11 | Assessment of tax and recovery of tax not levied or short levied | Tax | Assessment and recovery where tax has not been paid or has been short paid or wrongly refunded. |
| STA | Sales Tax Act 1990 | 33 | Offences and penalties | Tax | Penalties for specified offences under the Act. |
| STA | Sales Tax Act 1990 | 46 | Appeal to the Appellate Tribunal | Tax | Appeal to the Appellate Tribunal against orders of the Commissioner (Appeals). |
| FCA | Family Courts Act 1964 | 5 | Jurisdiction | Family | Family Courts have exclusive jurisdiction over matters in the Schedule: dissolution of marriage, dower, maintenance, custody. |
| FCA | Family Courts Act 1964 | 10 | Pre-trial proceedings | Family | Written statement and mandatory pre-trial reconciliation effort. |
| FCA | Family Courts Act 1964 | 17A | Interim maintenance | Family | Power to award interim maintenance during proceedings. |
| MFLO | Muslim Family Laws Ordinance 1961 | 7 | Talaq | Family | Procedure for pronouncement and notice of talaq to the Chairman and wife. |
| MFLO | Muslim Family Laws Ordinance 1961 | 9 | Maintenance | Family | Wife's complaint for failure to maintain and the Arbitration Council's role. |
| DMMA | Dissolution of Muslim Marriages Act 1939 | 2 | Grounds for decree for dissolution of marriage | Family | Grounds on which a Muslim wife may obtain a decree for dissolution of marriage. |
| GWA | Guardians and Wards Act 1890 | 25 | Title of guardian to custody of ward | Family | Court's power to order return of a ward to the guardian's custody guided by the welfare of the minor. |

**Synthetic judgments** (`generate_synthetic_judgments(n=60, seed=42) -> list[dict]`, `random.Random(42)` only, deterministic):
1. Loop `i in 1..n`: `category = CATEGORIES[(i-1) % 6]` (equal split). `city = rng.choice(CITIES)`. `court = CATEGORY_DEFAULT_COURT[category]`; with probability 0.25 replace by `CITY_TO_HIGH_COURT[city]`; with probability 0.05 `Supreme Court of Pakistan`. `Criminal` + default court stays `District & Sessions Court` otherwise.
2. Latent features: `amount = rng.choice([150000, 400000, 1200000, 2500000, 8000000, 25000000])` (omitted from text for `Criminal` and `Family` with probability 0.5); `docs = rng.random() < 0.55`; `witness = rng.random() < 0.5`; `barred = rng.random() < 0.15`; `defect = rng.random() < 0.20`; `n_laws = rng.randint(1, 4)` laws chosen from `STATUTE_SEED` rows of the same category (fall back to any row if fewer).
3. Outcome: `z = -0.4 + 1.3*docs + 0.6*witness - 1.8*barred - 1.6*defect + 0.1*n_laws + {"Property":-0.1,"Business/Contract":0.2,"Tax":-0.3,"Criminal":0.1,"Family":0.0,"Civil":0.0}[category]`; `p = 1/(1+exp(-z))`; `outcome_label = int(rng.random() < p)`.
4. Dates: `date_filed` uniform between `2016-01-01` and `2022-12-31`; `base = {"Supreme Court of Pakistan":36,"Lahore High Court":28,"Sindh High Court":28,"Islamabad High Court":28,"Peshawar High Court":28,"Balochistan High Court":28}.get(court,14)`; `months = max(2, round(base * rng.lognormvariate(0, 0.4)))`; `date_decided = date_filed + months*30 days`, clamped to `BOOTSTRAP_MAX_DATE`.
5. Text. `case_summary` is **outcome-free** and uses only these phrases so the featurizer recovers the latent flags: a base sentence `"A {category} dispute was brought before the {court} at {city}."`; if amount: `" The sum in dispute is PKR {amount:,}."`; if docs: `" The primary party produced a registered deed, a signed agreement and a cheque with bank statement."` else `" The primary party relied solely on oral assertions."`; if witness: `" Two eyewitnesses and an affidavit supported the account."`; if barred: `" The opposing side argued the proceedings were time-barred by limitation."`; if defect: `" The forum noted the filing was non-maintainable for improper verification."`. `judge_decision` is `"Relief granted to the primary party."` (label 1) or `"Relief refused; matter dismissed."` (label 0) and appears **only** in `judge_decision`, never in `case_summary`.
6. Record: `record_id=f"SYN-{i:03d}"`, `title_or_citation=f"SYN-{i:03d} (synthetic training sample)"`, `judge_or_bench=NOT_FOUND`, `full_text=case_summary + " " + judge_decision`, `applicable_laws_json=json.dumps(laws)`.

## 7. Intake Layer

### 7.1 `src/intake/voice_and_parser.py`

```python
def transcribe_audio(audio_bytes: bytes, filename: str, language_preference: str = "English") -> tuple[str, str]
    # status in {"ok","no_key","too_large","unsupported_format","empty","error:<message>"}; never raises
def normalize_digits(text: str) -> str          # Arabic-Indic (٠-٩) and Eastern Arabic-Indic (۰-۹) digits -> 0-9
def parse_amount_pkr(text: str) -> float | None # see rules below
def extract_sections(text: str) -> list[str]    # canonical "<ActShort> s.<n>" strings, deduped, order preserved
def guess_category(text: str) -> str            # keyword scoring over CATEGORIES, default "Civil"
def detect_city(text: str) -> str               # CITIES / CITY_ALIASES substring, default UNKNOWN
def resolve_court(text: str, city: str, category: str) -> str   # COURT_KEYWORDS, then CATEGORY_DEFAULT_COURT
def parse_case_text(raw_text: str, voice_transcript: str | None = None, language_preference: str = "English") -> tuple[CaseContext, list[str]]
```

- `transcribe_audio`: reject extension not in `SUPPORTED_AUDIO_EXT` -> `("", "unsupported_format")`; `len > MAX_AUDIO_BYTES` -> `too_large`; no Groq key -> `("", "no_key")`. Otherwise `client.audio.transcriptions.create(file=(filename, audio_bytes), model=settings.groq_whisper_model, response_format="json", temperature=0.0, language={"Urdu":"ur","Roman Urdu":"ur","English":"en"}[language_preference], prompt="Pakistani legal case description in Urdu or English.")`; `text = response.text.strip()`; empty -> `"empty"`. Wrapped by the Groq throttle/retry helper.
- `parse_amount_pkr` (after `normalize_digits`, lowercase): matches `(?:pkr|rs\.?|rupees|روپے)\s*([\d,]+(?:\.\d+)?)\s*(crore|crores|کروڑ|lakh|lakhs|lac|لاکھ|million|billion)?` and the reversed `([\d,]+(?:\.\d+)?)\s*(crore|lakh|lac|million|billion)\s*(?:pkr|rs\.?|rupees)?`. Multipliers: lakh/lac 1e5, crore 1e7, million 1e6, billion 1e9. Take the **largest** amount found. Return `None` if none. This function is also used by the ML featurizer for records.
- `extract_sections`: regex over `(?i)\b(?:section|sec\.?|s\.)\s*(\d+[A-Za-z\-]*(?:\(\d+\))?)\s*(?:of\s+(?:the\s+)?)?(PPC|Pakistan Penal Code|CrPC|Cr\.P\.C|CPC|C\.P\.C|Contract Act|TPA|Transfer of Property Act|SRA|Specific Relief Act|ITO|Income Tax Ordinance|STA|Sales Tax Act|QSO|Qanun-e-Shahadat)`; also `(?i)\b(?:order|o\.)\s*([IVXL]+)\s*(?:rule|r\.)\s*(\d+)` -> `"CPC s.O.<ORDER> R.<n>"`; also bare `489-F`/`489F` -> `"PPC s.489-F"`. Map act names to `ActShort`; drop unknown acts. Returns canonical strings identical in form to `applicable_laws_json`.
- `parse_case_text`:
  1. `text = (raw_text or "").strip()`; if empty and `voice_transcript` present, use the transcript; if both empty return `(CaseContext(...defaults), ["Empty input"])`.
  2. Warn (not fail) if `FOREIGN_LAW_HINTS` matches: `"Input mentions non-Pakistani law; analysis uses Pakistani law only."`.
  3. **Gemini path** (if key): `gemini_generate_json(prompt, schema=ExtractedCase)` on `text[:MAX_INPUT_CHARS_FOR_LLM]`. `ExtractedCase` fields: `city:str, court_jurisdiction:str, case_category:str, extracted_sections:list[str], disputed_amount_pkr:float|None, key_facts:list[str], existing_evidence:list[str], within_limitation_period:bool, procedural_defect_flag:bool`. The prompt forbids guessing: unknown city -> `"Unknown"`, unknown amount -> null, limitation unknown -> true, defect unknown -> false, and demands Pakistan law only.
  4. **Local path** (no key or any Gemini failure): `city=detect_city`, `case_category=guess_category`, `extracted_sections=extract_sections`, `disputed_amount_pkr=parse_amount_pkr`, `within_limitation_period = not contains_any(text, LIMITATION_BARRED_KW)`, `procedural_defect_flag = contains_any(text, DEFECT_KW)`, `key_facts` = first 5 sentences (split on `.`, `۔`, `!`, `?`, newline; each `<= 240` chars), `existing_evidence` = sentences containing any `DOC_EVIDENCE_KW`/`WITNESS_KW` (max 6).
  5. Post-validate both paths: category in `CATEGORIES` else `guess_category`; `city` in `CITIES` else `detect_city(text)`; always recompute `extracted_sections = dedupe(gemini_sections + extract_sections(text))`; `court_jurisdiction = resolve_court(...)` if value not in `COURTS`; `disputed_amount_pkr` falls back to `parse_amount_pkr(text)` if the model returned `None`.
  6. Return `CaseContext(raw_input_text=text, voice_transcript=voice_transcript, language_preference=language_preference, ...)` and `warnings`.

`contains_any(text, kws)` lives in `config.py`: ASCII keywords match with `re.search(r"\b"+re.escape(kw)+r"\b", text, re.I)`; non-ASCII keywords match by substring.

### 7.2 `src/intake/role_interviewer.py`

```python
def get_questions(role: str, lang: str = "EN") -> list[dict]      # [{"question_id","text","type","maps_to","choices"}]
def apply_answer(ctx: CaseContext, question_id: str, answer: str, lang: str = "EN") -> CaseContext
def parse_yes_no(answer: str) -> bool | None                      # yes/y/ہاں/haan/han/true/1 ; no/n/نہیں/nahi/nahin/false/0 ; else None
def resolve_side(ctx: CaseContext) -> Literal["primary", "opposing"]
def is_primary_party_side(ctx) -> bool                            # resolve_side(ctx) == "primary"
def voice_allowed(intake_locked: bool) -> bool                    # return not intake_locked
```

`ROLE_QUESTIONS` (in `config.py`): dict `role -> list[dict]`, each `{"question_id","text_en","text_ur","type","maps_to","choices"}`; `type` in `text | yesno | amount | choice`; `maps_to` in `key_facts | existing_evidence | within_limitation_period | procedural_defect_flag | disputed_amount_pkr | side | None`.

| Role | id | text_en | text_ur | type | maps_to |
|---|---|---|---|---|---|
| Defendant / Accused | d1 | Were you formally served a notice, summons or FIR copy? When? | کیا آپ کو باقاعدہ نوٹس، سمن یا ایف آئی آر کی نقل ملی؟ کب؟ | text | key_facts |
| Defendant / Accused | d2 | What documents or proof support your side (agreements, receipts, cheques, messages)? | آپ کے موقف کی تائید میں کون سی دستاویزات یا ثبوت ہیں (معاہدے، رسیدیں، چیک، پیغامات)؟ | text | existing_evidence |
| Defendant / Accused | d3 | Do you believe the claim or complaint was filed after the legal time limit? | کیا آپ سمجھتے ہیں کہ دعویٰ یا شکایت قانونی میعاد کے بعد دائر کی گئی؟ | yesno | within_limitation_period (answer yes -> `False`) |
| Defendant / Accused | d4 | Is there a defect in the case against you (wrong court, missing verification, no jurisdiction)? | کیا آپ کے خلاف مقدمے میں کوئی نقص ہے (غلط عدالت، تصدیق کی کمی، عدم دائرہ اختیار)؟ | yesno | procedural_defect_flag |
| Defendant / Accused | d5 | What amount is claimed against you in PKR, if any? | آپ کے خلاف کتنی رقم (روپے میں) طلب کی گئی ہے، اگر کوئی ہے؟ | amount | disputed_amount_pkr |
| Plaintiff / Petitioner | p1 | What exact relief are you seeking from the court? | آپ عدالت سے کیا ریلیف مانگ رہے ہیں؟ | text | key_facts |
| Plaintiff / Petitioner | p2 | What documents or proof do you hold (deeds, agreements, receipts, cheques, witnesses)? | آپ کے پاس کون سی دستاویزات یا ثبوت ہیں (دستاویزات، معاہدے، رسیدیں، چیک، گواہ)؟ | text | existing_evidence |
| Plaintiff / Petitioner | p3 | Is your case within the legal time limit? | کیا آپ کا مقدمہ قانونی میعاد کے اندر ہے؟ | yesno | within_limitation_period (answer yes -> `True`) |
| Plaintiff / Petitioner | p4 | Has the other side raised any objection to maintainability or jurisdiction? | کیا مخالف فریق نے قابلِ سماعت ہونے یا دائرہ اختیار پر اعتراض اٹھایا ہے؟ | yesno | procedural_defect_flag |
| Plaintiff / Petitioner | p5 | What amount is in dispute in PKR, if any? | تنازعے کی رقم (روپے میں) کتنی ہے، اگر کوئی ہے؟ | amount | disputed_amount_pkr |
| Advocate / Lawyer | a1 | Which forum and stage is the matter at (e.g. Civil Court, evidence stage)? | معاملہ کس فورم اور کس مرحلے پر ہے (مثلاً سول کورٹ، شہادت کا مرحلہ)؟ | text | key_facts |
| Advocate / Lawyer | a2 | Which side do you represent? | آپ کس فریق کی نمائندگی کر رہے ہیں؟ | choice (`["Plaintiff / Petitioner / Complainant","Defendant / Accused / Respondent"]`) | side |
| Advocate / Lawyer | a3 | What evidence is already on record or available? | کون سا ثبوت ریکارڈ پر ہے یا دستیاب ہے؟ | text | existing_evidence |
| Advocate / Lawyer | a4 | Is the matter within limitation? | کیا معاملہ میعاد کے اندر ہے؟ | yesno | within_limitation_period (yes -> `True`) |
| Advocate / Lawyer | a5 | Is there any maintainability or procedural objection? | کیا قابلِ سماعت ہونے یا طریقۂ کار پر کوئی اعتراض ہے؟ | yesno | procedural_defect_flag |
| Researcher / Student | r1 | What legal question are you researching? | آپ کس قانونی سوال پر تحقیق کر رہے ہیں؟ | text | key_facts |
| Researcher / Student | r2 | Should we focus on statutes, precedents, or timelines? | کیا ہم قوانین، نظائر یا ٹائم لائن پر توجہ دیں؟ | text | key_facts |
| Researcher / Student | r3 | Is there a specific court or city to focus on? | کیا کسی خاص عدالت یا شہر پر توجہ دینی ہے؟ | text | key_facts |

`apply_answer`: finds the question by id; appends `{"question_id","question","answer"}` (all `str`) to `ctx.role_qa_pairs`, replacing an earlier pair with the same id; applies `maps_to` (`yesno` unparseable -> no change, never an exception; `amount` uses `parse_amount_pkr`, unparseable -> no change; `text` -> append the stripped answer to the target list when non-empty); empty answers are allowed and recorded as `""` without side effects. Returns the same ctx (mutated).

`resolve_side(ctx)`:
- `Defendant / Accused`: `"primary"` if `case_category == "Criminal"` else `"opposing"`.
- `Plaintiff / Petitioner`: `"opposing"` if `case_category == "Criminal"` else `"primary"`.
- `Advocate / Lawyer`: read the `a2` answer; starts with `"Defendant"` -> same as the Defendant rule; starts with `"Plaintiff"` -> same as the Plaintiff rule; missing -> `"primary"`.
- `Researcher / Student` / `None`: `"primary"`.

### 7.3 Role Q&A UI rule
Follow-up questions use `st.text_input` / `st.radio` / `st.selectbox` only. After `submit_case`, `st.session_state.intake_locked = True` and `voice_allowed(True)` returns `False`, so the audio widget is not rendered and `voice_locked_msg` appears instead.

## 8. Analytics, ML and Agents

### 8.1 `src/analytics/rag_and_bench.py`

```python
def normalize_section(s: str) -> str | None           # reuse extract_sections(s)[0] if any, else None
def match_statutes(ctx: CaseContext, k: int = 10) -> tuple[list[dict], list[str]]   # (matched_statutes, warnings)
def find_precedents(ctx: CaseContext, k: int = 8) -> list[dict]                    # precedent_timeline dicts
def bench_stats(conn, court: str, category: str, exclude_record_id: str | None = None) -> dict
    # {"win_rate": float in [0,1] smoothed, "avg_months": float, "n": int, "level": "court+category"|"category"|"global"|"default"}
def get_live_stats(conn=None) -> dict
```

- `match_statutes`: (1) explicit: for each `ctx.extracted_sections` item, `SELECT * FROM legal_records WHERE record_type='statute' AND applicable_laws_json LIKE ?` with `'%"<section>"%'` -> `score=1.0, match_type="explicit"`. (2) semantic: `indexer.search(query, "statute", k=20)` where `query = ctx.raw_input_text + " " + " ".join(ctx.key_facts)` (truncate 2000 chars); keep `score >= MIN_SCORE[embedder]`; add `+0.08` when `case_category` equals the context category; dedupe by `record_id`, explicit first; cap `k`. (3) `relevance_note`: if Gemini is available, one JSON call mapping `record_id -> one-sentence explanation of why this provision may apply, using only the supplied statute summaries`; else `f"Matched by {match_type} similarity; verify against the official text."`. All dicts have exactly the keys in section 4.3. If nothing matched return `[]`; never fail.
- `find_precedents`: `indexer.search(query, "judgment", k=40)`; rerank `final = score + 0.08*(same category) + 0.04*(same city) + 0.04*(same court)`; take top `k`; build dicts via `fetch_records`; `duration_months = months_between(date_filed, date_decided)`; `outcome` = `"Won"|"Lost/Dismissed"|"Undetermined"` from `outcome_label`; `is_synthetic = record_id.startswith("SYN-")`; sort by `date_decided` descending, `None` last. Empty index -> `[]`.
- `bench_stats`: cohort = judgments with `outcome_label IS NOT NULL` and same `court_or_forum` and `case_category`, excluding `exclude_record_id`. If `n >= MIN_COHORT` use it; else same category; else all; else defaults (`DEFAULT_BENCH_WIN_RATE_PCT/100`, `DEFAULT_BENCH_AVG_MONTHS`, `level="default"`). `win_rate = (wins + 1) / (n + 2)` (Laplace). `avg_months` = mean of non-null `months_between` values, fallback `DEFAULT_BENCH_AVG_MONTHS`. Cohort level is chosen by the **same rule** in training (leave-one-out) and inference.
- `get_live_stats`: returns `{"totals": {"records","judgments","statutes","real_judgments","win_rate_pct","avg_months"}, "by_category": [{"case_category","total","wins","win_rate_pct"}], "by_city": [{"city","total","win_rate_pct"}], "by_court": [{"court_or_forum","total","avg_months"}], "recent": [{"title_or_citation","court_or_forum","city","date_decided","outcome"}]}` computed with SQL group-by on `outcome_label IS NOT NULL` judgments; empty DB returns zeros and empty lists. `recent` = 10 latest `date_decided`.

### 8.2 `src/ml/win_predictor.py`

Feature contract (exact order, 13 features):

```python
FEATURE_COLUMNS = ["category_id", "city_id", "court_id", "amount_log", "amount_missing", "num_sections",
                   "num_evidence", "within_limitation", "procedural_defect", "has_documentary_evidence",
                   "has_witness_evidence", "bench_win_rate", "bench_avg_months"]
FEATURE_DISPLAY = {"category_id": "Case category", "city_id": "City", "court_id": "Court / forum",
    "amount_log": "Disputed amount", "amount_missing": "Amount not stated", "num_sections": "Number of legal sections cited",
    "num_evidence": "Breadth of evidence", "within_limitation": "Within limitation period",
    "procedural_defect": "Procedural defect", "has_documentary_evidence": "Documentary evidence",
    "has_witness_evidence": "Witness evidence", "bench_win_rate": "Forum historical win rate",
    "bench_avg_months": "Forum average duration"}
```

Functions:

```python
def context_to_case_features(ctx: CaseContext) -> dict
def record_to_case_features(rec: dict) -> dict
def build_feature_row(cf: dict, bench_win_rate: float, bench_avg_months: float) -> list[float]
def train_model(force: bool = False) -> dict            # returns meta dict; never raises
def load_model() -> dict | None
def predict(ctx: CaseContext, warnings: list[str] | None = None) -> PredictionOutput
```

`case_features` dict keys (same for both converters): `category, city, court, amount_pkr (float|None), num_sections (int), num_evidence (int, capped 6), within_limitation (bool), procedural_defect (bool), has_documentary_evidence (bool), has_witness_evidence (bool)`.
- `evidence_text`: **ctx** -> `" ".join([raw_input_text] + existing_evidence + key_facts)`; **record** -> `case_summary`. `has_documentary_evidence = contains_any(evidence_text, DOC_EVIDENCE_KW)`, `has_witness_evidence = contains_any(evidence_text, WITNESS_KW)`, `num_evidence` = number of distinct keywords from both lists found (capped 6).
- ctx: `amount_pkr = disputed_amount_pkr`, `num_sections = len(extracted_sections)`, `within_limitation = within_limitation_period`, `procedural_defect = procedural_defect_flag`. record: `amount_pkr = parse_amount_pkr(case_summary)`, `num_sections = len(json.loads(applicable_laws_json))`, `within_limitation = not contains_any(case_summary, LIMITATION_BARRED_KW)`, `procedural_defect = contains_any(case_summary, DEFECT_KW)`. Unknown city/court map to ids `len(CITIES)` / `len(COURTS)`.
- `build_feature_row`: `[CATEGORY_TO_ID[cat], CITY_TO_ID.get(city, len(CITIES)), COURT_TO_ID.get(court, len(COURTS)), log1p(amount) if amount and amount>0 else 0.0, 0.0 if amount and amount>0 else 1.0, num_sections, num_evidence, float(within_limitation), float(procedural_defect), float(has_documentary_evidence), float(has_witness_evidence), bench_win_rate, bench_avg_months]` as `float`. Length must equal `len(FEATURE_COLUMNS)`.

Training:
- Dataset = judgments with `outcome_label IS NOT NULL`. Real records get `sample_weight=1.0`, `SYN-` records `0.5`. Bench features are **leave-one-out** (`bench_stats(..., exclude_record_id=rec_id)`).
- If `n < 20` or only one class present -> do not train; write meta `{"mode":"heuristic","reason":...}` and `predict` uses the heuristic below.
- Else: `XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42, n_jobs=1)`. If `xgboost` import fails use `sklearn.ensemble.GradientBoostingClassifier(random_state=42)`. Metrics: if `n >= 40` stratified 80/20 split reporting accuracy and AUC (AUC `None` if one class in test), else 5-fold stratified CV mean accuracy (folds = `min(5, minority_class_count)`, skip CV if `< 2`). Refit on all data. Save with `joblib.dump({"model": clf, "feature_columns": FEATURE_COLUMNS, "background": X_median_row(list[float]), "meta": meta}, MODEL_PATH)` and `meta` JSON to `MODEL_META_PATH`: `{"mode":"model","algo","n_train","n_real","n_synthetic","accuracy","auc","trained_at_utc","db_signature","feature_columns"}`.
- `load_model`: returns `None` if the file is missing/corrupt or `feature_columns != FEATURE_COLUMNS` (pipeline then retrains).

Heuristic fallback (used when no model): `z = -0.2 + 1.1*docs + 0.5*witness - 1.7*(not within_limitation) - 1.5*defect + 0.1*min(num_sections,4) + 1.2*(bench_win_rate - 0.5)`; `p = 1/(1+exp(-z))`. Drivers are the signed terms normalised the same way as SHAP (below).

`predict(ctx)`:
1. `bench = bench_stats(conn, ctx.court_jurisdiction, ctx.case_category)`; `cf = context_to_case_features(ctx)`; `row = build_feature_row(cf, bench["win_rate"], bench["avg_months"])`.
2. `p_primary = model.predict_proba([row])[0][1]` (or heuristic).
3. `primary = is_primary_party_side(ctx)`; `win_probability_pct = round(100*p_primary if primary else 100*(1-p_primary), 1)`, clipped to `[0.0, 100.0]`. `bench_win_rate_pct = round(100*bench["win_rate"] if primary else 100*(1-bench["win_rate"]), 1)`; `bench_avg_months = round(bench["avg_months"], 1)`.
4. **SHAP:** `shap.TreeExplainer(model)` -> `shap_values(np.array([row]))`; for a list/3-D output take the positive-class slice; `impact_pct_i = 100*|v_i| / sum(|v|)` (all zeros -> all `0.0`); `direction = "increases"` if `v_i > 0` else `"decreases"`, **inverted when `primary` is False** (so directions are from the user's perspective). Keep the top 6 by `impact_pct`, round to 1 decimal, `feature = FEATURE_DISPLAY[name]`. If SHAP raises (version mismatch, etc.) fall back to **ablation**: for each feature replace its value with `background[i]`, `v_i = p_full - p_ablated`; same normalisation; append the warning `"SHAP unavailable; used ablation-based explanation."`.
5. **What-if** (counterfactual re-predictions on controllable features only): if `has_documentary_evidence` is false -> set `has_documentary_evidence=1, num_evidence=min(num_evidence+1,6)`; if `has_witness_evidence` false -> set it to `1`; if `procedural_defect` true -> `0`. For each, compute the user-perspective delta in percentage points; keep those with `delta >= 1.0`; strings: `f"Obtain and file documentary proof (agreements, receipts, registered deeds, bank records): about +{delta:.1f} points"`, `f"Secure a credible witness or affidavit: about +{delta:.1f} points"`, `f"Cure or avoid the procedural defect (jurisdiction, verification, maintainability): about +{delta:.1f} points"`. Sorted by delta descending. If none apply, `["Not found in verified database"]`.
6. `confidence_tier`: `n = bench["n"]`, `gap = abs(win_probability_pct - 50)`; `"High"` if `n >= 15 and gap >= 20`; `"Medium"` if `n >= 8 and gap >= 10`; else `"Low"`. If the model mode is heuristic, force `"Low"`.
7. Wrap steps in try/except: on any error return `PredictionOutput()` defaults plus warning `"Prediction failed: <message>"`.

### 8.3 `src/llm_clients.py`

```python
def gemini_generate_text(prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str | None
def gemini_generate_json(prompt: str, *, schema: type[BaseModel] | None = None, temperature: float = 0.1) -> dict | list | None
def gemini_ocr_pages(images_png: list[bytes], language_hint: str = "English") -> str | None   # (re-exported by auto_reader)
def gemini_ocr_pdf_bytes(pdf_bytes: bytes) -> str | None
def groq_chat_text(messages: list[dict], temperature: float = 0.3) -> str | None
def groq_chat_json(messages: list[dict], temperature: float = 0.2) -> dict | list | None
def groq_transcribe(audio_bytes: bytes, filename: str, language: str | None, prompt: str | None) -> str | None
def parse_json_loose(text: str) -> dict | list | None   # strips ```json fences, extracts the first {...} or [...] block
```

- Gemini: `from google import genai; from google.genai import types; client = genai.Client(api_key=settings.gemini_api_key)`; `client.models.generate_content(model=settings.gemini_model, contents=..., config=types.GenerateContentConfig(temperature=..., system_instruction=system, response_mime_type="application/json" for JSON))`. Binary parts: `types.Part.from_bytes(data=b, mime_type="image/png")`. Response text via `response.text`; if `None` -> return `None`.
- Groq: `from groq import Groq; client = Groq(api_key=...)`; chat: `client.chat.completions.create(model=settings.groq_llm_model, messages=messages, temperature=..., response_format={"type": "json_object"})` for JSON mode (Groq JSON mode needs the word "JSON" in the prompt, so every JSON prompt includes it and a top-level **object**: when a list is wanted, request `{"items":[...]}` and unwrap).
- Every wrapper: returns `None` if the key is missing; enforces a **global per-provider minimum interval** (`time.monotonic()` + `threading.Lock`) of `gemini_min_interval` / `groq_min_interval`; retries up to 3 times with exponential backoff (2s, 4s, 8s, honouring `Retry-After` when present) on rate-limit/5xx/connection errors; logs and returns `None` after the last failure; never raises. Clients are created lazily and cached.
- Schema-validated JSON: after `parse_json_loose`, if `schema` is given run `schema.model_validate`; on `ValidationError` retry once with a repair prompt; then return `None`.

### 8.4 `src/agents/debate_and_drafter.py`

```python
def scrub_citations(text: str, allowed: set[str]) -> str
def build_allowed_citations(statutes: list[dict], precedents: list[dict]) -> set[str]
def generate_debate(ctx, statutes, precedents, prediction, warnings) -> list[dict]
def deterministic_debate(ctx, statutes, precedents) -> list[dict]
def select_draft_type(ctx: CaseContext) -> str
def generate_draft(bundle: AnalysisBundle, draft_type: str | None = None) -> str     # returns path string; raises PermissionError if not advocate
def build_docx(bundle, draft_type, out_path) -> None
```

- `scrub_citations`: replaces every `CITATION_REGEX` match not found (case-insensitively, whitespace-normalised) in `allowed` with `"[citation removed: not in verified database]"`. `allowed` contains only non-synthetic precedent citations (`title_or_citation` for records whose id does not start with `SYN-`), statute titles, and each statute's `applicable_laws` strings.
- `generate_debate`: **primary Groq** (`groq_chat_json`) with a system prompt: *You are an adversarial legal analyst for Pakistani courts. Use ONLY the supplied statutes and precedents. Output a JSON object {"items":[{"issue","opposing_attack","cross_exam_question","defense_rebuttal"}]} with 3 to 5 items. Never invent case citations, case numbers, dates or judge names.* **Fallback Gemini** (`gemini_generate_json`, same prompt), then `deterministic_debate`. Validation: each item must contain the four keys as non-empty strings (coerce `str`), apply `scrub_citations` to every value, cap at 5; fewer than 3 valid items -> top up from `deterministic_debate`. The prompt context is JSON of `{case: ctx minus raw_input_text truncated to 3000 chars, statutes: [title, summary], precedents: [citation if non-synthetic else "illustrative sample", outcome, duration_months], prediction: {win_probability_pct, shap_drivers}}`. The user's side (from `resolve_side`) is stated: the debate argues **against** the user's position (`opposing_attack`) and supplies `defense_rebuttal` for the user's side.
- `deterministic_debate`: builds items from templates over the top matched statutes (issue = statute heading; attack = `"The opposing side may argue that {heading} is not satisfied on the available evidence."`; question = `"Which document or witness proves each ingredient of {heading}?"`; rebuttal = `"Rely on {evidence list or 'the evidence to be produced'} and the statutory text of {title}."`), plus fixed items for limitation (when `within_limitation_period` is false or unknown) and for procedural defect (when `procedural_defect_flag`). Always returns at least 3 items (pad with a generic evidence issue, a jurisdiction issue and a relief issue).
- `select_draft_type`: `side = resolve_side(ctx)`. `Tax` -> `"Tax Appeal Memorandum"`; `Family` -> `"Family Petition"`; `Criminal` -> `"Bail Application"` if side is primary else `"General Legal Memorandum"`; `Property|Business/Contract|Civil` -> `"Plaint"` if side is primary else `"Written Statement"`; override to `"Legal Notice"` when the extracted facts contain the word `notice` and no court filing is mentioned (`no suit`, `not yet filed`).
- `generate_draft`: `if not bundle.case_context.is_advocate: raise PermissionError("Drafting is available only to the Advocate / Lawyer role.")`. Output path `data/generated_drafts/{case_id}_{draft_type_slug}_{YYYYmmdd_HHMMSS}.docx` (slug = lowercase, non-alphanumerics -> `_`). Create the directory if missing.
- `build_docx` (python-docx): sections in order: court heading (`court_jurisdiction`, `city`), title (`draft_type`), "Parties" (`NOT_PROVIDED` unless parties are in `role_qa_pairs`), "Facts" (numbered `key_facts`; if empty, the first 800 chars of `raw_input_text`), "Applicable Law" (matched statutes: title + `relevance_note`), "Grounds" (generated by Gemini or Groq from supplied statutes/facts only, passed through `scrub_citations`; if no LLM, one deterministic ground per matched statute), "Prayer" (category/draft-specific standard prayer text; e.g. bail: *"It is therefore respectfully prayed that the petitioner/accused be admitted to bail on such terms as this Hon'ble Court deems fit."*), "Verification", signature block `"Advocate for the {Party}"` with `NOT_PROVIDED` for name/enrolment number. Header: `"DRAFT FOR ADVOCATE REVIEW - AI-generated"`. Footer: the English `DISCLAIMER`. Precedents are cited **only** if non-synthetic. If `language_preference` is `Urdu`, append a short "Urdu Summary" section (Gemini/Groq translation of the facts; skip silently with a warning if no LLM) with `paragraph._p.get_or_add_pPr()` containing `<w:bidi/>`, right alignment and font `Jameel Noori Nastaleeq` (falls back to Arial in Word). Save with `document.save(out_path)`; verify the file exists and is `> 0` bytes before returning.

### 8.5 `src/pipeline.py`

```python
def ensure_ready(force: bool = False) -> dict
    # init_db -> run_downloader -> process_new_files -> seed_offline_bootstrap if real judgments < 30 -> build_index -> train_model (if model missing/stale/db_signature changed)
    # returns {"records","statutes","judgments","real_judgments","bootstrap_seeded","index_vectors","embedder","model_mode","gemini","groq","warnings"}
def run_analysis(ctx: CaseContext, generate_draft: bool = False) -> tuple[AnalysisBundle, list[str]]
def main(argv: list[str]) -> None   # `bootstrap` and `smoke` subcommands
```

`run_analysis` order: (1) `ensure_ready()` if the DB is missing, (2) `match_statutes`, (3) `find_precedents`, (4) `predict`, (5) `generate_debate`, (6) if `generate_draft and ctx.is_advocate` -> `generate_draft` and set `draft_docx_path`; if `generate_draft` is requested by a non-advocate: do not draft, append warning `"Drafting is available only to the Advocate / Lawyer role."`, `draft_docx_path=None`. Each step is individually wrapped in try/except so a failure yields an empty/default result for that step plus a warning, never an exception to the caller. CLI: `python -m src.pipeline bootstrap` (run `ensure_ready`, print the summary dict as JSON) and `python -m src.pipeline smoke` (bootstrap, parse a built-in Urdu/English sample, analyse as `Advocate / Lawyer` with `generate_draft=True`, print the bundle's top-level keys and `draft_docx_path`).

## 9. Edge Cases (must all be handled without exceptions)

| Situation | Required behaviour |
|---|---|
| No keys, no network | Bootstrap statutes + 60 synthetic judgments, hashing embedder, trained model, deterministic debate; UI shows warnings |
| `sentence-transformers` model cannot download | `hashing_fallback` embedder; meta records it; rebuild index if embedder name changes |
| Empty text submitted | `parse_case_text` returns defaults + warning `"Empty input"`; UI disables analysis until text exists |
| Text > 15,000 chars | LLM calls get the first 15,000; local parsing uses the full text |
| Urdu digits / Roman Urdu | `normalize_digits`; keyword lists contain Urdu forms; Roman Urdu is treated as English text for keyword matching |
| Audio > 25 MB / wrong format / empty transcript | status code returned, UI shows a typed-input message |
| Voice after intake lock | widget not rendered; `voice_allowed(True) is False` |
| Encrypted/corrupt PDF | skipped, recorded as `processed_files.json` method `"none"`, warning added |
| Scanned PDF without Gemini key | digital text if any, else skip with warning |
| Single-class or `< 20` labelled judgments | heuristic predictor, `confidence_tier="Low"` |
| SHAP/XGBoost version mismatch | ablation explanation + warning; GBM fallback if XGBoost import fails |
| FAISS index missing or empty | statutes/precedents `[]`, pipeline continues |
| Parallel Streamlit sessions | new SQLite connection per call, WAL mode, `timeout=30` |
| Statute not in DB for an extracted section | omitted silently from `matched_statutes` (never fabricated) |
| LLM returns invalid JSON | `parse_json_loose`, one repair retry, then deterministic fallback |
| LLM emits a citation outside the verified set | replaced with `[citation removed: not in verified database]` |
| `role` is `None` or Researcher | side `"primary"`, drafting locked |
| Non-Pakistani law in the text | warning only; analysis uses Pakistani law |
| Windows paths / non-UTF-8 files | `pathlib` everywhere; decode with the fallback chain |

## 10. UI Layer

### 10.1 `ui/app.py` (Streamlit)

Session state keys (exact): `lang` (`"EN"|"UR"`, default `"EN"`), `stage` (`"intake"|"role"|"analysis"`), `ctx` (`CaseContext|None`), `case_text` (str, the editable box), `voice_transcript` (str|None), `intake_locked` (bool), `qa_index` (int), `bundle` (`AnalysisBundle|None`), `warnings` (list[str]), `draft_path` (str|None).

Startup: `@st.cache_resource def _ready(): return ensure_ready()`; show warnings from the returned dict in an `st.expander`. `st.set_page_config(page_title="Adalat AI", layout="wide")`.

Layout:
1. Header: `app_title`, `tagline`, language toggle `st.radio("EN / اردو", ["EN","UR"], horizontal=True, key="lang")`. When `lang == "UR"` inject once via `st.markdown(..., unsafe_allow_html=True)` a `<style>` with `@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');` and `html, body, [class*="st-"] {direction: rtl; text-align: right; font-family: 'Noto Nastaliq Urdu', serif;}`; for `EN` inject nothing. Always show the localized `disclaimer`.
2. **Step 1, Intake** (stage `intake`):
   - `st.text_area(t("case_box_label"), key="case_text", height=200, help=t("case_box_help"))`.
   - If `voice_allowed(st.session_state.intake_locked)`: `st.audio_input(t("voice_label"))` **and** `st.file_uploader(..., type=["wav","mp3","m4a","ogg"])`. On new audio -> `transcribe_audio(...)`; on `"ok"` **append** the transcript to `st.session_state.case_text` (the user can edit it) and store `voice_transcript`; on any other status show `no_key_msg` or the status text. Only transcribe each distinct audio blob once (hash it).
   - `st.file_uploader(t("upload_label"), type=["pdf","png","jpg","jpeg","webp"])` -> `extract_text_from_bytes` (Gemini vision for scans) -> append to `case_text`; show the extraction method.
   - Button `submit_case`: requires non-empty `case_text`; runs `parse_case_text(case_text, voice_transcript, language_preference)` with `language_preference = {"EN": "English", "UR": "Urdu"}[lang]`; sets `ctx`, `intake_locked=True`, `stage="role"`.
3. **Step 2, Role** (stage `role`): `st.selectbox` over `ROLES` (display via `ROLE_LABELS[lang]`, stored value English) -> `ctx.set_role(...)`; then ask `get_questions(role, lang)` one at a time with typed widgets (`yesno` -> `st.radio(["Yes","No"])` mapped to `"yes"/"no"`; `choice` -> `st.radio(choices)`; `amount`/`text` -> `st.text_input`); `next_question` calls `apply_answer`; after the last question or on "Skip", show `analyze`. **No audio widget in this stage.**
4. **Step 3, Analysis** (stage `analysis`): `run_analysis(ctx, generate_draft=False)` once, cached in `bundle`. Render: win probability metric + confidence, `bench_win_rate_pct`, `bench_avg_months`; SHAP drivers as a Plotly horizontal bar (green for `increases`, red for `decreases`); `what_if_improvements`; matched statutes table (`title_or_citation`, `relevance_note`, `score`); similar-precedents table and a Plotly timeline (`px.timeline` or scatter of `date_filed -> date_decided`, skipping rows without dates), with a `Synthetic` marker column from `is_synthetic`; debate as expanders (one per item with `issue`, `opposing_attack`, `cross_exam_question`, `defense_rebuttal`); `synthetic_badge` when `real_judgments < 30`.
5. **Drafting block:** if `ctx.is_advocate` render `draft_button` -> `run_analysis(ctx, generate_draft=True)` (or call `generate_draft(bundle)` directly) and `st.download_button(t("download_draft"), data=open(path,"rb").read(), file_name=Path(path).name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")`. Otherwise show `draft_locked` and **no button**.
6. **Live analytics panel** (always visible at the bottom or in a sidebar tab, wrapped in `@st.fragment(run_every=30)`): KPI row (`kpi_records`, `kpi_judgments`, `kpi_statutes`, `kpi_win_rate`, `kpi_avg_months`) from `get_live_stats()["totals"]`; bar chart win rate by category; bar chart win rate by city; bar chart average months by court; table of recent decisions. A "Refresh" button calls `st.rerun()`.
7. `reset` button clears all session keys above except `lang`.

Widgets must have unique `key=`s. Never call `st.experimental_*`. Wrap each stage in try/except showing `error_generic` plus the exception message; the app must never show a traceback.

### 10.2 `UI_STRINGS` (in `config.py`, keys identical for `EN` and `UR`)

```python
UI_STRINGS = {
 "EN": {"app_title": "Adalat AI", "tagline": "Pakistani Legal Intelligence, Predictive Litigation & Live Dashboard",
  "step_intake": "1. Describe your case", "case_box_label": "Case details (editable)",
  "case_box_help": "Type, or record your voice once. Review and edit before submitting.",
  "voice_label": "Record or upload voice (first entry only)", "upload_label": "Upload scanned PDF or image",
  "submit_case": "Submit case", "role_header": "2. Your role", "role_select": "Select your role",
  "answer_label": "Your answer (typed)", "next_question": "Next", "analyze": "Analyze case",
  "analysis_header": "3. Analysis", "win_prob": "Estimated chance of success", "confidence": "Confidence",
  "bench_win": "Forum win rate", "bench_avg_months": "Forum average duration (months)",
  "shap_header": "What drives this estimate", "what_if_header": "What could improve your position",
  "statutes_header": "Matched statutes", "precedents_header": "Similar precedents",
  "timeline_header": "Precedent timeline", "debate_header": "Adversarial debate",
  "draft_header": "Draft (Advocates only)", "draft_locked": "Drafting is available only to the Advocate / Lawyer role.",
  "draft_button": "Generate Word draft", "download_draft": "Download .docx",
  "synthetic_badge": "Includes synthetic bootstrap samples (not real judgments)",
  "analytics_header": "Live analytics", "kpi_records": "Records", "kpi_judgments": "Judgments", "kpi_statutes": "Statutes",
  "kpi_win_rate": "Overall win rate", "kpi_avg_months": "Average duration (months)",
  "not_found": "Not found in verified database",
  "voice_locked_msg": "Voice input is only for the first entry. Please type your answers.",
  "no_key_msg": "Voice transcription is unavailable (no Groq key). Please type your case.",
  "error_generic": "Something went wrong. Please try again.", "reset": "Start over"},
 "UR": {"app_title": "عدالت AI", "tagline": "پاکستانی قانونی ذہانت، مقدمے کی پیش گوئی اور لائیو ڈیش بورڈ",
  "step_intake": "۱۔ اپنا مقدمہ بیان کریں", "case_box_label": "مقدمے کی تفصیل (قابلِ ترمیم)",
  "case_box_help": "ٹائپ کریں یا ایک بار آواز ریکارڈ کریں۔ جمع کروانے سے پہلے جائزہ لے کر ترمیم کریں۔",
  "voice_label": "آواز ریکارڈ یا اپ لوڈ کریں (صرف پہلی بار)", "upload_label": "اسکین شدہ پی ڈی ایف یا تصویر اپ لوڈ کریں",
  "submit_case": "مقدمہ جمع کریں", "role_header": "۲۔ آپ کا کردار", "role_select": "اپنا کردار منتخب کریں",
  "answer_label": "آپ کا جواب (ٹائپ کریں)", "next_question": "اگلا", "analyze": "مقدمے کا تجزیہ کریں",
  "analysis_header": "۳۔ تجزیہ", "win_prob": "کامیابی کا تخمینی امکان", "confidence": "اعتماد کی سطح",
  "bench_win": "فورم میں کامیابی کی شرح", "bench_avg_months": "فورم میں اوسط مدت (ماہ)",
  "shap_header": "اس تخمینے کے محرکات", "what_if_header": "کیا چیز آپ کی پوزیشن بہتر کر سکتی ہے",
  "statutes_header": "متعلقہ قوانین", "precedents_header": "ملتی جلتی نظیریں",
  "timeline_header": "نظیروں کی ٹائم لائن", "debate_header": "مخالفانہ بحث",
  "draft_header": "مسودہ (صرف وکلاء کے لیے)", "draft_locked": "مسودہ سازی صرف وکیل کے کردار کے لیے دستیاب ہے۔",
  "draft_button": "ورڈ مسودہ تیار کریں", "download_draft": ".docx ڈاؤن لوڈ کریں",
  "synthetic_badge": "اس میں مصنوعی ابتدائی نمونے شامل ہیں (اصل فیصلے نہیں)",
  "analytics_header": "لائیو تجزیات", "kpi_records": "ریکارڈ", "kpi_judgments": "فیصلے", "kpi_statutes": "قوانین",
  "kpi_win_rate": "مجموعی کامیابی کی شرح", "kpi_avg_months": "اوسط مدت (ماہ)",
  "not_found": "تصدیق شدہ ڈیٹا بیس میں نہیں ملا",
  "voice_locked_msg": "آواز کا اندراج صرف پہلی بار کے لیے ہے۔ براہِ کرم جوابات ٹائپ کریں۔",
  "no_key_msg": "آواز کی نقل دستیاب نہیں (گروق کی موجود نہیں)۔ براہِ کرم مقدمہ ٹائپ کریں۔",
  "error_generic": "کچھ غلط ہو گیا۔ براہِ کرم دوبارہ کوشش کریں۔", "reset": "دوبارہ شروع کریں"},
}
def t(lang: str, key: str) -> str: return UI_STRINGS.get(lang, UI_STRINGS["EN"]).get(key, UI_STRINGS["EN"].get(key, key))
```

### 10.3 `ui/api.py` (optional FastAPI for the React `Adalat_AI` workspace, `src/routes/index.tsx`)

`app = FastAPI(title="Adalat AI")`; `CORSMiddleware` allowing `http://localhost:5173`, `http://localhost:3000` and `http://127.0.0.1:5173`; `@app.on_event("startup")` (or lifespan) calls `ensure_ready()` once. Run: `uvicorn ui.api:app --port 8000`.

| Method + path | Request | Response |
|---|---|---|
| `GET /health` | none | `{"status":"ok","gemini":bool,"groq":bool}` |
| `GET /role/questions?role=<ROLE>&lang=EN\|UR` | query | `list[{"question_id","text","type","maps_to","choices"}]` |
| `POST /intake/voice` | multipart `file`, form `language_preference` | `{"transcript": str, "status": str}` (client puts `transcript` into `#case-text`) |
| `POST /intake/ocr` | multipart `file` | `{"text": str, "method": str}` |
| `POST /intake/text` | `{"raw_input_text": str, "voice_transcript": str\|null, "language_preference": str}` | `{"case_context": CaseContext, "warnings": [str]}` |
| `POST /role/answer` | `{"case_context": CaseContext, "question_id": str, "answer": str, "role": str\|null, "lang": "EN"\|"UR"}` | `{"case_context": CaseContext}` |
| `POST /analyze` | `{"case_context": CaseContext, "generate_draft": bool}` | `{"bundle": AnalysisBundle, "warnings": [str]}` |
| `GET /stats` | none | `get_live_stats()` result |
| `GET /drafts/{filename}` | path | `FileResponse` (`.docx`), 404 for unknown names, reject any `filename` containing `/`, `\\` or `..` |

All JSON uses the exact snake_case field names of section 4. `POST /analyze` re-validates `CaseContext` and calls `set_role(ctx.user_role)` so `is_advocate` cannot be spoofed by sending `is_advocate: true` (the server recomputes it). Drafting with a non-advocate context returns the bundle with `draft_docx_path: null` and the warning.

TypeScript mirror for the React workspace (same names):

```ts
export type Role = "Defendant / Accused" | "Plaintiff / Petitioner" | "Advocate / Lawyer" | "Researcher / Student";
export interface CaseContext { case_id: string; raw_input_text: string; voice_transcript: string | null; city: string;
  court_jurisdiction: string; case_category: string; extracted_sections: string[]; disputed_amount_pkr: number | null;
  key_facts: string[]; existing_evidence: string[]; within_limitation_period: boolean; procedural_defect_flag: boolean;
  user_role: Role | null; is_advocate: boolean; role_qa_pairs: Record<string, string>[];
  language_preference: "English" | "Urdu" | "Roman Urdu"; }
export interface PredictionOutput { win_probability_pct: number; confidence_tier: string;
  shap_drivers: { feature: string; impact_pct: number; direction: "increases" | "decreases" }[];
  what_if_improvements: string[]; bench_win_rate_pct: number; bench_avg_months: number; }
export interface AnalysisBundle { case_context: CaseContext; matched_statutes: Record<string, unknown>[];
  precedent_timeline: { citation: string; city: string; court: string; date_filed: string | null; date_decided: string | null;
    duration_months: number | null; judge_or_bench: string; judge_decision: string; outcome: string }[];
  prediction: PredictionOutput; adversarial_debate: { issue: string; opposing_attack: string; cross_exam_question: string; defense_rebuttal: string }[];
  draft_docx_path: string | null; }
```

React element ids to keep: `case-text` (editable textarea), `voice-input` (first-entry only, removed after submit), `upload-input`, `role-select`, `lang-toggle` (`EN / اردو`), `analyze-btn`, `draft-btn` (rendered only when `case_context.is_advocate`).

## 11. Tests (`tests/test_contracts.py`, must all pass with no keys and no network)

Set `os.environ["DISABLE_NETWORK_DOWNLOADS"]="1"` and clear both API keys with `monkeypatch`; use a temp copy of `DB_PATH` (monkeypatch `config.DB_PATH`, `config.PROCESSED_DIR`, `config.FAISS_DIR`, `config.MODELS_DIR` via a fixture that reloads the modules or injects paths).

1. `test_schema_fields`: `set(CaseContext.model_fields)==CASE_CONTEXT_FIELDS`, same for `PredictionOutput` and `AnalysisBundle`.
2. `test_db_columns`: `PRAGMA table_info(legal_records)` names equal `RECORD_COLUMNS` in order; inserting a statute with `outcome_label=1` is rejected/normalised to `NULL`.
3. `test_bootstrap_counts`: after `seed_offline_bootstrap`, statutes `== len(STATUTE_SEED)` (47), judgments `== 60`, all judgment ids start `SYN-`, and a second call adds 0 rows.
4. `test_feature_alignment`: for a synthetic record and an equivalent `CaseContext`, `context_to_case_features` and `record_to_case_features` return the same key set and `len(build_feature_row(...)) == len(FEATURE_COLUMNS) == 13`.
5. `test_predict_no_keys`: bootstrap -> `predict(ctx)` returns `0.0 <= win_probability_pct <= 100.0`, `shap_drivers` non-empty, each driver has `feature, impact_pct, direction`.
6. `test_side_flip`: same facts, `Defendant / Accused` vs `Plaintiff / Petitioner` on a `Property` case -> probabilities sum to `100.0 ± 0.2`.
7. `test_voice_lock`: `voice_allowed(True) is False`, `voice_allowed(False) is True`.
8. `test_advocate_gate`: `generate_draft` on a non-advocate bundle raises `PermissionError`; `run_analysis(..., generate_draft=True)` for a non-advocate returns `draft_docx_path is None` and a warning.
9. `test_docx_created`: advocate bundle -> file exists in `data/generated_drafts/`, size `> 0`, reopens with `docx.Document`.
10. `test_citation_scrub`: `"see PLD 2099 SC 1"` with empty allowed set contains `[citation removed: not in verified database]`.
11. `test_parse_amount_and_sections`: `"Rs. 25 lakh"` -> `2_500_000.0`; `"PKR 3 crore"` -> `30_000_000.0`; `"section 489-F PPC"` -> `["PPC s.489-F"]`; Urdu digits `"۲۵ لاکھ روپے"` -> `2_500_000.0`.
12. `test_parse_case_text_offline`: Karachi + cheque + PKR text -> `city=="Karachi"`, `case_category=="Criminal"` or `"Business/Contract"`, `extracted_sections` contains `PPC s.489-F` when mentioned, no exception.
13. `test_api_is_advocate_not_spoofable`: posting `is_advocate: true` with `user_role: "Researcher / Student"` yields `is_advocate == false` in the response (use `fastapi.testclient.TestClient`).

## 12. Verification Gate (definition of done)

Run in order from the project root; every command must exit 0 and show the expected result.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # keys may stay as placeholders
python -m src.pipeline bootstrap                         # expect JSON: statutes 47, judgments >= 60, index_vectors == records, model_mode "model", warnings explain missing keys/network
python -m src.pipeline smoke                             # expect bundle keys: case_context, matched_statutes, precedent_timeline, prediction, adversarial_debate, draft_docx_path; draft path ends .docx
pytest -q                                                # expect all tests in tests/test_contracts.py pass
streamlit run ui/app.py                                  # manual check below
uvicorn ui.api:app --port 8000                           # curl http://localhost:8000/health -> {"status":"ok",...}
```

Manual UI checklist:
1. Toggle `EN / اردو`: all labels switch, layout flips RTL for Urdu, `disclaimer` always visible.
2. Type a case (e.g. "Cheque of PKR 2,500,000 bounced in Karachi; I hold the signed agreement"), submit -> role stage; voice widget is **gone**, `voice_locked_msg` is shown.
3. With a Groq key, record voice at intake -> transcript appears in the editable box and can be edited before submit; without a key, `no_key_msg` appears and typing still works.
4. Pick `Defendant / Accused`, answer typed questions, analyze -> probability in `[0,100]`, SHAP bar chart, what-if list, statutes, precedents, timeline, 3-5 debate items, synthetic badge visible (real judgments `< 30`).
5. `Researcher / Student` and the other two non-advocate roles: `draft_locked` is shown and no draft button exists. `Advocate / Lawyer`: draft button works and a `.docx` downloads that opens in Word.
6. Drop a digital PDF into `data/raw_docs/`, rerun `python -m src.pipeline bootstrap`: `processed_files.json` gains an entry, the record appears with a `DOC-` id, a second run skips it (SHA-256 dedupe).
7. Disconnect the network and delete both keys: everything above except OCR/LLM text quality still works.

## 13. Do-Not List

- No placeholders, `pass`-only bodies, `TODO`, or `NotImplementedError` anywhere.
- No paid services, no OpenAI/Anthropic/other SDKs, no cloud storage.
- No fabricated citations, case numbers, dates, or judge names, in seed data, prompts, drafts or UI. Synthetic rows stay labelled `SYN-`.
- No renamed fields. Add nothing to `CaseContext`, `PredictionOutput` or `AnalysisBundle`.
- No voice in role Q&A. No drafting for non-advocates. No trust in a client-sent `is_advocate`.
- No bare `except:`; catch `Exception`, log, add a warning, return the fallback.
- No network call at import time; `ensure_ready()` is the only place that downloads, indexes or trains.

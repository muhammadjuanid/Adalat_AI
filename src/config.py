from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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
FAISS_IDMAP_FILE = FAISS_DIR / "id_map.json"
FAISS_META_FILE = FAISS_DIR / "index_meta.json"
DOWNLOAD_MANIFEST_PATH = PROCESSED_DIR / "download_manifest.json"
PROCESSED_FILES_PATH = PROCESSED_DIR / "processed_files.json"
MODEL_PATH = MODELS_DIR / "win_predictor.joblib"
MODEL_META_PATH = MODELS_DIR / "win_predictor_meta.json"


def ensure_dirs() -> None:
    """Create all required local data and model directories."""
    for d in (
        RAW_DOCS_DIR,
        DOWNLOADED_DOCS_DIR,
        PROCESSED_DIR,
        FAISS_DIR,
        GENERATED_DRAFTS_DIR,
        MODELS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted logger respecting LOG_LEVEL."""
    level_name = (os.getenv("LOG_LEVEL", "INFO") or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    logger.setLevel(level)
    return logger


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
ROLE_LABELS = {
    "EN": {r: r for r in ROLES},
    "UR": {
        ROLE_DEFENDANT: "مدعا علیہ / ملزم",
        ROLE_PLAINTIFF: "مدعی / درخواست گزار",
        ROLE_ADVOCATE: "وکیل",
        ROLE_RESEARCHER: "محقق / طالب علم",
    },
}
LANGUAGES = ("English", "Urdu", "Roman Urdu")
UI_LANGS = ("EN", "UR")

CITIES = (
    "Karachi",
    "Lahore",
    "Islamabad",
    "Rawalpindi",
    "Peshawar",
    "Quetta",
    "Faisalabad",
    "Multan",
    "Hyderabad",
    "Sialkot",
    "Gujranwala",
)
CITY_TO_ID = {c: i for i, c in enumerate(CITIES)}
CITY_ALIASES = {
    "کراچی": "Karachi",
    "لاہور": "Lahore",
    "اسلام آباد": "Islamabad",
    "راولپنڈی": "Rawalpindi",
    "پشاور": "Peshawar",
    "کوئٹہ": "Quetta",
    "فیصل آباد": "Faisalabad",
    "ملتان": "Multan",
    "حیدرآباد": "Hyderabad",
    "سیالکوٹ": "Sialkot",
    "گوجرانوالہ": "Gujranwala",
}

COURTS = (
    "Supreme Court of Pakistan",
    "Lahore High Court",
    "Sindh High Court",
    "Islamabad High Court",
    "Peshawar High Court",
    "Balochistan High Court",
    "Appellate Tribunal Inland Revenue (ATIR)",
    "District & Sessions Court",
    "Civil Court",
    "Banking Court",
    "Family Court",
)
COURT_TO_ID = {c: i for i, c in enumerate(COURTS)}
CATEGORY_DEFAULT_COURT = {
    "Property": "Civil Court",
    "Business/Contract": "Civil Court",
    "Tax": "Appellate Tribunal Inland Revenue (ATIR)",
    "Criminal": "District & Sessions Court",
    "Family": "Family Court",
    "Civil": "Civil Court",
}
CITY_TO_HIGH_COURT = {
    "Karachi": "Sindh High Court",
    "Hyderabad": "Sindh High Court",
    "Lahore": "Lahore High Court",
    "Faisalabad": "Lahore High Court",
    "Multan": "Lahore High Court",
    "Rawalpindi": "Lahore High Court",
    "Sialkot": "Lahore High Court",
    "Gujranwala": "Lahore High Court",
    "Islamabad": "Islamabad High Court",
    "Peshawar": "Peshawar High Court",
    "Quetta": "Balochistan High Court",
}
COURT_KEYWORDS = {
    "supreme court": "Supreme Court of Pakistan",
    "lahore high court": "Lahore High Court",
    "sindh high court": "Sindh High Court",
    "islamabad high court": "Islamabad High Court",
    "peshawar high court": "Peshawar High Court",
    "balochistan high court": "Balochistan High Court",
    "high court": "",
    "atir": "Appellate Tribunal Inland Revenue (ATIR)",
    "tribunal": "Appellate Tribunal Inland Revenue (ATIR)",
    "banking court": "Banking Court",
    "family court": "Family Court",
    "sessions": "District & Sessions Court",
    "civil court": "Civil Court",
    "civil judge": "Civil Court",
}

DEFAULT_BENCH_WIN_RATE_PCT = 50.0
DEFAULT_BENCH_AVG_MONTHS = 18.0
MIN_COHORT = 3
REAL_JUDGMENT_MIN = 30
BOOTSTRAP_JUDGMENT_COUNT = 60
BOOTSTRAP_MAX_DATE = "2025-12-31"
MAX_INPUT_CHARS_FOR_LLM = 15000

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

SUPPORTED_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg"}
SUPPORTED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_DOC_EXT = {".pdf", ".html", ".htm", ".txt", ".docx"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024
OCR_MAX_PAGES = 12

DOC_EVIDENCE_KW = [
    "document",
    "documents",
    "documentary",
    "agreement",
    "deed",
    "receipt",
    "cheque",
    "invoice",
    "registered",
    "bank statement",
    "contract",
    "ملکیت",
    "دستاویز",
    "معاہدہ",
    "رسید",
    "چیک",
]
WITNESS_KW = [
    "witness",
    "witnesses",
    "eyewitness",
    "eyewitnesses",
    "testimony",
    "affidavit",
    "گواہ",
    "حلف نامہ",
]
LIMITATION_BARRED_KW = [
    "time-barred",
    "barred by limitation",
    "limitation expired",
    "میعاد ختم",
]
DEFECT_KW = [
    "non-maintainable",
    "defective",
    "without jurisdiction",
    "lack of jurisdiction",
    "improper verification",
    "not properly verified",
    "misjoinder",
    "عدم دائرہ اختیار",
]
FOREIGN_LAW_HINTS = re.compile(
    r"\b(IPC|Indian Penal|Indian Contract|UK law|US law|American law)\b",
    re.I,
)
CITATION_REGEX = re.compile(
    r"\b(?:PLD|SCMR|CLC|YLR|PTD|MLD|PCrLJ|CLD|PLJ|GBLR|PTCL)\s*\d{0,4}\s*[A-Za-z]*\s*\d{1,5}\b"
)

DRAFT_TYPES = (
    "Bail Application",
    "Written Statement",
    "Plaint",
    "Legal Notice",
    "Tax Appeal Memorandum",
    "Family Petition",
    "General Legal Memorandum",
)
DISCLAIMER = {
    "EN": "AI-generated estimate for information only; not legal advice. Verify with a licensed advocate.",
    "UR": "یہ اے آئی سے تیار کردہ تخمینہ صرف معلومات کے لیے ہے، قانونی مشورہ نہیں۔ لائسنس یافتہ وکیل سے تصدیق کریں۔",
}

PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your_groq_api_key_here", "none", "null"}


SOURCE_REGISTRY = [
    {
        "source_id": "pakistancode",
        "kind": "statute",
        "entry_url": "https://pakistancode.gov.pk/english/index.php",
        "allowed_host": "pakistancode.gov.pk",
    },
    {
        "source_id": "supremecourt",
        "kind": "judgment",
        "entry_url": "https://www.supremecourt.gov.pk/",
        "allowed_host": "supremecourt.gov.pk",
    },
    {
        "source_id": "lhc",
        "kind": "judgment",
        "entry_url": "https://www.lhc.gov.pk/",
        "allowed_host": "lhc.gov.pk",
    },
    {
        "source_id": "ihc",
        "kind": "judgment",
        "entry_url": "https://www.ihc.gov.pk/",
        "allowed_host": "ihc.gov.pk",
    },
    {
        "source_id": "peshawarhc",
        "kind": "judgment",
        "entry_url": "https://peshawarhighcourt.gov.pk/",
        "allowed_host": "peshawarhighcourt.gov.pk",
    },
]

ROLE_QUESTIONS = {
    ROLE_DEFENDANT: [
        {
            "question_id": "d1",
            "text_en": "Were you formally served a notice, summons or FIR copy? When?",
            "text_ur": "کیا آپ کو باقاعدہ نوٹس، سمن یا ایف آئی آر کی نقل ملی؟ کب؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
        {
            "question_id": "d2",
            "text_en": "What documents or proof support your side (agreements, receipts, cheques, messages)?",
            "text_ur": "آپ کے موقف کی تائید میں کون سی دستاویزات یا ثبوت ہیں (معاہدے، رسیدیں، چیک، پیغامات)؟",
            "type": "text",
            "maps_to": "existing_evidence",
            "choices": None,
        },
        {
            "question_id": "d3",
            "text_en": "Do you believe the claim or complaint was filed after the legal time limit?",
            "text_ur": "کیا آپ سمجھتے ہیں کہ دعویٰ یا شکایت قانونی میعاد کے بعد دائر کی گئی؟",
            "type": "yesno",
            "maps_to": "within_limitation_period",
            "choices": None,
        },
        {
            "question_id": "d4",
            "text_en": "Is there a defect in the case against you (wrong court, missing verification, no jurisdiction)?",
            "text_ur": "کیا آپ کے خلاف مقدمے میں کوئی نقص ہے (غلط عدالت، تصدیق کی کمی، عدم دائرہ اختیار)؟",
            "type": "yesno",
            "maps_to": "procedural_defect_flag",
            "choices": None,
        },
        {
            "question_id": "d5",
            "text_en": "What amount is claimed against you in PKR, if any?",
            "text_ur": "آپ کے خلاف کتنی رقم (روپے میں) طلب کی گئی ہے، اگر کوئی ہے؟",
            "type": "amount",
            "maps_to": "disputed_amount_pkr",
            "choices": None,
        },
    ],
    ROLE_PLAINTIFF: [
        {
            "question_id": "p1",
            "text_en": "What exact relief are you seeking from the court?",
            "text_ur": "آپ عدالت سے کیا ریلیف مانگ رہے ہیں؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
        {
            "question_id": "p2",
            "text_en": "What documents or proof do you hold (deeds, agreements, receipts, cheques, witnesses)?",
            "text_ur": "آپ کے پاس کون سی دستاویزات یا ثبوت ہیں (دستاویزات، معاہدے، رسیدیں، چیک، گواہ)؟",
            "type": "text",
            "maps_to": "existing_evidence",
            "choices": None,
        },
        {
            "question_id": "p3",
            "text_en": "Is your case within the legal time limit?",
            "text_ur": "کیا آپ کا مقدمہ قانونی میعاد کے اندر ہے؟",
            "type": "yesno",
            "maps_to": "within_limitation_period",
            "choices": None,
        },
        {
            "question_id": "p4",
            "text_en": "Has the other side raised any objection to maintainability or jurisdiction?",
            "text_ur": "کیا مخالف فریق نے قابلِ سماعت ہونے یا دائرہ اختیار پر اعتراض اٹھایا ہے؟",
            "type": "yesno",
            "maps_to": "procedural_defect_flag",
            "choices": None,
        },
        {
            "question_id": "p5",
            "text_en": "What amount is in dispute in PKR, if any?",
            "text_ur": "تنازعے کی رقم (روپے میں) کتنی ہے، اگر کوئی ہے؟",
            "type": "amount",
            "maps_to": "disputed_amount_pkr",
            "choices": None,
        },
    ],
    ROLE_ADVOCATE: [
        {
            "question_id": "a1",
            "text_en": "Which forum and stage is the matter at (e.g. Civil Court, evidence stage)?",
            "text_ur": "معاملہ کس فورم اور کس مرحلے پر ہے (مثلاً سول کورٹ، شہادت کا مرحلہ)؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
        {
            "question_id": "a2",
            "text_en": "Which side do you represent?",
            "text_ur": "آپ کس فریق کی نمائندگی کر رہے ہیں؟",
            "type": "choice",
            "maps_to": "side",
            "choices": [
                "Plaintiff / Petitioner / Complainant",
                "Defendant / Accused / Respondent",
            ],
        },
        {
            "question_id": "a3",
            "text_en": "What evidence is already on record or available?",
            "text_ur": "کون سا ثبوت ریکارڈ پر ہے یا دستیاب ہے؟",
            "type": "text",
            "maps_to": "existing_evidence",
            "choices": None,
        },
        {
            "question_id": "a4",
            "text_en": "Is the matter within limitation?",
            "text_ur": "کیا معاملہ میعاد کے اندر ہے؟",
            "type": "yesno",
            "maps_to": "within_limitation_period",
            "choices": None,
        },
        {
            "question_id": "a5",
            "text_en": "Is there any maintainability or procedural objection?",
            "text_ur": "کیا قابلِ سماعت ہونے یا طریقۂ کار پر کوئی اعتراض ہے؟",
            "type": "yesno",
            "maps_to": "procedural_defect_flag",
            "choices": None,
        },
    ],
    ROLE_RESEARCHER: [
        {
            "question_id": "r1",
            "text_en": "What legal question are you researching?",
            "text_ur": "آپ کس قانونی سوال پر تحقیق کر رہے ہیں؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
        {
            "question_id": "r2",
            "text_en": "Should we focus on statutes, precedents, or timelines?",
            "text_ur": "کیا ہم قوانین، نظائر یا ٹائم لائن پر توجہ دیں؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
        {
            "question_id": "r3",
            "text_en": "Is there a specific court or city to focus on?",
            "text_ur": "کیا کسی خاص عدالت یا شہر پر توجہ دینی ہے؟",
            "type": "text",
            "maps_to": "key_facts",
            "choices": None,
        },
    ],
}

UI_STRINGS = {
    "EN": {
        "app_title": "Adalat AI",
        "tagline": "Pakistani Legal Intelligence, Predictive Litigation & Live Dashboard",
        "step_intake": "1. Describe your case",
        "case_box_label": "Case details (editable)",
        "case_box_help": "Type, or record your voice once. Review and edit before submitting.",
        "voice_label": "Record or upload voice (first entry only)",
        "upload_label": "Upload scanned PDF or image",
        "submit_case": "Submit case",
        "role_header": "2. Your role",
        "role_select": "Select your role",
        "answer_label": "Your answer (typed)",
        "next_question": "Next",
        "analyze": "Analyze case",
        "analysis_header": "3. Analysis",
        "win_prob": "Estimated chance of success",
        "confidence": "Confidence",
        "bench_win": "Forum win rate",
        "bench_avg_months": "Forum average duration (months)",
        "shap_header": "What drives this estimate",
        "what_if_header": "What could improve your position",
        "statutes_header": "Matched statutes",
        "precedents_header": "Similar precedents",
        "timeline_header": "Precedent timeline",
        "debate_header": "Adversarial debate",
        "draft_header": "Draft (Advocates only)",
        "draft_locked": "Drafting is available only to the Advocate / Lawyer role.",
        "draft_button": "Generate Word draft",
        "download_draft": "Download .docx",
        "synthetic_badge": "Includes synthetic bootstrap samples (not real judgments)",
        "analytics_header": "Live analytics",
        "kpi_records": "Records",
        "kpi_judgments": "Judgments",
        "kpi_statutes": "Statutes",
        "kpi_win_rate": "Overall win rate",
        "kpi_avg_months": "Average duration (months)",
        "not_found": "Not found in verified database",
        "voice_locked_msg": "Voice input is only for the first entry. Please type your answers.",
        "no_key_msg": "Voice transcription is unavailable (no Groq key). Please type your case.",
        "error_generic": "Something went wrong. Please try again.",
        "reset": "Start over",
    },
    "UR": {
        "app_title": "عدالت AI",
        "tagline": "پاکستانی قانونی ذہانت، مقدمے کی پیش گوئی اور لائیو ڈیش بورڈ",
        "step_intake": "۱۔ اپنا مقدمہ بیان کریں",
        "case_box_label": "مقدمے کی تفصیل (قابلِ ترمیم)",
        "case_box_help": "ٹائپ کریں یا ایک بار آواز ریکارڈ کریں۔ جمع کروانے سے پہلے جائزہ لے کر ترمیم کریں۔",
        "voice_label": "آواز ریکارڈ یا اپ لوڈ کریں (صرف پہلی بار)",
        "upload_label": "اسکین شدہ پی ڈی ایف یا تصویر اپ لوڈ کریں",
        "submit_case": "مقدمہ جمع کریں",
        "role_header": "۲۔ آپ کا کردار",
        "role_select": "اپنا کردار منتخب کریں",
        "answer_label": "آپ کا جواب (ٹائپ کریں)",
        "next_question": "اگلا",
        "analyze": "مقدمے کا تجزیہ کریں",
        "analysis_header": "۳۔ تجزیہ",
        "win_prob": "کامیابی کا تخمینی امکان",
        "confidence": "اعتماد کی سطح",
        "bench_win": "فورم میں کامیابی کی شرح",
        "bench_avg_months": "فورم میں اوسط مدت (ماہ)",
        "shap_header": "اس تخمینے کے محرکات",
        "what_if_header": "کیا چیز آپ کی پوزیشن بہتر کر سکتی ہے",
        "statutes_header": "متعلقہ قوانین",
        "precedents_header": "ملتی جلتی نظیریں",
        "timeline_header": "نظیروں کی ٹائم لائن",
        "debate_header": "مخالفانہ بحث",
        "draft_header": "مسودہ (صرف وکلاء کے لیے)",
        "draft_locked": "مسودہ سازی صرف وکیل کے کردار کے لیے دستیاب ہے۔",
        "draft_button": "ورڈ مسودہ تیار کریں",
        "download_draft": ".docx ڈاؤن لوڈ کریں",
        "synthetic_badge": "اس میں مصنوعی ابتدائی نمونے شامل ہیں (اصل فیصلے نہیں)",
        "analytics_header": "لائیو تجزیات",
        "kpi_records": "ریکارڈ",
        "kpi_judgments": "فیصلے",
        "kpi_statutes": "قوانین",
        "kpi_win_rate": "مجموعی کامیابی کی شرح",
        "kpi_avg_months": "اوسط مدت (ماہ)",
        "not_found": "تصدیق شدہ ڈیٹا بیس میں نہیں ملا",
        "voice_locked_msg": "آواز کا اندراج صرف پہلی بار کے لیے ہے۔ براہِ کرم جوابات ٹائپ کریں۔",
        "no_key_msg": "آواز کی نقل دستیاب نہیں (گروق کی موجود نہیں)۔ براہِ کرم مقدمہ ٹائپ کریں۔",
        "error_generic": "کچھ غلط ہو گیا۔ براہِ کرم دوبارہ کوشش کریں۔",
        "reset": "دوبارہ شروع کریں",
    },
}


def t(lang: str, key: str) -> str:
    """Return localized UI string with English fallback."""
    return UI_STRINGS.get(lang, UI_STRINGS["EN"]).get(key, UI_STRINGS["EN"].get(key, key))


def contains_any(text: str, kws: Iterable[str]) -> bool:
    """Case-insensitive word-boundary match for ASCII keywords, substring match for non-ASCII."""
    if not text:
        return False
    for kw in kws:
        if not kw:
            continue
        if kw.isascii():
            if re.search(r"\b" + re.escape(kw) + r"\b", text, re.I):
                return True
        else:
            if kw in text:
                return True
    return False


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
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key)


def get_settings() -> Settings:
    """Re-read environment variables on every call so tests can monkeypatch safely."""
    f = lambda k, d: float(os.getenv(k, d) or d)
    return Settings(
        gemini_api_key=_key("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        groq_api_key=_key("GROQ_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"),
        groq_llm_model=os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile"),
        gemini_min_interval=f("GEMINI_MIN_INTERVAL_SEC", "6.5"),
        groq_min_interval=f("GROQ_MIN_INTERVAL_SEC", "2.5"),
        http_delay=f("HTTP_DELAY_SEC", "2.0"),
        max_downloads_per_source=int(os.getenv("MAX_DOWNLOADS_PER_SOURCE", "8")),
        max_file_bytes=int(os.getenv("MAX_FILE_BYTES", "26214400")),
        disable_network_downloads=(os.getenv("DISABLE_NETWORK_DOWNLOADS") or "1").strip() == "1",
    )

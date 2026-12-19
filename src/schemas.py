from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import CATEGORIES, ROLE_ADVOCATE, UNKNOWN

RoleLiteral = Literal[
    "Defendant / Accused",
    "Plaintiff / Petitioner",
    "Advocate / Lawyer",
    "Researcher / Student",
]
LangLiteral = Literal["English", "Urdu", "Roman Urdu"]

CASE_CONTEXT_FIELDS = {
    "case_id",
    "raw_input_text",
    "voice_transcript",
    "city",
    "court_jurisdiction",
    "case_category",
    "extracted_sections",
    "disputed_amount_pkr",
    "key_facts",
    "existing_evidence",
    "within_limitation_period",
    "procedural_defect_flag",
    "user_role",
    "is_advocate",
    "role_qa_pairs",
    "language_preference",
}
PREDICTION_FIELDS = {
    "win_probability_pct",
    "confidence_tier",
    "shap_drivers",
    "what_if_improvements",
    "bench_win_rate_pct",
    "bench_avg_months",
}
BUNDLE_FIELDS = {
    "case_context",
    "matched_statutes",
    "precedent_timeline",
    "prediction",
    "adversarial_debate",
    "draft_docx_path",
}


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
    role_qa_pairs: List[Dict[str, str]] = Field(default_factory=list)
    language_preference: LangLiteral = "English"

    @field_validator("case_category", mode="before")
    @classmethod
    def _cat(cls, v: Any) -> str:
        return v if v in CATEGORIES else "Civil"

    @field_validator("disputed_amount_pkr", mode="before")
    @classmethod
    def _amt(cls, v: Any) -> Optional[float]:
        try:
            return None if v in (None, "") or float(v) < 0 else float(v)
        except (TypeError, ValueError):
            return None

    @field_validator("extracted_sections", "key_facts", "existing_evidence", mode="before")
    @classmethod
    def _lst(cls, v: Any) -> List[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return [str(x) for x in v if str(x).strip()]

    @field_validator("role_qa_pairs", mode="before")
    @classmethod
    def _qa(cls, v: Any) -> List[Dict[str, str]]:
        return [
            {str(k): str(val) for k, val in d.items()}
            for d in (v or [])
            if isinstance(d, dict)
        ]

    @model_validator(mode="after")
    def _sync_advocate(self) -> "CaseContext":
        self.is_advocate = self.user_role == ROLE_ADVOCATE
        return self

    def set_role(self, role: Optional[str]) -> "CaseContext":
        self.user_role = role if role in (None, *RoleLiteral.__args__) else None
        self.is_advocate = self.user_role == ROLE_ADVOCATE
        return self


class PredictionOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    win_probability_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    confidence_tier: str = "Low"
    shap_drivers: List[Dict[str, Any]] = Field(default_factory=list)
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

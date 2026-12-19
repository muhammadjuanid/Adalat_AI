from __future__ import annotations

import hashlib
import hmac
import math
import os
import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src import config
from src.analytics.rag_and_bench import get_live_stats, verified_lookup
from src.etl.auto_reader import extract_text_from_bytes
from src.intake.role_interviewer import apply_answer, get_questions
from src.intake.voice_and_parser import parse_case_text, transcribe_audio
from src.pipeline import ensure_ready, run_analysis
from src.schemas import AnalysisBundle, CaseContext


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    ensure_ready()
    yield


app = FastAPI(title="Adalat AI", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IntakeTextRequest(BaseModel):
    raw_input_text: str = ""
    voice_transcript: Optional[str] = None
    language_preference: str = "English"


class RoleAnswerRequest(BaseModel):
    case_context: CaseContext
    question_id: str
    answer: str = ""
    role: Optional[str] = None
    lang: Literal["EN", "UR"] = "EN"


class AnalyzeRequest(BaseModel):
    case_context: CaseContext
    generate_draft: bool = False


_RATE_WINDOW_SEC = 60.0
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """Enforce X-API-Key when ADALAT_API_KEY is configured in the environment."""
    expected = (os.getenv("ADALAT_API_KEY") or "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(
        x_api_key.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")


def rate_limit(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """Thread-safe in-memory per-client sliding-window rate limiter (per minute)."""
    raw_limit = (os.getenv("ADALAT_RATE_LIMIT_PER_MIN") or "30").strip()
    try:
        limit = int(raw_limit)
    except ValueError:
        limit = 30
    if limit <= 0:
        return

    if x_api_key and x_api_key.strip():
        digest = hashlib.sha256(x_api_key.strip().encode("utf-8")).hexdigest()[:16]
        client_id = f"key:{digest}"
    else:
        host = request.client.host if request.client and request.client.host else "unknown"
        client_id = f"ip:{host}"

    now = time.monotonic()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_id]
        cutoff = now - _RATE_WINDOW_SEC
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(_RATE_WINDOW_SEC - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail="Too Many Requests",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


@app.get("/health")
def health() -> dict[str, Any]:
    s = config.get_settings()
    return {"status": "ok", "gemini": s.has_gemini, "groq": s.has_groq}


@app.get("/role/questions")
def role_questions(
    role: str = Query(...),
    lang: Literal["EN", "UR"] = Query("EN"),
) -> list[dict[str, Any]]:
    return get_questions(role, lang)


@app.post("/intake/voice", dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def intake_voice(
    file: UploadFile = File(...),
    language_preference: str = Form("English"),
) -> dict[str, str]:
    data = await file.read()
    transcript, status = transcribe_audio(data, file.filename or "audio.wav", language_preference)
    return {"transcript": transcript, "status": status}


@app.post("/intake/ocr", dependencies=[Depends(require_api_key), Depends(rate_limit)])
async def intake_ocr(file: UploadFile = File(...)) -> dict[str, str]:
    data = await file.read()
    text, method = extract_text_from_bytes(data, file.filename or "document.pdf")
    return {"text": text, "method": method}


@app.post("/intake/text")
def intake_text(req: IntakeTextRequest) -> dict[str, Any]:
    ctx, warnings = parse_case_text(
        req.raw_input_text,
        voice_transcript=req.voice_transcript,
        language_preference=req.language_preference,
    )
    return {"case_context": ctx.model_dump(), "warnings": warnings}


@app.post("/role/answer")
def role_answer(req: RoleAnswerRequest) -> dict[str, Any]:
    ctx = CaseContext.model_validate(req.case_context.model_dump())
    if req.role is not None:
        ctx.set_role(req.role)
    else:
        ctx.set_role(ctx.user_role)
    updated = apply_answer(ctx, req.question_id, req.answer, lang=req.lang)
    return {"case_context": updated.model_dump()}


@app.post("/analyze", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    # Re-validate and recompute is_advocate from user_role to prevent spoofing
    ctx = CaseContext.model_validate(req.case_context.model_dump())
    ctx.set_role(ctx.user_role)
    bundle, warnings = run_analysis(ctx, generate_draft=req.generate_draft)
    return {"bundle": bundle.model_dump(), "warnings": warnings}


@app.get("/stats")
def stats() -> dict[str, Any]:
    return get_live_stats()


@app.get("/lookup", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def lookup(
    q: str = Query(..., min_length=1),
    kind: Optional[Literal["statute", "judgment"]] = Query(None),
) -> dict[str, Any]:
    return verified_lookup(q, kind=kind)


@app.get("/drafts/{filename}", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def get_draft(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = config.GENERATED_DRAFTS_DIR / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Draft not found")
    return FileResponse(
        path=str(path),
        filename=filename,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

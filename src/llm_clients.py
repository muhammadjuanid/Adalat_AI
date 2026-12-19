from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from src import config

logger = config.get_logger(__name__)

_GEMINI_LOCK = threading.Lock()
_GROQ_LOCK = threading.Lock()
_GEMINI_LAST_CALL = 0.0
_GROQ_LAST_CALL = 0.0

_GEMINI_CLIENT_CACHE: dict[str, Any] = {}
_GROQ_CLIENT_CACHE: dict[str, Any] = {}


def _get_gemini_client(api_key: str) -> Any | None:
    if not api_key:
        return None
    if api_key not in _GEMINI_CLIENT_CACHE:
        try:
            from google import genai

            _GEMINI_CLIENT_CACHE[api_key] = genai.Client(api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to initialize Gemini client: %s", exc)
            return None
    return _GEMINI_CLIENT_CACHE[api_key]


def _get_groq_client(api_key: str) -> Any | None:
    if not api_key:
        return None
    if api_key not in _GROQ_CLIENT_CACHE:
        try:
            from groq import Groq

            _GROQ_CLIENT_CACHE[api_key] = Groq(api_key=api_key)
        except Exception as exc:
            logger.warning("Failed to initialize Groq client: %s", exc)
            return None
    return _GROQ_CLIENT_CACHE[api_key]


def _throttle_gemini(min_interval: float) -> None:
    global _GEMINI_LAST_CALL
    with _GEMINI_LOCK:
        now = time.monotonic()
        if _GEMINI_LAST_CALL > 0 and (now - _GEMINI_LAST_CALL) < min_interval:
            time.sleep(min_interval - (now - _GEMINI_LAST_CALL))
        _GEMINI_LAST_CALL = time.monotonic()


def _throttle_groq(min_interval: float) -> None:
    global _GROQ_LAST_CALL
    with _GROQ_LOCK:
        now = time.monotonic()
        if _GROQ_LAST_CALL > 0 and (now - _GROQ_LAST_CALL) < min_interval:
            time.sleep(min_interval - (now - _GROQ_LAST_CALL))
        _GROQ_LAST_CALL = time.monotonic()


def _extract_retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        ra = headers.get("Retry-After") or headers.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass
    return None


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    return any(
        tok in msg
        for tok in ("429", "rate limit", "quota", "timeout", "timed out", "connection", "500", "502", "503", "504")
    )


def parse_json_loose(text: str) -> dict[str, Any] | list[Any] | None:
    """Strip markdown fences and extract the first JSON object or array."""
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    candidates = [i for i in (obj_start, arr_start) if i >= 0]
    if not candidates:
        return None
    start = min(candidates)
    opener = cleaned[start]
    closer = "}" if opener == "{" else "]"
    end = cleaned.rfind(closer)
    if end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, (dict, list)) else None
    except Exception:
        return None


def _call_gemini_contents(
    contents: Any,
    *,
    system: str | None = None,
    temperature: float = 0.2,
    json_mode: bool = False,
) -> str | None:
    settings = config.get_settings()
    if not settings.has_gemini:
        return None
    client = _get_gemini_client(settings.gemini_api_key)
    if client is None:
        return None
    try:
        from google.genai import types
    except Exception as exc:
        logger.warning("google-genai types import failed: %s", exc)
        return None

    cfg_kwargs: dict[str, Any] = {"temperature": temperature}
    if system:
        cfg_kwargs["system_instruction"] = system
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"
    gen_cfg = types.GenerateContentConfig(**cfg_kwargs)

    backoffs = (2.0, 4.0, 8.0)
    for attempt in range(4):
        _throttle_gemini(settings.gemini_min_interval)
        try:
            resp = client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=gen_cfg,
            )
            txt = getattr(resp, "text", None)
            return txt.strip() if isinstance(txt, str) and txt.strip() else None
        except Exception as exc:
            if attempt < 3 and _is_retryable(exc):
                wait = _extract_retry_after(exc) or backoffs[attempt]
                logger.warning("Gemini transient error (%s); retrying in %.1fs", exc, wait)
                time.sleep(min(wait, 20.0))
                continue
            logger.warning("Gemini call failed: %s", exc)
            return None
    return None


def gemini_generate_text(
    prompt: str, *, system: str | None = None, temperature: float = 0.2
) -> str | None:
    """Generate plain text with Gemini, throttled and with deterministic fallback None."""
    return _call_gemini_contents(prompt, system=system, temperature=temperature, json_mode=False)


def gemini_generate_json(
    prompt: str,
    *,
    schema: type[BaseModel] | None = None,
    temperature: float = 0.1,
) -> dict[str, Any] | list[Any] | None:
    """Generate and optionally Pydantic-validate JSON via Gemini."""
    raw = _call_gemini_contents(prompt, temperature=temperature, json_mode=True)
    if not raw:
        return None
    parsed = parse_json_loose(raw)
    if parsed is None:
        repair = (
            "Return ONLY valid JSON fixing this malformed output without extra commentary:\n"
            + raw[:4000]
        )
        raw2 = _call_gemini_contents(repair, temperature=0.0, json_mode=True)
        parsed = parse_json_loose(raw2 or "")
    if parsed is None:
        return None
    if schema is not None:
        try:
            return schema.model_validate(parsed).model_dump()
        except ValidationError as exc:
            repair = (
                f"Your JSON failed validation ({exc}). Fix it to match the required schema and return valid JSON only:\n"
                + json.dumps(parsed, ensure_ascii=False)[:4000]
            )
            raw2 = _call_gemini_contents(repair, temperature=0.0, json_mode=True)
            parsed2 = parse_json_loose(raw2 or "")
            if parsed2 is None:
                return None
            try:
                return schema.model_validate(parsed2).model_dump()
            except ValidationError as exc2:
                logger.warning("Gemini JSON schema validation failed after repair: %s", exc2)
                return None
    return parsed


def gemini_ocr_pages(images_png: list[bytes], language_hint: str = "English") -> str | None:
    """OCR a list of PNG page images via Gemini Vision."""
    settings = config.get_settings()
    if not settings.has_gemini or not images_png:
        return None
    try:
        from google.genai import types
    except Exception:
        return None

    prompt = (
        f"Transcribe verbatim all Urdu (Nastaliq) and English text in these legal document pages "
        f"(primary language hint: {language_hint}), preserving line order. "
        "Output ONLY the transcription with no commentary or added text."
    )
    parts: list[Any] = [prompt]
    for img in images_png[: config.OCR_MAX_PAGES]:
        parts.append(types.Part.from_bytes(data=img, mime_type="image/png"))
    return _call_gemini_contents(parts, temperature=0.0, json_mode=False)


def gemini_ocr_pdf_bytes(pdf_bytes: bytes) -> str | None:
    """OCR raw PDF bytes via Gemini Vision."""
    settings = config.get_settings()
    if not settings.has_gemini or not pdf_bytes:
        return None
    try:
        from google.genai import types
    except Exception:
        return None
    prompt = (
        "Transcribe verbatim all Urdu and English legal text from this PDF, preserving order. "
        "Output ONLY the transcription."
    )
    parts = [prompt, types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")]
    return _call_gemini_contents(parts, temperature=0.0, json_mode=False)


def groq_chat_text(messages: list[dict[str, str]], temperature: float = 0.3) -> str | None:
    """Call Groq chat completions for plain text."""
    settings = config.get_settings()
    if not settings.has_groq:
        return None
    client = _get_groq_client(settings.groq_api_key)
    if client is None:
        return None
    backoffs = (2.0, 4.0, 8.0)
    for attempt in range(4):
        _throttle_groq(settings.groq_min_interval)
        try:
            resp = client.chat.completions.create(
                model=settings.groq_llm_model,
                messages=messages,
                temperature=temperature,
            )
            content = resp.choices[0].message.content if resp.choices else None
            return content.strip() if isinstance(content, str) and content.strip() else None
        except Exception as exc:
            if attempt < 3 and _is_retryable(exc):
                wait = _extract_retry_after(exc) or backoffs[attempt]
                logger.warning("Groq transient error (%s); retrying in %.1fs", exc, wait)
                time.sleep(min(wait, 20.0))
                continue
            logger.warning("Groq chat failed: %s", exc)
            return None
    return None


def groq_chat_json(
    messages: list[dict[str, str]], temperature: float = 0.2
) -> dict[str, Any] | list[Any] | None:
    """Call Groq chat completions with JSON object mode and one repair retry."""
    settings = config.get_settings()
    if not settings.has_groq:
        return None
    client = _get_groq_client(settings.groq_api_key)
    if client is None:
        return None

    # Groq requires the word "JSON" in messages when response_format=json_object
    msgs = [dict(m) for m in messages]
    if not any("json" in str(m.get("content", "")).lower() for m in msgs):
        msgs.insert(0, {"role": "system", "content": "Output valid JSON only."})

    backoffs = (2.0, 4.0, 8.0)
    for attempt in range(4):
        _throttle_groq(settings.groq_min_interval)
        try:
            resp = client.chat.completions.create(
                model=settings.groq_llm_model,
                messages=msgs,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content if resp.choices else None
            parsed = parse_json_loose(raw or "")
            if parsed is not None:
                return parsed
            # One repair retry
            repair_msgs = msgs + [
                {"role": "assistant", "content": raw or ""},
                {"role": "user", "content": "Return valid JSON object only."},
            ]
            _throttle_groq(settings.groq_min_interval)
            resp2 = client.chat.completions.create(
                model=settings.groq_llm_model,
                messages=repair_msgs,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw2 = resp2.choices[0].message.content if resp2.choices else None
            return parse_json_loose(raw2 or "")
        except Exception as exc:
            if attempt < 3 and _is_retryable(exc):
                wait = _extract_retry_after(exc) or backoffs[attempt]
                logger.warning("Groq JSON transient error (%s); retrying in %.1fs", exc, wait)
                time.sleep(min(wait, 20.0))
                continue
            logger.warning("Groq JSON call failed: %s", exc)
            return None
    return None


def groq_transcribe(
    audio_bytes: bytes,
    filename: str,
    language: str | None = None,
    prompt: str | None = None,
) -> str | None:
    """Transcribe audio bytes via Groq Whisper with throttling and retries."""
    settings = config.get_settings()
    if not settings.has_groq or not audio_bytes:
        return None
    client = _get_groq_client(settings.groq_api_key)
    if client is None:
        return None

    kwargs: dict[str, Any] = {
        "file": (filename, audio_bytes),
        "model": settings.groq_whisper_model,
        "response_format": "json",
        "temperature": 0.0,
    }
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt

    backoffs = (2.0, 4.0, 8.0)
    for attempt in range(4):
        _throttle_groq(settings.groq_min_interval)
        try:
            resp = client.audio.transcriptions.create(**kwargs)
            txt = getattr(resp, "text", None)
            if txt is None and isinstance(resp, dict):
                txt = resp.get("text")
            return txt.strip() if isinstance(txt, str) and txt.strip() else ""
        except Exception as exc:
            if attempt < 3 and _is_retryable(exc):
                wait = _extract_retry_after(exc) or backoffs[attempt]
                logger.warning("Groq transcription transient error (%s); retrying in %.1fs", exc, wait)
                time.sleep(min(wait, 20.0))
                continue
            logger.warning("Groq transcription failed: %s", exc)
            return None
    return None

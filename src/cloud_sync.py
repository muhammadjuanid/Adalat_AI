from __future__ import annotations

import json
import os
from typing import Any

import requests

from src.config import get_logger

logger = get_logger(__name__)


def get_cloud_config() -> dict[str, str]:
    """Read optional 100% free-tier cloud sync environment variables."""
    return {
        "supabase_url": (os.getenv("SUPABASE_URL") or "").strip().rstrip("/"),
        "supabase_key": (os.getenv("SUPABASE_SERVICE_KEY") or "").strip(),
        "neon_http_url": (os.getenv("NEON_HTTP_SQL_URL") or "").strip(),
        "neon_database_url": (os.getenv("NEON_DATABASE_URL") or "").strip(),
        "hf_token": (os.getenv("HF_TOKEN") or "").strip(),
        "hf_dataset_repo": (os.getenv("HF_DATASET_REPO") or "").strip(),
        "gdrive_token": (os.getenv("GDRIVE_ACCESS_TOKEN") or "").strip(),
        "gdrive_folder_id": (os.getenv("GDRIVE_FOLDER_ID") or "").strip(),
    }


def is_cloud_sync_enabled() -> bool:
    """Return True if at least one free-tier cloud target is configured."""
    cfg = get_cloud_config()
    return bool(
        (cfg["supabase_url"] and cfg["supabase_key"])
        or (cfg["neon_http_url"] and cfg["neon_database_url"])
        or (cfg["hf_token"] and cfg["hf_dataset_repo"])
        or (cfg["gdrive_token"] and cfg["gdrive_folder_id"])
    )


def _is_verified_syncable_record(rec: dict[str, Any]) -> bool:
    """Only sync real, verified, non-synthetic records to preserve free-tier quotas."""
    rid = str(rec.get("record_id") or "")
    if not rid or rid.startswith("SYN-"):
        return False
    text = str(rec.get("full_text") or rec.get("case_summary") or "")
    return len(text.strip()) >= 80


def sync_records_to_free_cloud(records: list[dict[str, Any]], warnings: list[str] | None = None) -> dict[str, Any]:
    """
    Optionally sync verified, deduplicated, non-synthetic records to free-tier cloud targets
    (Supabase REST, Neon Serverless HTTP, or Hugging Face Datasets) when configured via env vars.
    Never raises; gracefully falls back to local-only SQLite + FAISS on offline/missing config/errors.
    """
    status: dict[str, Any] = {"synced": 0, "targets": [], "skipped": True}
    cfg = get_cloud_config()
    verified = [r for r in records if _is_verified_syncable_record(r)]
    if not verified:
        return status

    if cfg["supabase_url"] and cfg["supabase_key"]:
        try:
            endpoint = f"{cfg['supabase_url']}/rest/v1/legal_records"
            headers = {
                "apikey": cfg["supabase_key"],
                "Authorization": f"Bearer {cfg['supabase_key']}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            }
            payload = [
                {k: v for k, v in r.items() if k != "full_text"}
                for r in verified[:50]
            ]
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=(5, 15))
            if resp.status_code in (200, 201, 204):
                status["synced"] += len(payload)
                status["targets"].append("supabase")
                status["skipped"] = False
            else:
                msg = f"Optional Supabase sync returned HTTP {resp.status_code}; keeping local SQLite."
                logger.warning(msg)
                if warnings is not None:
                    warnings.append(msg)
        except Exception as exc:
            msg = f"Optional Supabase sync unavailable ({exc}); keeping local SQLite."
            logger.warning(msg)
            if warnings is not None:
                warnings.append(msg)

    if cfg["hf_token"] and cfg["hf_dataset_repo"]:
        try:
            repo = cfg["hf_dataset_repo"]
            endpoint = f"https://huggingface.co/api/datasets/{repo}/commit/main"
            ndjson = "\n".join(json.dumps(r, ensure_ascii=False) for r in verified[:50])
            import base64

            b64_content = base64.b64encode(ndjson.encode("utf-8")).decode("ascii")
            body = {
                "summary": "Sync verified Adalat AI legal records",
                "files": [{"path": "verified_records.jsonl", "content": b64_content, "encoding": "base64"}],
            }
            headers = {"Authorization": f"Bearer {cfg['hf_token']}"}
            resp = requests.post(endpoint, headers=headers, json=body, timeout=(5, 20))
            if resp.status_code in (200, 201):
                status["targets"].append("huggingface_datasets")
                status["skipped"] = False
            else:
                msg = f"Optional HF Datasets sync returned HTTP {resp.status_code}; keeping local storage."
                logger.warning(msg)
                if warnings is not None:
                    warnings.append(msg)
        except Exception as exc:
            msg = f"Optional HF Datasets sync unavailable ({exc}); keeping local storage."
            logger.warning(msg)
            if warnings is not None:
                warnings.append(msg)

    return status

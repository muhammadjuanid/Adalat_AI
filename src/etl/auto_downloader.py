from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from src import config
from src.db import count_records, get_conn, init_db, upsert_record
from src.etl.bootstrap_data import generate_statute_records, generate_synthetic_judgments

logger = config.get_logger(__name__)

_USER_AGENT = "AdalatAI/1.0 (open legal research; respects robots.txt)"
_LAST_HTTP_TS = 0.0


def sha256_bytes(b: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(b).hexdigest()


def load_json(path: Path | str, default: Any) -> Any:
    """Load JSON safely from path; return default if missing or corrupt."""
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse JSON %s: %s", p, exc)
        return default


def save_json_atomic(path: Path | str, obj: Any) -> None:
    """Atomically write JSON to disk using a temporary file and os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _sleep_http_delay() -> None:
    global _LAST_HTTP_TS
    delay = config.get_settings().http_delay
    if delay > 0 and _LAST_HTTP_TS > 0:
        elapsed = time.monotonic() - _LAST_HTTP_TS
        if elapsed < delay:
            time.sleep(delay - elapsed)
    _LAST_HTTP_TS = time.monotonic()


def polite_get(
    url: str, *, session: requests.Session | None = None, stream: bool = False
) -> requests.Response | None:
    """Perform a polite HTTP GET with retries and backoff. Never raises."""
    sess = session or requests.Session()
    headers = {"User-Agent": _USER_AGENT}
    backoffs = (2.0, 4.0, 8.0)
    for attempt in range(4):
        _sleep_http_delay()
        try:
            resp = sess.get(url, headers=headers, timeout=(10, 45), stream=stream)
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < 3:
                    retry_after = resp.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else backoffs[attempt]
                    logger.warning("HTTP %s for %s; retrying in %.1fs", resp.status_code, url, wait)
                    time.sleep(min(wait, 15.0))
                    continue
                return None
            if resp.status_code >= 400:
                logger.warning("HTTP %s for %s", resp.status_code, url)
                return None
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.RequestException) as exc:
            if attempt < 3:
                wait = backoffs[attempt]
                logger.warning("Request error for %s (%s); retrying in %.1fs", url, exc, wait)
                time.sleep(wait)
                continue
            logger.warning("Final request failure for %s: %s", url, exc)
            return None
        except Exception as exc:
            logger.warning("Unexpected HTTP error for %s: %s", url, exc)
            return None
    return None


def robots_allows(url: str, session: requests.Session | None = None) -> bool:
    """Check robots.txt for _USER_AGENT. Returns True if robots.txt is unreachable."""
    try:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        resp = polite_get(robots_url, session=session, stream=False)
        if resp is None or resp.status_code >= 400:
            return True
        rp = RobotFileParser()
        rp.parse(resp.text.splitlines())
        return rp.can_fetch(_USER_AGENT, url)
    except Exception as exc:
        logger.warning("robots.txt check fallback True for %s: %s", url, exc)
        return True


def _host_matches(host: str, allowed_host: str) -> bool:
    h = host.lower().split(":")[0]
    a = allowed_host.lower().split(":")[0]
    return h == a or h.endswith("." + a)


def discover_links(
    entry_url: str, allowed_host: str, session: requests.Session | None = None
) -> list[str]:
    """Fetch entry HTML and collect same-host PDF links preserving order."""
    resp = polite_get(entry_url, session=session, stream=False)
    if resp is None:
        return []
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype and "html" not in ctype and "text" not in ctype:
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    seen: set[str] = set()
    links: list[str] = []
    for tag in soup.find_all("a", href=True):
        href = str(tag["href"]).strip()
        if not href:
            continue
        abs_url = urljoin(entry_url, href)
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https"):
            continue
        if not _host_matches(parsed.netloc, allowed_host):
            continue
        if not parsed.path.lower().endswith(".pdf"):
            continue
        if abs_url not in seen:
            seen.add(abs_url)
            links.append(abs_url)
    return links


def _raw_doc_hashes() -> set[str]:
    hashes: set[str] = set()
    if config.RAW_DOCS_DIR.exists():
        for p in config.RAW_DOCS_DIR.iterdir():
            if p.is_file() and not p.name.startswith("."):
                try:
                    hashes.add(sha256_bytes(p.read_bytes()))
                except Exception:
                    continue
    return hashes


def _is_valid_content_type(ctype: str) -> bool:
    c = ctype.lower().split(";")[0].strip()
    return c in ("application/pdf", "text/html", "") or "pdf" in c or "html" in c


def _download_one_url(
    url: str,
    source_id: str,
    kind: str,
    allowed_host: str,
    manifest: dict[str, Any],
    raw_hashes: set[str],
    session: requests.Session,
    max_file_bytes: int,
) -> tuple[str, Path | None]:
    """Download a single URL with allow-list, robots, size, type, and dedupe checks."""
    parsed = urlparse(url)
    if not _host_matches(parsed.netloc, allowed_host):
        fail_key = sha256_bytes(f"fail|{url}".encode("utf-8"))
        manifest[fail_key] = {
            "url": url,
            "source_id": source_id,
            "kind": kind,
            "path": None,
            "bytes": 0,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "failed:host_not_allowed",
        }
        return "failed", None

    fail_key = sha256_bytes(f"fail|{url}".encode("utf-8"))
    if not robots_allows(url, session=session):
        manifest[fail_key] = {
            "url": url,
            "source_id": source_id,
            "kind": kind,
            "path": None,
            "bytes": 0,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "blocked_by_robots",
        }
        return "failed", None

    resp = polite_get(url, session=session, stream=True)
    if resp is None:
        manifest[fail_key] = {
            "url": url,
            "source_id": source_id,
            "kind": kind,
            "path": None,
            "bytes": 0,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "failed:request_error",
        }
        return "failed", None

    try:
        ctype = resp.headers.get("Content-Type") or ""
        if not _is_valid_content_type(ctype):
            manifest[fail_key] = {
                "url": url,
                "source_id": source_id,
                "kind": kind,
                "path": None,
                "bytes": 0,
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "wrong_type",
            }
            return "failed", None

        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit() and int(cl) > max_file_bytes:
            manifest[fail_key] = {
                "url": url,
                "source_id": source_id,
                "kind": kind,
                "path": None,
                "bytes": int(cl),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "too_large",
            }
            return "failed", None

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_file_bytes:
                manifest[fail_key] = {
                    "url": url,
                    "source_id": source_id,
                    "kind": kind,
                    "path": None,
                    "bytes": total,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "too_large",
                }
                return "failed", None
            chunks.append(chunk)
        data = b"".join(chunks)
    finally:
        resp.close()

    # Do not hoard empty or tiny error files
    if len(data) < 256:
        manifest[fail_key] = {
            "url": url,
            "source_id": source_id,
            "kind": kind,
            "path": None,
            "bytes": len(data),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "failed:empty_or_too_small",
        }
        return "failed", None

    digest = sha256_bytes(data)
    if digest in manifest or digest in raw_hashes:
        if digest not in manifest:
            manifest[digest] = {
                "url": url,
                "source_id": source_id,
                "kind": kind,
                "path": None,
                "bytes": len(data),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "duplicate",
            }
        return "duplicate", None

    ext = ".pdf" if (".pdf" in url.lower() or "pdf" in ctype.lower()) else ".html"
    out_path = config.DOWNLOADED_DOCS_DIR / f"{source_id}_{digest[:16]}{ext}"
    out_path.write_bytes(data)
    manifest[digest] = {
        "url": url,
        "source_id": source_id,
        "kind": kind,
        "path": str(out_path),
        "bytes": len(data),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }
    return "downloaded", out_path


def download_all(progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Crawl verified SOURCE_REGISTRY entry pages and download deduplicated PDFs."""
    config.ensure_dirs()
    settings = config.get_settings()
    manifest: dict[str, Any] = load_json(config.DOWNLOAD_MANIFEST_PATH, {})
    raw_hashes = _raw_doc_hashes()
    downloaded = 0
    skipped_duplicate = 0
    failed = 0
    warnings: list[str] = []

    with requests.Session() as session:
        for src in config.SOURCE_REGISTRY:
            sid = src["source_id"]
            kind = src["kind"]
            entry_url = src["entry_url"]
            allowed_host = src["allowed_host"]
            if progress:
                progress(f"Checking {sid}...")

            if not robots_allows(entry_url, session=session):
                fail_key = sha256_bytes(f"fail|{entry_url}".encode("utf-8"))
                manifest[fail_key] = {
                    "url": entry_url,
                    "source_id": sid,
                    "kind": kind,
                    "path": None,
                    "bytes": 0,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "blocked_by_robots",
                }
                failed += 1
                warnings.append(f"{sid}: blocked by robots.txt")
                continue

            links = discover_links(entry_url, allowed_host, session=session)
            if not links:
                fail_key = sha256_bytes(f"fail|{entry_url}".encode("utf-8"))
                manifest[fail_key] = {
                    "url": entry_url,
                    "source_id": sid,
                    "kind": kind,
                    "path": None,
                    "bytes": 0,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "failed:no_links_or_unreachable",
                }
                failed += 1
                warnings.append(f"{sid}: unreachable or no PDF links discovered")
                continue

            for url in links[: settings.max_downloads_per_source]:
                fail_key = sha256_bytes(f"fail|{url}".encode("utf-8"))
                if fail_key in manifest:
                    continue
                status, _ = _download_one_url(
                    url,
                    sid,
                    kind,
                    allowed_host,
                    manifest,
                    raw_hashes,
                    session,
                    settings.max_file_bytes,
                )
                if status == "downloaded":
                    downloaded += 1
                elif status == "duplicate":
                    skipped_duplicate += 1
                else:
                    failed += 1

    save_json_atomic(config.DOWNLOAD_MANIFEST_PATH, manifest)
    return {
        "downloaded": downloaded,
        "skipped_duplicate": skipped_duplicate,
        "failed": failed,
        "warnings": warnings,
    }


def lookup_verified_sources(
    query: str,
    kind: str | None = None,
) -> dict[str, Any]:
    """
    Perform a single-pass verified-source lookup strictly against SOURCE_REGISTRY allow-listed
    Pakistani legal portals when a requested record is missing from local storage.
    Never downloads from unverified hosts or random websites.
    """
    settings = config.get_settings()
    result: dict[str, Any] = {
        "found": False,
        "downloaded": 0,
        "paths": [],
        "sources_checked": [],
        "warnings": [],
    }
    if settings.disable_network_downloads:
        result["warnings"].append("Network downloads disabled; single verified lookup skipped.")
        return result

    config.ensure_dirs()
    manifest: dict[str, Any] = load_json(config.DOWNLOAD_MANIFEST_PATH, {})
    raw_hashes = _raw_doc_hashes()
    q_tokens = [tok.lower() for tok in query.split() if len(tok) >= 3][:6]

    with requests.Session() as session:
        for src in config.SOURCE_REGISTRY:
            if kind and src["kind"] != kind:
                continue
            sid = src["source_id"]
            allowed_host = src["allowed_host"]
            entry_url = src["entry_url"]
            result["sources_checked"].append(allowed_host)
            if not robots_allows(entry_url, session=session):
                continue
            links = discover_links(entry_url, allowed_host, session=session)
            if not links:
                continue
            matching = [
                u for u in links if any(tok in u.lower() for tok in q_tokens)
            ] if q_tokens else []
            for url in matching[:2]:
                status, out_path = _download_one_url(
                    url,
                    sid,
                    src["kind"],
                    allowed_host,
                    manifest,
                    raw_hashes,
                    session,
                    settings.max_file_bytes,
                )
                if status == "downloaded" and out_path is not None:
                    result["downloaded"] += 1
                    result["paths"].append(str(out_path))
                    result["found"] = True

    save_json_atomic(config.DOWNLOAD_MANIFEST_PATH, manifest)
    return result


def seed_offline_bootstrap(conn=None, force: bool = False) -> dict[str, int]:
    """Idempotently seed curated statutes and synthetic judgments (when real judgments < 30)."""
    init_db()
    owns_conn = conn is None
    c = conn or get_conn()
    try:
        before_statutes = count_records(c, "statute", real_only=False)
        before_judgments = count_records(c, "judgment", real_only=False)

        for rec in generate_statute_records():
            upsert_record(c, rec, replace=False)

        real_judgments = count_records(c, "judgment", real_only=True)
        if force or real_judgments < config.REAL_JUDGMENT_MIN:
            for rec in generate_synthetic_judgments():
                upsert_record(c, rec, replace=False)

        c.commit()
        after_statutes = count_records(c, "statute", real_only=False)
        after_judgments = count_records(c, "judgment", real_only=False)
        return {
            "statutes_added": max(0, after_statutes - before_statutes),
            "judgments_added": max(0, after_judgments - before_judgments),
        }
    finally:
        if owns_conn:
            c.close()


def run_downloader() -> dict[str, Any]:
    """Run network download (unless disabled) and seed offline bootstrap when needed."""
    init_db()
    settings = config.get_settings()
    warnings: list[str] = []
    dl_res = {"downloaded": 0, "skipped_duplicate": 0, "failed": 0, "warnings": []}

    if settings.disable_network_downloads:
        warnings.append("Network downloads disabled (DISABLE_NETWORK_DOWNLOADS=1).")
    else:
        dl_res = download_all()
        warnings.extend(dl_res.get("warnings", []))

    conn = get_conn()
    try:
        real_j = count_records(conn, "judgment", real_only=True)
        boot_res = seed_offline_bootstrap(conn, force=(real_j < config.REAL_JUDGMENT_MIN))
    finally:
        conn.close()

    return {
        "downloaded": dl_res["downloaded"],
        "skipped_duplicate": dl_res["skipped_duplicate"],
        "failed": dl_res["failed"],
        "statutes_added": boot_res["statutes_added"],
        "judgments_added": boot_res["judgments_added"],
        "warnings": warnings,
    }

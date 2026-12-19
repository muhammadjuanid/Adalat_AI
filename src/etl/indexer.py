from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

if os.getenv("ADALAT_DISABLE_FAISS", "0") == "1":
    faiss = None  # type: ignore
else:
    try:
        import faiss  # type: ignore

        if not hasattr(faiss, "IndexFlatIP"):
            faiss = None  # type: ignore
    except (ImportError, OSError, Exception):
        faiss = None  # type: ignore

from src import config
from src.db import db_signature, fetch_records, get_conn, init_db

logger = config.get_logger(__name__)


class _NumpyFlatIPIndex:
    """Pure-NumPy cosine/inner-product index fallback when faiss DLL is unavailable."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vecs = np.zeros((0, dim), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return int(self._vecs.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._vecs.shape[0] == 0:
            self._vecs = arr
        else:
            self._vecs = np.vstack([self._vecs, arr])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if self.ntotal == 0 or k <= 0:
            return np.zeros((q.shape[0], 0), dtype=np.float32), np.zeros((q.shape[0], 0), dtype=np.int64)
        sims = q @ self._vecs.T
        top_k = min(k, self.ntotal)
        idx = np.argsort(-sims, axis=1)[:, :top_k]
        scores = np.take_along_axis(sims, idx, axis=1)
        return scores.astype(np.float32), idx.astype(np.int64)

MIN_SCORE = {
    "sentence-transformers": 0.20,
    "hashing_fallback": 0.05,
}

_EMBEDDER_CACHE: "Embedder | None" = None


class Embedder:
    """Unified 384-d L2-normalised embedder with deterministic offline hashing fallback."""

    def __init__(self) -> None:
        self.dim: int = config.EMBEDDING_DIM
        self.name: str = "hashing_fallback"
        self._st_model: Any = None
        self._hv = HashingVectorizer(
            n_features=self.dim,
            analyzer="char_wb",
            ngram_range=(2, 4),
            alternate_sign=False,
            norm="l2",
        )
        self._try_load_sentence_transformer()

    def _try_load_sentence_transformer(self) -> None:
        if os.getenv("ADALAT_FORCE_HASHING_EMBEDDER", "0") == "1":
            return
        try:
            from sentence_transformers import SentenceTransformer

            local_only = config.get_settings().disable_network_downloads
            kwargs: dict[str, Any] = {}
            if local_only:
                kwargs["local_files_only"] = True
            self._st_model = SentenceTransformer(config.EMBEDDING_MODEL, **kwargs)
            self.name = "sentence-transformers"
        except Exception as exc:
            logger.warning(
                "SentenceTransformer unavailable (%s); using hashing_fallback embedder.", exc
            )
            self._st_model = None
            self.name = "hashing_fallback"

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into float32 L2-normalised array of shape (n, 384)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        clean = [t if isinstance(t, str) else str(t or "") for t in texts]
        if self._st_model is not None:
            try:
                vecs = self._st_model.encode(
                    clean,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                arr = np.asarray(vecs, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                return _l2_normalize(arr)
            except Exception as exc:
                logger.warning("SentenceTransformer encode failed (%s); falling back to hashing.", exc)
        mat = self._hv.transform(clean).toarray().astype(np.float32)
        return _l2_normalize(mat)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def get_embedder() -> Embedder:
    """Return cached singleton Embedder."""
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        _EMBEDDER_CACHE = Embedder()
    return _EMBEDDER_CACHE


def record_embedding_text(rec: dict[str, Any]) -> str:
    """Build the canonical text snippet used to embed a legal_records row."""
    title = rec.get("title_or_citation") or ""
    cat = rec.get("case_category") or ""
    summary = rec.get("case_summary") or ""
    if rec.get("record_type") == "statute":
        full = (rec.get("full_text") or "")[:1200]
        return f"{title} {cat} {summary} {full}".strip()
    city = rec.get("city") or ""
    court = rec.get("court_or_forum") or ""
    decision = (rec.get("judge_decision") or "")[:500]
    return f"{title} {cat} {city} {court} {summary} {decision}".strip()


def build_index(force: bool = False) -> dict[str, Any]:
    """Build or refresh FAISS IndexFlatIP over all records in SQLite."""
    config.ensure_dirs()
    init_db()
    embedder = get_embedder()

    conn = get_conn()
    try:
        sig = db_signature(conn)
        records = fetch_records(conn)
    finally:
        conn.close()

    if not records:
        return {"vectors": 0, "embedder": embedder.name, "rebuilt": False}

    if not force and config.FAISS_META_FILE.exists() and config.FAISS_INDEX_FILE.exists():
        try:
            meta = json.loads(config.FAISS_META_FILE.read_text(encoding="utf-8"))
            if (
                meta.get("db_signature") == sig
                and meta.get("embedder") == embedder.name
                and int(meta.get("count", -1)) == len(records)
            ):
                return {"vectors": len(records), "embedder": embedder.name, "rebuilt": False}
        except Exception:
            pass

    texts = [record_embedding_text(r) for r in records]
    vectors = embedder.encode(texts)
    used_faiss = False
    if faiss is not None:
        try:
            index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
            index.add(vectors)
            faiss.write_index(index, str(config.FAISS_INDEX_FILE))
            used_faiss = True
        except (ImportError, OSError, Exception) as exc:
            logger.warning("FAISS build failed (%s); using NumPy FlatIP fallback index.", exc)
    if not used_faiss:
        logger.warning("FAISS native library unavailable; using NumPy FlatIP fallback index.")
        index = _NumpyFlatIPIndex(config.EMBEDDING_DIM)
        index.add(vectors)
        with open(config.FAISS_INDEX_FILE, "wb") as fh:
            np.save(fh, vectors)

    id_map = [
        {"record_id": r["record_id"], "record_type": r["record_type"]}
        for r in records
    ]
    meta = {
        "embedder": embedder.name,
        "dim": config.EMBEDDING_DIM,
        "count": len(records),
        "db_signature": sig,
        "backend": "faiss" if used_faiss else "numpy_fallback",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    tmp_map = config.FAISS_IDMAP_FILE.with_suffix(".json.tmp")
    tmp_map.write_text(json.dumps(id_map, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_map, config.FAISS_IDMAP_FILE)

    tmp_meta = config.FAISS_META_FILE.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_meta, config.FAISS_META_FILE)

    return {"vectors": len(records), "embedder": embedder.name, "rebuilt": True}


def load_index() -> tuple[Any | None, list[dict[str, Any]], dict[str, Any]]:
    """Load FAISS (or NumPy fallback) index, id_map, and metadata safely."""
    if (
        not config.FAISS_INDEX_FILE.exists()
        or not config.FAISS_IDMAP_FILE.exists()
        or not config.FAISS_META_FILE.exists()
    ):
        return None, [], {}
    try:
        id_map = json.loads(config.FAISS_IDMAP_FILE.read_text(encoding="utf-8"))
        meta = json.loads(config.FAISS_META_FILE.read_text(encoding="utf-8"))
        if meta.get("backend", "faiss") == "faiss":
            if faiss is None:
                logger.warning("FAISS index found on disk but FAISS is unavailable; rebuilding fallback index.")
                return None, [], {}
            index = faiss.read_index(str(config.FAISS_INDEX_FILE))
        else:
            with open(config.FAISS_INDEX_FILE, "rb") as fh:
                vecs = np.load(fh)
            idx_obj = _NumpyFlatIPIndex(int(meta.get("dim", config.EMBEDDING_DIM)))
            idx_obj.add(vecs)
            index = idx_obj
        return index, id_map, meta
    except Exception as exc:
        logger.warning("Failed to load FAISS index: %s", exc)
        return None, [], {}


def search(query: str, record_type: str | None = None, k: int = 20) -> list[dict[str, Any]]:
    """Search the FAISS index, optionally filtered by record_type."""
    if not query or not query.strip() or k <= 0:
        return []
    index, id_map, meta = load_index()
    if (index is None or index.ntotal == 0 or not id_map) and config.DB_PATH.exists():
        build_index(force=True)
        index, id_map, meta = load_index()
    if index is None or index.ntotal == 0 or not id_map:
        return []

    embedder = get_embedder()
    if meta.get("embedder") and meta.get("embedder") != embedder.name:
        build_index(force=True)
        index, id_map, meta = load_index()
        if index is None or index.ntotal == 0:
            return []

    qvec = embedder.encode([query])
    fetch_k = min(max(k * 5, k), int(index.ntotal))
    scores, indices = index.search(qvec, fetch_k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(id_map):
            continue
        item = id_map[idx]
        if record_type is not None and item.get("record_type") != record_type:
            continue
        results.append(
            {
                "record_id": item["record_id"],
                "record_type": item["record_type"],
                "score": float(score),
            }
        )
        if len(results) >= k:
            break
    return results

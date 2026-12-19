# Adalat AI — Submission Summary

## Primary UI & Reference Snapshot
- **Primary UI:** [`ui/app.py`](ui/app.py) (bilingual `EN` / `UR` RTL Streamlit application with case intake, role Q&A, SHAP win-probability analysis, precedent timeline, adversarial debate, and live SQLite analytics).
- **Optional API:** [`ui/api.py`](ui/api.py) (FastAPI backend).
- **Reference Snapshot:** [`lovable_ui/`](lovable_ui/) is frozen strictly as a static TSX/CSS UI/layout reference snapshot (not a runnable Node/Vite build).

## Security & Offline Defaults
- **API Key Gate (`ui/api.py`):** When `ADALAT_API_KEY` is set, `/analyze`, `/intake/voice`, `/intake/ocr`, `/lookup`, and `/drafts/{filename}` require a matching `X-API-Key` header (`hmac.compare_digest`, returning `401 Unauthorized` if missing/invalid). `/health` remains open (`200 OK`).
- **Rate Limiting (`ui/api.py`):** Thread-safe in-memory per-client sliding-window limiter (`ADALAT_RATE_LIMIT_PER_MIN`, default `30` req/min, keyed by `X-API-Key` hash or client IP; returns `429 Too Many Requests` with `Retry-After`). `/health` is exempt.
- **Offline Startup Default (`src/config.py`):** `DISABLE_NETWORK_DOWNLOADS` defaults to `"1"` when unset (override with `DISABLE_NETWORK_DOWNLOADS=0` to enable portal downloads). Set `ADALAT_DISABLE_FAISS=1` on Windows hosts where Application Control blocks `_swigfaiss.pyd`.

## Data Honesty & Role Gating
- **Synthetic-Only Baseline:** At audit time, SQLite (`data/processed/adalat_ai.db`) contains `47` paraphrased Pakistani statute seeds and `60` synthetic bootstrap judgments (`SYN-001`–`SYN-060`) with `0` real judgments (`n_real: 0`). Whenever `real_judgments < 30`, [`ui/app.py`](ui/app.py) renders a prominent bilingual **"Synthetic-Only Baseline (Not for legal reliance)"** warning banner in both `EN` and `UR`, and `SYN-` rows are excluded from `verified_lookup()` and `.docx` precedent citations.
- **Advocate-Only `.docx` Gating:** Word draft export is restricted to `Advocate / Lawyer` (`CaseContext.is_advocate == True`), enforced on the backend in [`src/schemas.py`](src/schemas.py), [`src/agents/debate_and_drafter.py`](src/agents/debate_and_drafter.py), [`src/pipeline.py`](src/pipeline.py), and [`ui/api.py`](ui/api.py) (anti-spoofing recomputes `is_advocate` from `user_role`).

## Quick Demo Run Command
```powershell
# Windows PowerShell (offline-safe demo)
$env:DISABLE_NETWORK_DOWNLOADS="1"
$env:ADALAT_DISABLE_FAISS="1"
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

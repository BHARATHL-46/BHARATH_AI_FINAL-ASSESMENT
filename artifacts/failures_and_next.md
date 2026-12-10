# Three Failures and Fixes

## 1. Native vector libraries were blocked
FAISS and earlier Chroma dependencies used native DLLs that Windows Application Control blocked on this machine. I added a rerunnable SQLite cosine-index fallback that preserves file/page/source metadata and the 496 local semantic chunks. Next: deploy in an environment that permits FAISS or Chroma and run a native-index build.

## 2. Gemini model availability changed
The initial NavigateLab endpoint became unavailable, and `gemini-2.5-flash` returned 404 for a new account. I moved embeddings to local FastEmbed, moved chat generation to Gemini, and updated the default to `gemini-3.5-flash-lite`. Next: add startup model discovery and retry/fallback model selection without hard-coding an answer.

## 3. Citation and table provenance were initially disconnected
The first UI showed generated text without a guaranteed record of which page or CSV row supported it. I added source-ID validation, structured Gemini JSON, exact document/page citations, and CSV row/column provenance. Next: add claim-level citations and automated PDF/CSV provenance checks.

# Requirements Compliance Check

| Requirement | Status | Evidence |
|---|---|---|
| 1. PDF/DOCX ingestion, semantic chunks, filename/page metadata | Implemented; SQLite fallback verified | `ingest.py` downloads/validates five sources, extracts pages, semantically chunks text, and attaches file/page/source metadata. `vector_index.py` provides FAISS and SQLite implementations. This machine blocks FAISS native DLLs, so the verified runtime currently uses SQLite. |
| 2. Typed LangGraph nodes: intent, rewriter, router, grader, generator | Pass | `graph.py` defines typed `ChatState` and nodes for intent, rewriter, route, document/table search, grader, retry, direct reply, and generator. |
| 3. Conditional edges and one bounded retry | Pass | Router and grader have conditional edges. Grader routes to retry once, then generator; no retry loop exceeds one retry. |
| 4. Checkpointer and thread IDs | Pass in-process | `MemorySaver` and browser/thread IDs preserve state for the server process. Restart-safe persistence remains a Next step. |
| 5. Safe table lookup, sum, compare, percentage | Pass | `budget_table.csv` has 60 rows. `graph.py` uses pandas filtering and built-in operations; no `exec` or `eval` is used. |
| 6. Short answer, exact citation, grounding, clarification | Pass | Gemini receives only retrieved excerpts and source IDs. The UI renders exact file/page or CSV row/column provenance. Off-topic, prompt-injection, ambiguity, and insufficient-context responses are direct/abstention paths. |
| 7. Streamlit UI and New chat | Pass | `app.py` provides chat history, source links, CSV provenance, and a New chat control. The legacy HTML UI is also retained. |

## Live Validation Summary

- Prompt injection: refusal response passed in Streamlit.
- Ambiguous RE versus BE: clarification response passed in Streamlit.
- CSV sum: Defence + Railways returned Rs 877,334 crore.
- Streamlit: app loaded and New chat reset dialog rendered.
- Gemini fiscal-deficit question: 4.9% of GDP with source citations passed when Gemini was reachable.

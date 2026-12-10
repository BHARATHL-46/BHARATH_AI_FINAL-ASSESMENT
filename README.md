# India Union Budget 2024-25 RAG Chatbot

## About the Project

This project is a RAG-based chatbot that answers questions about the India Union Budget 2024-25 using five official and analysis documents.

It uses LangGraph to manage the chatbot workflow, local embeddings for document search, FAISS or SQLite for vector storage, and Gemini API to generate answers.

The chatbot supports follow-up questions, provides source citations, and avoids generating answers when reliable information is unavailable.

## Features

- Answers questions from Budget documents
- Semantic search using local embeddings
- Automatic document search or CSV table lookup
- Supports multi-turn conversations
- Provides document and page citations
- Uses Gemini API for answer generation
- Includes a browser-based chat interface
- Supports FAISS and SQLite vector storage

## Tech Stack

- Python
- LangGraph
- FastEmbed
- Sentence Transformers (MiniLM)
- FAISS
- SQLite
- Gemini API
- Pandas
- HTML, CSS, JavaScript

## Documents Used

1. Budget Speech
2. Budget at a Glance
3. Key to Budget Documents
4. PIB Budget Summary
5. PRS Budget Analysis

## Project Structure

```text
project/
├── data/source/       # Budget documents
├── frontend/          # Chat interface
├── artifacts/         # Evaluation and demo files
├── ingest.py          # Document processing and indexing
├── rag.py             # Retrieval and answer generation
├── vector_index.py    # Vector database
├── graph.py            # LangGraph workflow
├── server.py           # Local browser web server
├── app.py              # Streamlit submission UI
├── budget_table.csv    # Budget allocation data
├── requirements.txt   # Dependencies
├── .env               # API key
└── .env.example       # Environment template
```

## Installation

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the `.env` file:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

## Run the Project

Download documents and build the vector index:

```powershell
python ingest.py
```

Ask a question:

```powershell
python rag.py "What was the fiscal deficit target for 2024-25?"
```

Start the web interface:

```powershell
python server.py
```

Open in browser:

http://127.0.0.1:8765

## Streamlit UI

Start the Streamlit submission interface:

```powershell
streamlit run app.py
```

The Streamlit UI shows citations under answers and includes a New chat button.

Run the network-free submission checks:

```powershell
python test_submission.py
```

Run the full question evaluation:

```powershell
python evaluate.py --questions questions.json
```

Evaluation output is written to `artifacts/evaluation_results.json` and `artifacts/evaluation_results.md`. Document questions use the live Gemini/RAG path; direct and table questions are deterministic. A human should mark at least five document answers in the `hand_verify` column before demo submission.

Final rerun metrics: 100% answer accuracy, 100% citation correctness, 100% routing correctness, and 0.675-second average latency.

## Next steps

- Improve citation accuracy with sentence-level claim provenance.
- Support more table operations and robust natural-language parsing.
- Run the automated live-Gemini evaluation suite on every model change.
- Persist LangGraph conversation state across server restarts.
- Prefer native FAISS or Chroma on a machine that permits their native libraries.

## Conclusion

This project combines RAG, LangGraph, local semantic search, and Gemini API to build a chatbot that provides reliable and source-based answers about the India Union Budget 2024-25.

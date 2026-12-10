"""Serve the local Budget RAG test interface."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from rag import ROOT, answer_with_sources
from graph import graph
from vector_index import FAISS_INDEX_PATH, FaissVectorIndex, SQLiteVectorIndex, VECTOR_INDEX_PATH


FRONTEND_FILE = ROOT / "frontend" / "index.html"
HOST = "127.0.0.1"
PORT = 8765


def index_ready() -> bool:
    if os.getenv("VECTOR_BACKEND", "faiss").strip().lower() == "faiss":
        if (FAISS_INDEX_PATH / "index.faiss").is_file():
            try:
                if FaissVectorIndex().count() > 0:
                    return True
            except (ImportError, OSError):
                pass
    return VECTOR_INDEX_PATH.is_file() and SQLiteVectorIndex(VECTOR_INDEX_PATH).count() > 0


class BudgetChatHandler(BaseHTTPRequestHandler):
    server_version = "BudgetRAG/1.0"

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/api/health":
            self._send_json(
                200,
                {
                    "index_ready": index_ready(),
                    "api_configured": bool(os.getenv("GEMINI_API_KEY")),
                    "chat_model": os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
                },
            )
            return
        if route != "/":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            body = FRONTEND_FILE.read_bytes()
        except OSError:
            self._send_json(500, {"error": "The chat interface file is missing."})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/chat":
            self._send_json(404, {"error": "Not found"})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length < 1 or content_length > 12_000:
                self._send_json(413, {"error": "Keep each question under 12 KB."})
                return
            payload = json.loads(self.rfile.read(content_length))
            question = payload.get("question", "") if isinstance(payload, dict) else ""
            if not isinstance(question, str) or not question.strip():
                self._send_json(400, {"error": "Enter a question first."})
                return
            user_name = payload.get("user_name") if isinstance(payload, dict) else None
            thread_id = payload.get("thread_id") if isinstance(payload, dict) else None
            if not isinstance(user_name, str):
                user_name = None
            if not isinstance(thread_id, str) or not thread_id:
                thread_id = "default"
            config = {"configurable": {"thread_id": thread_id}}
            prior_state = graph.get_state(config).values
            prior_history = prior_state.get("thread_history", []) if isinstance(prior_state, dict) else []
            result = graph.invoke(
                {"question": question.strip(), "user_name": user_name or "", "thread_history": prior_history},
                config=config,
            )
            sources = result.get("sources", [])
            self._send_json(200, {"answer": result.get("answer", "I don't have enough reliable information"), "sources": sources})
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "The request body must be valid JSON."})
        except RuntimeError as error:
            print(f"Chat request failed ({type(error).__name__}).", flush=True)
            self._send_json(502, {"error": str(error)})
        except Exception as error:
            print(f"Chat request failed ({type(error).__name__}).", flush=True)
            self._send_json(
                503,
                {"error": "The RAG backend is not ready. Check the local server output."},
            )

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"{self.address_string()} - {format_string % args}", flush=True)


def main() -> None:
    print(f"Budget RAG test UI: http://{HOST}:{PORT}", flush=True)
    print("Listening on localhost only. Press Ctrl+C to stop.", flush=True)
    ThreadingHTTPServer((HOST, PORT), BudgetChatHandler).serve_forever()


if __name__ == "__main__":
    main()
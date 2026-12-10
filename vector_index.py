"""Small persistent cosine index used when Chroma cannot load locally."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parent
VECTOR_INDEX_PATH = ROOT / ".budget-vector-index.sqlite3"
FAISS_INDEX_PATH = ROOT / ".faiss-budget-index"
FAISS_METADATA_PATH = FAISS_INDEX_PATH / "documents.sqlite3"


class FaissVectorIndex:
    def __init__(self) -> None:
        import faiss

        self.faiss = faiss
        self.index_path = FAISS_INDEX_PATH / "index.faiss"
        self.metadata_path = FAISS_METADATA_PATH

    def replace(self, chunks: list[Any], vectors: list[list[float]]) -> None:
        import numpy as np

        if len(chunks) != len(vectors):
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or not matrix.shape[0]:
            raise ValueError("FAISS requires a non-empty matrix of embeddings.")
        self.faiss.normalize_L2(matrix)
        index = self.faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_index = self.index_path.with_suffix(".tmp")
        self.faiss.write_index(index, str(temporary_index))
        temporary_index.replace(self.index_path)
        with _connection(self.metadata_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS chunks "
                "(position INTEGER PRIMARY KEY, file_name TEXT NOT NULL, page INTEGER NOT NULL, "
                "source TEXT NOT NULL, content TEXT NOT NULL)"
            )
            connection.execute("DELETE FROM chunks")
            connection.executemany(
                "INSERT INTO chunks (position, file_name, page, source, content) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        position,
                        chunk.metadata["file_name"],
                        int(chunk.metadata["page"]),
                        chunk.metadata["source"],
                        chunk.page_content,
                    )
                    for position, chunk in enumerate(chunks)
                ],
            )

    def search(self, query_vector: list[float], limit: int) -> list[tuple[dict[str, Any], float]]:
        import numpy as np

        index = self.faiss.read_index(str(self.index_path))
        query = np.asarray([query_vector], dtype=np.float32)
        self.faiss.normalize_L2(query)
        scores, positions = index.search(query, limit)
        matches = []
        with _connection(self.metadata_path) as connection:
            for score, position in zip(scores[0], positions[0], strict=True):
                if position < 0:
                    continue
                row = connection.execute(
                    "SELECT file_name, page, source, content FROM chunks WHERE position = ?",
                    (int(position),),
                ).fetchone()
                if row:
                    matches.append(
                        (
                            {
                                "page_content": row[3],
                                "metadata": {"file_name": row[0], "page": row[1], "source": row[2]},
                            },
                            float(score),
                        )
                    )
        return matches

    def count(self) -> int:
        if not self.metadata_path.is_file():
            return 0
        with _connection(self.metadata_path) as connection:
            result = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(result[0]) if result else 0


class SQLiteVectorIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _connection(self.path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )

    def replace(self, chunks: list[Any], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            metadata = chunk.metadata
            rows.append(
                (
                    _chunk_id(metadata["file_name"], metadata["page"], chunk.page_content),
                    metadata["file_name"],
                    int(metadata["page"]),
                    metadata["source"],
                    chunk.page_content,
                    json.dumps(vector, separators=(",", ":")),
                )
            )
        with _connection(self.path) as connection:
            connection.execute("DELETE FROM chunks")
            connection.executemany(
                "INSERT INTO chunks (chunk_id, file_name, page, source, content, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def search(self, query_vector: list[float], limit: int) -> list[tuple[dict[str, Any], float]]:
        with _connection(self.path) as connection:
            rows = connection.execute(
                "SELECT file_name, page, source, content, embedding FROM chunks"
            ).fetchall()

        matches = []
        for file_name, page, source, content, encoded_vector in rows:
            vector = json.loads(encoded_vector)
            score = _cosine_similarity(query_vector, vector)
            matches.append(
                (
                    {
                        "page_content": content,
                        "metadata": {"file_name": file_name, "page": page, "source": source},
                    },
                    score,
                )
            )
        return sorted(matches, key=lambda match: match[1], reverse=True)[:limit]

    def count(self) -> int:
        with _connection(self.path) as connection:
            result = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(result[0]) if result else 0


@contextmanager
def _connection(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _chunk_id(file_name: str, page: int, content: str) -> str:
    import hashlib

    return hashlib.sha256(f"{file_name}\0{page}\0{content}".encode("utf-8")).hexdigest()


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if not left_norm or not right_norm:
        return -1.0
    return dot / (left_norm * right_norm)
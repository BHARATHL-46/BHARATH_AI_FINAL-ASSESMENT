"""Download the official 2024-25 Budget documents and build a semantic index."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from pypdf import PdfReader

from rag import get_embeddings
from vector_index import FAISS_INDEX_PATH, FaissVectorIndex, SQLiteVectorIndex, VECTOR_INDEX_PATH


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "data" / "source"
SOURCES = {
    "budget_speech.docx": "https://indiabudget.gov.in/budget2024-25/doc/budget_speech.docx",
    "bag1.pdf": "https://indiabudget.gov.in/budget2024-25/doc/Budget_at_Glance/bag1.pdf",
    "hkeybud2024.pdf": "https://indiabudget.gov.in/budget2024-25/doc/hkeybud2024.pdf",
    "doc2024723352501.pdf": "https://static.pib.gov.in/WriteReadData/specificdocs/documents/2024/jul/doc2024723352501.pdf",
    "Union_Budget_Analysis_2024-25.pdf": "https://prsindia.org/files/budget/budget_parliament/2024/Union_Budget_Analysis_2024-25.pdf",
}


def _validate_download(path: Path) -> bool:
    try:
        with path.open("rb") as document:
            header = document.read(4)
            if path.suffix == ".docx":
                return header == b"PK\x03\x04"
            if header != b"%PDF":
                return False
            document.seek(-2048, 2)
            return b"%%EOF" in document.read()
    except OSError:
        return False


def download_documents(refresh: bool = False) -> list[Path]:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, url in SOURCES.items():
        path = SOURCE_DIR / filename
        if refresh or not _validate_download(path):
            response = requests.get(url, timeout=(15, 120))
            response.raise_for_status()
            content = response.content
            expected = b"PK\x03\x04" if path.suffix == ".docx" else b"%PDF"
            if not content.startswith(expected):
                raise ValueError(f"Unexpected response while downloading {filename}; expected the original document.")
            if path.suffix == ".pdf" and b"%%EOF" not in content[-2048:]:
                raise ValueError(f"The downloaded PDF {filename} appears incomplete; it has no EOF marker.")
            path.write_bytes(content)
        paths.append(path)
        print(f"Ready: {path.name}")
    return paths


def _docx_to_pdf(docx_path: Path, output_dir: Path) -> Path:
    output_path = output_dir / f"{docx_path.stem}.pdf"
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        result = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(output_dir), str(docx_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and output_path.exists():
            return output_path

    try:
        from docx2pdf import convert

        convert(str(docx_path), str(output_path))
        if output_path.exists():
            return output_path
    except Exception:
        pass

    raise RuntimeError(
        "Accurate page citations for the Budget Speech require Microsoft Word or LibreOffice. "
        "Install either, then rerun ingestion."
    )


def _read_docx_saved_pages(docx_path: Path, source_url: str) -> list[Document]:
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    tags = {"w": namespace}
    page_break_tag = f"{{{namespace}}}lastRenderedPageBreak"
    explicit_break_tag = f"{{{namespace}}}br"
    text_tag = f"{{{namespace}}}t"
    rendered_breaks = 0
    page_number = 1
    page_text = []
    pages = []

    with zipfile.ZipFile(docx_path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))

    for paragraph in root.findall(".//w:p", tags):
        for node in paragraph.iter():
            if node.tag == text_tag and node.text:
                page_text.append(node.text)
            elif node.tag == page_break_tag or (
                node.tag == explicit_break_tag and node.attrib.get(f"{{{namespace}}}type") == "page"
            ):
                rendered_breaks += 1
                content = "".join(page_text).strip()
                if content:
                    pages.append(
                        Document(
                            page_content=content,
                            metadata={"file_name": docx_path.name, "page": page_number, "source": source_url},
                        )
                    )
                page_text = []
                page_number += 1

    if not rendered_breaks:
        return []
    content = "".join(page_text).strip()
    if content:
        pages.append(
            Document(
                page_content=content,
                metadata={"file_name": docx_path.name, "page": page_number, "source": source_url},
            )
        )
    return pages


def _read_pdf_pages(pdf_path: Path, source_name: str, source_url: str) -> list[Document]:
    pages = []
    pdf = PdfReader(str(pdf_path))
    for page_number, page in enumerate(pdf.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "file_name": source_name,
                        "page": page_number,
                        "source": source_url,
                    },
                )
            )
    return pages


def load_source_pages(paths: list[Path]) -> list[Document]:
    pages = []
    with tempfile.TemporaryDirectory(prefix="budget-speech-") as temp_dir:
        for path in paths:
            source_url = SOURCES[path.name]
            if path.suffix.lower() == ".docx":
                try:
                    pdf_path = _docx_to_pdf(path, Path(temp_dir))
                    pages.extend(_read_pdf_pages(pdf_path, path.name, source_url))
                except RuntimeError:
                    saved_pages = _read_docx_saved_pages(path, source_url)
                    if not saved_pages:
                        raise
                    pages.extend(saved_pages)
            else:
                pages.extend(_read_pdf_pages(path, path.name, source_url))
    return pages


def build_index(refresh: bool = False) -> int:
    embeddings = get_embeddings()
    embeddings.embed_query("India Union Budget 2024-25 semantic index preflight.")
    paths = download_documents(refresh=refresh)
    page_documents = load_source_pages(paths)
    if not page_documents:
        raise RuntimeError("No readable page text was extracted from the source documents.")

    splitter = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=85,
    )
    chunks = splitter.split_documents(page_documents)
    if not chunks:
        raise RuntimeError("Semantic chunking produced no indexable text.")

    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    backend = os.getenv("VECTOR_BACKEND", "faiss").strip().lower()
    if backend == "faiss":
        try:
            FaissVectorIndex().replace(chunks, vectors)
            print(f"Indexed {len(chunks)} semantic chunks in FAISS from {len(paths)} source documents.")
            return len(chunks)
        except (ImportError, OSError):
            print("FAISS is unavailable here; switching to the SQLite fallback.")
    elif backend != "sqlite":
        raise ValueError("VECTOR_BACKEND must be 'faiss' or 'sqlite'.")

    if backend == "sqlite" or backend == "faiss":
        SQLiteVectorIndex(VECTOR_INDEX_PATH).replace(chunks, vectors)
        print(f"Indexed {len(chunks)} semantic chunks in SQLite from {len(paths)} source documents.")
    return len(chunks)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Redownload all source documents before indexing.")
    args = parser.parse_args()
    build_index(refresh=args.refresh)


if __name__ == "__main__":
    main()
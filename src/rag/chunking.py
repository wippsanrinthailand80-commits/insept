"""Document loading + deterministic chunking for the RAG pipeline.

Supports plain text / markdown / JSON / JSONL out of the box; PDF and HTML are
opt-in via optional dependencies so the core stays dependency-light.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from rag._paths import ROOT_DIR  # noqa: F401  (ensures src/ is importable)
from retrieval import Document

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".text", ".json", ".jsonl", ".ndjson"}
_PARAGRAPH_RE = re.compile(r"\n\s*\n+")


@dataclass
class Chunk:
    """One retrievable unit. `citation` is the tag the generator may cite."""

    id: str
    doc_id: str
    text: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[source:{self.id}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Chunk":
        return cls(
            id=str(raw["id"]),
            doc_id=str(raw.get("doc_id", raw["id"])),
            text=str(raw["text"]),
            chunk_index=int(raw.get("chunk_index", 0)),
            metadata=dict(raw.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_documents(path: str | Path, *, recursive: bool = True) -> list[Document]:
    """Load every supported file under `path` into `retrieval.Document`s."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    files = _iter_files(p, recursive=recursive)
    docs: list[Document] = []
    for f in files:
        docs.extend(_load_file(f))
    if not docs:
        raise ValueError(f"No loadable documents under {p} (supported: {sorted(SUPPORTED_SUFFIXES)})")
    return docs


def _iter_files(p: Path, *, recursive: bool) -> Iterable[Path]:
    if p.is_file():
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported file type: {p.suffix}")
        yield p
        return
    globber = p.rglob("*") if recursive else p.glob("*")
    for f in sorted(globber):
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES:
            yield f


def _load_file(path: Path) -> list[Document]:
    rel = path.name
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    doc_id = _slug(path.stem)
    base_meta: dict[str, Any] = {"source": path.name, "path": str(path), "suffix": suffix}

    if suffix in {".jsonl", ".ndjson"}:
        out: list[Document] = []
        for i, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            body = _row_text(row)
            if not body:
                continue
            rid = str(row.get("id") or f"{doc_id}-{i}")
            meta = dict(base_meta)
            meta.update({k: v for k, v in row.items() if isinstance(v, (str, int, float, bool)) and k not in {"text", "content"}})
            meta["title"] = str(row.get("title") or rel)
            out.append(Document(id=rid, text=body, metadata=meta))
        if not out:
            raise ValueError(f"{path}: no JSONL rows with text/content")
        return out

    if suffix == ".json":
        data = json.loads(text)
        rows = data if isinstance(data, list) else data.get("documents", data.get("data", [data]))
        out = []
        for i, row in enumerate(rows, 1):
            if isinstance(row, str):
                body, rid, title = row, f"{doc_id}-{i}", rel
            elif isinstance(row, dict):
                body = _row_text(row)
                rid = str(row.get("id") or f"{doc_id}-{i}")
                title = str(row.get("title") or rel)
            else:
                continue
            if not body:
                continue
            meta = dict(base_meta)
            meta.update({k: v for k, v in (row.items() if isinstance(row, dict) else []) if isinstance(v, (str, int, float, bool)) and k not in {"text", "content"}})
            meta["title"] = title
            out.append(Document(id=rid, text=body, metadata=meta))
        if not out:
            raise ValueError(f"{path}: no usable JSON documents")
        return out

    # .txt / .md
    title = _markdown_title(text) or path.name
    return [Document(id=doc_id, text=text, metadata={**base_meta, "title": title})]


def _row_text(row: Any) -> str:
    if isinstance(row, str):
        return row.strip()
    if not isinstance(row, dict):
        return ""
    for key in ("text", "content", "document", "body", "passage", "article"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _markdown_title(text: str) -> str:
    for line in text.splitlines():
        m = re.match(r"^\s*#\s+(.+?)\s*$", line)
        if m:
            return m.group(1).strip()
    return ""


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\u0E00-\u0E7F]+", "-", text.strip().lower()).strip("-")
    return slug or "doc"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 80,
) -> list[Chunk]:
    """Split documents into overlapping character chunks, preserving metadata."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[Chunk] = []
    used_ids: dict[str, int] = {}
    for doc in documents:
        doc_key = doc.id
        used_ids[doc_key] = used_ids.get(doc_key, 0) + 1
        if used_ids[doc_key] > 1:  # duplicate document ids in input
            doc_key = f"{doc.id}-{used_ids[doc_key]}"
        pieces = _split_text(doc.text, chunk_size=chunk_size, overlap=chunk_overlap)
        pieces = [p for p in pieces if len(p.strip()) >= min_chunk_chars] or [doc.text[:chunk_size]]
        for i, piece in enumerate(pieces):
            cid = f"{doc_key}#{i}"
            meta = dict(doc.metadata)
            meta.setdefault("title", doc_key)
            chunks.append(
                Chunk(
                    id=cid,
                    doc_id=doc_key,
                    text=piece.strip(),
                    chunk_index=i,
                    metadata=meta,
                )
            )
    return chunks


def _split_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Prefer paragraph boundaries; fall back to sentence/whitespace splitting.
    units = _paragraph_units(text, chunk_size)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
        else:
            current = unit
        # A single unit can still be too big.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            tail = current[chunk_size - overlap : chunk_size] if overlap else ""
            current = (tail + current[chunk_size:]).strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _paragraph_units(text: str, chunk_size: int) -> list[str]:
    units: list[str] = []
    for para in _PARAGRAPH_RE.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        # Split long paragraphs on sentence-ish boundaries first, then hard-wrap.
        sentences = re.split(r"(?<=[.!?。])\s+|\n", para)
        buf = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > chunk_size:
                if buf:
                    units.append(buf)
                    buf = ""
                units.extend(sent[i : i + chunk_size] for i in range(0, len(sent), chunk_size))
                continue
            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= chunk_size:
                buf = candidate
            else:
                units.append(buf)
                buf = sent
        if buf:
            units.append(buf)
    return units

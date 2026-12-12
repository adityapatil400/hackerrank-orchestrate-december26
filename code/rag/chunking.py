"""Markdown-aware deterministic document chunker for GrowthOrbit AI RAG."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from rag.document_loader import RagDocument, SourceType


class RagChunk(BaseModel):
    """Single deterministic text chunk with source attribution and temporal provenance."""

    chunk_id: str
    document_name: str
    source_type: SourceType
    campaign_id: str | None = None
    reported_on: str | None = None
    section_title: str = ""
    chunk_index: int
    text: str = Field(min_length=1)

    @staticmethod
    def _parse_date_int(value: str | None) -> int:
        if not value:
            return 0
        try:
            parsed = date.fromisoformat(value.strip())
        except ValueError:
            return 0
        return int(parsed.strftime("%Y%m%d"))

    def to_chroma_metadata(self) -> dict[str, Any]:
        """Convert metadata to ChromaDB-compatible primitive types (no None values)."""
        return {
            "chunk_id": self.chunk_id,
            "document_name": self.document_name,
            "source_type": self.source_type,
            "campaign_id": self.campaign_id or "",
            "reported_on": self.reported_on or "",
            "reported_on_int": self._parse_date_int(self.reported_on),
            "section_title": self.section_title,
            "chunk_index": self.chunk_index,
        }


class DocumentChunker:
    """Splits RagDocuments into section-aware chunks with deterministic chunk IDs."""

    _HEADER_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    def __init__(self, max_chars: int = 750, overlap_chars: int = 100) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    @staticmethod
    def _stable_chunk_id(
        *,
        source_type: str,
        document_name: str,
        campaign_id: str | None,
        reported_on: str | None,
        chunk_index: int,
        text: str,
    ) -> str:
        digest = hashlib.sha256(
            f"{source_type}|{document_name}|{campaign_id or ''}|{reported_on or ''}|{chunk_index}|{text}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        return f"chunk_{digest}"

    def _split_sections(self, content: str) -> list[tuple[str, str]]:
        matches = list(self._HEADER_RE.finditer(content))
        if not matches:
            return [("", content.strip())]

        sections: list[tuple[str, str]] = []
        preamble = content[: matches[0].start()].strip()
        if preamble:
            sections.append(("Overview", preamble))

        for i, match in enumerate(matches):
            title = match.group(2).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            body = content[start:end].strip()
            if body:
                sections.append((title, f"{title}\n{body}"))
            else:
                sections.append((title, title))
        return sections

    def _split_long_text(self, text: str) -> list[str]:
        if len(text) <= self.max_chars:
            return [text]

        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + self.max_chars)
            if end < n:
                # Prefer breaking at newline or space boundary when available.
                nl = text.rfind("\n", start + self.max_chars // 2, end)
                sp = text.rfind(" ", start + self.max_chars // 2, end)
                split_at = nl if nl > start else (sp if sp > start else end)
                end = split_at
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            start = max(end - self.overlap_chars, start + 1)
        return chunks

    def chunk_document(self, doc: RagDocument) -> list[RagChunk]:
        """Split a single RagDocument into deterministic RagChunks."""
        raw_sections = self._split_sections(doc.content)
        chunks: list[RagChunk] = []
        chunk_idx = 0
        for sec_title, sec_text in raw_sections:
            for piece in self._split_long_text(sec_text):
                cid = self._stable_chunk_id(
                    source_type=doc.source_type,
                    document_name=doc.document_name,
                    campaign_id=doc.campaign_id,
                    reported_on=doc.reported_on,
                    chunk_index=chunk_idx,
                    text=piece,
                )
                chunks.append(
                    RagChunk(
                        chunk_id=cid,
                        document_name=doc.document_name,
                        source_type=doc.source_type,
                        campaign_id=doc.campaign_id,
                        reported_on=doc.reported_on,
                        section_title=sec_title,
                        chunk_index=chunk_idx,
                        text=piece,
                    )
                )
                chunk_idx += 1
        return chunks

    def chunk_documents(self, docs: list[RagDocument]) -> list[RagChunk]:
        """Chunk a list of RagDocuments preserving deterministic order."""
        all_chunks: list[RagChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

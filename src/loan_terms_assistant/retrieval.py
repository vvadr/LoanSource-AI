"""Local retrieval over approved PDFs, preserving source page provenance."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Iterable

from .sources import SourceDocument, SourceRegistry


@dataclass(frozen=True)
class PageChunk:
    source: SourceDocument
    page: int
    text: str


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_page(text: str, size: int = 900, overlap: int = 180) -> list[str]:
    """Split text without losing the page attribution needed for citations."""
    text = _normalise(text)
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = text.rfind(". ", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class LexicalRetriever:
    """Cosine lexical retriever with no network dependency or external user data."""

    def __init__(self, registry: SourceRegistry):
        self.registry = registry
        self._chunks: list[PageChunk] = []
        self._vectors: list[Counter[str]] = []
        self._norms: list[float] = []
        self._idf: dict[str, float] = {}

    _STOP_WORDS = frozenset(
        {
            "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
            "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "our",
            "should", "the", "these", "this", "to", "under", "us", "we", "what", "when", "where",
            "who", "why", "with", "would", "you", "your", "name", "men", "menga", "nima", "qanday", "uchun",
        }
    )

    @staticmethod
    def _vector(text: str) -> Counter[str]:
        # Unicode word matching supports the English and Uzbek corpus without an
        # extra embedding model or a remote vector database.
        return Counter(
            token.lower()
            for token in re.findall(r"\b\w{2,}\b", text, re.UNICODE)
            if token.lower() not in LexicalRetriever._STOP_WORDS
        )

    def _weighted(self, vector: Counter[str]) -> Counter[str]:
        return Counter({token: count * self._idf.get(token, 0.0) for token, count in vector.items()})

    def build(self) -> None:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "Install requirements.txt before building the retrieval index."
            ) from exc

        chunks: list[PageChunk] = []
        for source in self.registry.documents:
            reader = PdfReader(str(self.registry.path_for(source)))
            for page_number, page in enumerate(reader.pages, start=1):
                for text in split_page(page.extract_text() or ""):
                    chunks.append(PageChunk(source=source, page=page_number, text=text))
        if not chunks:
            raise RuntimeError("No extractable text was found in the approved PDFs.")

        self._chunks = chunks
        raw_vectors = [self._vector(chunk.text) for chunk in chunks]
        document_frequency: Counter[str] = Counter()
        for vector in raw_vectors:
            document_frequency.update(vector.keys())
        count = len(raw_vectors)
        self._idf = {
            token: log((count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequency.items()
        }
        self._vectors = [self._weighted(vector) for vector in raw_vectors]
        self._norms = [sqrt(sum(count * count for count in vector.values())) for vector in self._vectors]

    def search(
        self, question: str, source_id: str, limit: int = 3, minimum_score: float = 0.12
    ) -> list[tuple[PageChunk, float]]:
        if not self._chunks:
            raise RuntimeError("Build the retrieval index before searching.")
        source = self.registry.get(source_id)
        query = self._weighted(self._vector(question))
        query_norm = sqrt(sum(count * count for count in query.values()))
        if not query_norm:
            return []
        candidates = [
            (
                self._chunks[index],
                sum(query[token] * vector[token] for token in query) / (query_norm * self._norms[index]),
            )
            for index, vector in enumerate(self._vectors)
            if self._chunks[index].source.id == source.id and self._norms[index]
        ]
        candidates = [(chunk, score) for chunk, score in candidates if score >= minimum_score]
        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[:limit]


def context_from(matches: Iterable[tuple[PageChunk, float]]) -> str:
    blocks = []
    for chunk, _score in matches:
        blocks.append(
            f"[SOURCE: {chunk.source.file}, PAGE: {chunk.page}]\n{chunk.text}"
        )
    return "\n\n".join(blocks)

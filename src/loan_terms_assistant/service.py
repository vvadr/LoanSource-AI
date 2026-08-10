"""Orchestrates policy, retrieval, generation, and citation presentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import quote

from .model import AdapterGenerator
from .policy import NOT_STATED, blocked_response
from .retrieval import LexicalRetriever, PageChunk, context_from
from .sources import SourceRegistry


@dataclass(frozen=True)
class ServiceResponse:
    answer: str
    status: str
    citations: tuple[PageChunk, ...] = ()


class LoanTermsService:
    def __init__(self, data_dir: str | Path, generator: AdapterGenerator | None = None):
        self.registry = SourceRegistry(data_dir)
        self.retriever = LexicalRetriever(self.registry)
        self.generator = generator or AdapterGenerator()

    def prepare(self) -> None:
        self.registry.verify_integrity()
        self.retriever.build()

    def ask(self, question: str, source_id: str) -> ServiceResponse:
        question = question.strip()
        if not question:
            return ServiceResponse("Please enter a question about the selected document.", "empty")
        blocked = blocked_response(question)
        if blocked:
            return ServiceResponse(blocked, "refused")

        matches = self.retriever.search(question, source_id)
        if not matches:
            return ServiceResponse(NOT_STATED, "not_stated")

        citations = tuple(chunk for chunk, _score in matches)
        generated = self.generator.answer(question, context_from(matches)).strip()
        # Citations are rendered from retrieval results only; discard an accidental
        # model-generated PDF/page claim rather than display an unverifiable one.
        generated = re.sub(r"\s*\([^\n)]*\.pdf[^\n)]*\)", "", generated).strip()
        if not generated:
            return ServiceResponse(NOT_STATED, "not_stated")
        if generated.lower() == NOT_STATED.lower():
            return ServiceResponse(NOT_STATED, "not_stated")
        return ServiceResponse(generated, "answered", citations)

    def render_markdown(self, response: ServiceResponse) -> str:
        if not response.citations:
            return response.answer
        rendered: list[str] = []
        seen: set[tuple[str, int]] = set()
        for chunk in response.citations:
            key = (chunk.source.file, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            path = self.registry.path_for(chunk.source)
            url = "/gradio_api/file=" + quote(str(path)) + f"#page={chunk.page}"
            rendered.append(f"[{chunk.source.label}, p. {chunk.page}]({url})")
        return f"{response.answer}\n\n**Sources:** " + " · ".join(rendered)

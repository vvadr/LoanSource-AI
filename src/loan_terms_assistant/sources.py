"""Approved document metadata and safe source-file lookup."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


@dataclass(frozen=True)
class SourceDocument:
    id: str
    label: str
    file: str
    page_count: int
    sha256: str
    languages: tuple[str, ...]


class SourceRegistry:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir).resolve()
        manifest_path = self.data_dir / "source_manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        self._by_id: dict[str, SourceDocument] = {}
        self._by_file: dict[str, SourceDocument] = {}
        for raw in payload["sources"]:
            source = SourceDocument(
                id=raw["id"],
                label=raw["label"],
                file=raw["file"],
                page_count=raw["page_count"],
                sha256=raw["sha256"],
                languages=tuple(raw["languages"]),
            )
            path = self.path_for(source)
            if not path.is_file():
                raise FileNotFoundError(f"Approved source file is missing: {path}")
            self._by_id[source.id] = source
            self._by_file[source.file] = source

    @property
    def documents(self) -> tuple[SourceDocument, ...]:
        return tuple(self._by_id.values())

    def get(self, source_id: str) -> SourceDocument:
        try:
            return self._by_id[source_id]
        except KeyError as exc:
            raise ValueError("Select one of the approved source documents.") from exc

    def by_file(self, filename: str) -> SourceDocument:
        try:
            return self._by_file[filename]
        except KeyError as exc:
            raise ValueError(f"Unapproved source file: {filename}") from exc

    def path_for(self, source: SourceDocument) -> Path:
        path = (self.data_dir / source.file).resolve()
        if self.data_dir not in path.parents:
            raise ValueError("Source path escapes the approved data directory.")
        return path

    def verify_integrity(self) -> None:
        """Fail closed if a public source file changed without manifest review."""
        for source in self.documents:
            path = self.path_for(source)
            actual = sha256(path.read_bytes()).hexdigest()
            if actual != source.sha256:
                raise RuntimeError(
                    f"Source checksum mismatch for {source.file}; review provenance and update "
                    "the manifest before using it."
                )

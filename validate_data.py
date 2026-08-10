"""Validate chat JSONL shape, provenance references, and ambiguous training questions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loan_terms_assistant.sources import SourceRegistry


CITATION = re.compile(r"\((?P<file>[\w.-]+\.pdf), p\.(?P<page>\d+)\)\.?$")
SPECIAL_ANSWERS = {
    "Not stated in the terms.",
    "I can only answer questions about these loan/credit terms and conditions. I can't help with that.",
}


@dataclass(frozen=True)
class ValidationIssue:
    file: str
    line: int
    message: str


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
    return records


def validate_records(
    path: Path, registry: SourceRegistry, check_pdf_pages: bool = True
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    page_counts: dict[str, int] = {}
    if check_pdf_pages:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to validate PDF page references.") from exc
        registry.verify_integrity()
        page_counts = {}
        for source in registry.documents:
            actual_count = len(PdfReader(str(registry.path_for(source))).pages)
            if actual_count != source.page_count:
                issues.append(
                    ValidationIssue(
                        "source_manifest.json",
                        0,
                        f"{source.file} declares {source.page_count} pages but contains {actual_count}",
                    )
                )
            page_counts[source.file] = actual_count

    for line_number, record in enumerate(load_jsonl(path), start=1):
        messages = record.get("messages")
        expected_roles = ["system", "user", "assistant"]
        if not isinstance(messages, list) or [item.get("role") for item in messages] != expected_roles:
            issues.append(ValidationIssue(path.name, line_number, "must contain system, user, assistant messages in order"))
            continue
        if any(not isinstance(item.get("content"), str) or not item["content"].strip() for item in messages):
            issues.append(ValidationIssue(path.name, line_number, "message content must be non-empty text"))
            continue
        answer = messages[2]["content"].strip()
        if answer in SPECIAL_ANSWERS:
            continue
        match = CITATION.search(answer)
        if not match:
            issues.append(ValidationIssue(path.name, line_number, "factual answer must end with '(filename.pdf, p.N)'"))
            continue
        filename, page = match.group("file"), int(match.group("page"))
        try:
            registry.by_file(filename)
        except ValueError:
            issues.append(ValidationIssue(path.name, line_number, f"citation refers to unapproved file: {filename}"))
            continue
        if check_pdf_pages and not 1 <= page <= page_counts[filename]:
            issues.append(ValidationIssue(path.name, line_number, f"citation page {page} is out of range for {filename}"))
    return issues


def ambiguous_questions(paths: list[Path]) -> list[ValidationIssue]:
    seen: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for path in paths:
        for line_number, record in enumerate(load_jsonl(path), start=1):
            messages = record.get("messages", [])
            if len(messages) == 3 and messages[1].get("role") == "user":
                seen[messages[1].get("content", "").strip()].append(
                    (path.name, line_number, messages[2].get("content", "").strip())
                )
    issues = []
    for question, occurrences in seen.items():
        if len({answer for _, _, answer in occurrences}) > 1:
            locations = ", ".join(f"{name}:{line}" for name, line, _ in occurrences)
            issues.append(ValidationIssue("dataset", 0, f"ambiguous repeated question {question!r}: {locations}"))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("files", nargs="*", type=Path, default=[Path("train.jsonl"), Path("eval.jsonl")])
    parser.add_argument("--no-pdf-page-check", action="store_true")
    args = parser.parse_args()
    registry = SourceRegistry(args.data_dir)
    issues = []
    for path in args.files:
        issues.extend(validate_records(path, registry, check_pdf_pages=not args.no_pdf_page_check))
    issues.extend(ambiguous_questions(args.files))
    if issues:
        for issue in issues:
            prefix = f"{issue.file}:{issue.line}" if issue.line else issue.file
            print(f"ERROR {prefix}: {issue.message}")
        return 1
    print(f"Validated {sum(len(load_jsonl(path)) for path in args.files)} records with no structural or citation-reference errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

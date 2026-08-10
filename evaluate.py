"""Produce a reviewable held-out evaluation report for the trained demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loan_terms_assistant.service import LoanTermsService


def source_id_from_expected(answer: str, service: LoanTermsService) -> str:
    for document in service.registry.documents:
        if document.file in answer:
            return document.id
    raise ValueError("Evaluation factual answers must cite one approved document.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--eval-file", type=Path, default=Path("eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    args = parser.parse_args()

    service = LoanTermsService(args.data_dir)
    service.prepare()
    results = []
    for line in args.eval_file.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        question = item["messages"][1]["content"]
        expected = item["messages"][2]["content"]
        source_id = source_id_from_expected(expected, service)
        actual = service.ask(question, source_id)
        results.append(
            {
                "question": question,
                "source_id": source_id,
                "expected": expected,
                "actual": actual.answer,
                "status": actual.status,
                "citations": [f"{chunk.source.file}, p.{chunk.page}" for chunk in actual.citations],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} cases to {args.output}. Review every answer and citation before launch.")


if __name__ == "__main__":
    main()

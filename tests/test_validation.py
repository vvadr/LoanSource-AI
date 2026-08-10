from pathlib import Path

from loan_terms_assistant.sources import SourceRegistry
from validate_data import ambiguous_questions, validate_records


ROOT = Path(__file__).resolve().parents[1]


def test_existing_data_has_valid_structure_and_unique_questions() -> None:
    registry = SourceRegistry(ROOT / "data")
    train = ROOT / "train.jsonl"
    evaluation = ROOT / "eval.jsonl"
    assert validate_records(train, registry, check_pdf_pages=False) == []
    assert validate_records(evaluation, registry, check_pdf_pages=False) == []
    assert ambiguous_questions([train, evaluation]) == []

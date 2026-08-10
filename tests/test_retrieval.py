from loan_terms_assistant.retrieval import split_page


def test_split_page_keeps_short_text_together() -> None:
    assert split_page("A short loan clause.") == ["A short loan clause."]


def test_split_page_preserves_all_text() -> None:
    text = "Clause text. " * 300
    chunks = split_page(text, size=100, overlap=25)
    assert len(chunks) > 1
    assert chunks[0].startswith("Clause text.")
    assert chunks[-1].endswith("Clause text.")

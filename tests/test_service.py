from pathlib import Path

from loan_terms_assistant.service import LoanTermsService


ROOT = Path(__file__).resolve().parents[1]


class FakeGenerator:
    def answer(self, question: str, context: str) -> str:
        assert "[SOURCE:" in context
        # A model-generated citation must never be displayed as a trusted citation.
        return "Supported by the selected terms. (invented.pdf, p.999)"


def test_service_filters_sources_and_only_renders_retrieved_citations() -> None:
    service = LoanTermsService(ROOT / "data", generator=FakeGenerator())
    service.prepare()
    response = service.ask(
        "Can the bank demand payment from a guarantor before acting against the borrower?",
        "south_indian_bank",
    )
    rendered = service.render_markdown(response)
    assert response.status == "answered"
    assert response.citations
    assert all(chunk.source.id == "south_indian_bank" for chunk in response.citations)
    assert "invented.pdf" not in rendered
    assert "South Indian Bank Loan Terms (India), p. 4" in rendered


def test_service_returns_not_stated_when_no_supported_terms_match() -> None:
    service = LoanTermsService(ROOT / "data", generator=FakeGenerator())
    service.prepare()
    response = service.ask("What is the CEO's name?", "cimb")
    assert response.status == "not_stated"
    assert response.answer == "Not stated in the terms."

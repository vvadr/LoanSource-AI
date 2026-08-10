"""Public-preview UI. Run in Colab with `GRADIO_SHARE=1 python app.py`."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from loan_terms_assistant.model import EvidenceGenerator
from loan_terms_assistant.service import LoanTermsService


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def build_demo() -> gr.Blocks:
    local_preview = os.getenv("LOCAL_RETRIEVAL_ONLY", "").lower() in {"1", "true", "yes"}
    service = LoanTermsService(DATA_DIR, generator=EvidenceGenerator() if local_preview else None)
    service.prepare()
    choices = [(document.label, document.id) for document in service.registry.documents]

    def respond(message: str, _history: list[dict], source_id: str) -> str:
        response = service.ask(message, source_id)
        return service.render_markdown(response)

    with gr.Blocks(
        title="Public Loan Terms Assistant",
        analytics_enabled=False,
        delete_cache=(3600, 3600),
    ) as demo:
        gr.Markdown(
            "# Public Loan Terms Assistant\n"
            "Choose a document, then ask about its published loan terms. Answers cite the "
            "source pages used. **Do not enter account numbers, identification, or other "
            "personal information.**"
        )
        gr.Markdown(
            "> Information only — not a bank, legal, or financial adviser. The original "
            "document controls and may have changed since this educational preview was made."
        )
        if local_preview:
            gr.Markdown(
                "> **Local retrieval-only preview:** this CPU mode quotes retrieved source text and does not load "
                "the QLoRA model. Use the Colab deployment for the tuned-model demo."
            )
        document = gr.Dropdown(
            choices=choices,
            value=choices[0][1],
            label="Loan document",
            info="A document is required because similar questions have different answers at different banks.",
        )
        gr.ChatInterface(
            fn=respond,
            additional_inputs=[document],
            type="messages",
            examples=[
                ["How is interest calculated?", "cibc"],
                ["Kredit bo‘yicha ta’minot sifatida nima taqdim etishim kerak?", "nbu"],
                ["Can the bank demand payment from a guarantor?", "south_indian_bank"],
            ],
            cache_examples=False,
            description=(
                "The assistant refuses advice and answers outside the chosen document. "
                "If the selected terms do not support an answer, it says: “Not stated in the terms.”"
            ),
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=12)
    demo.launch(
        server_name="0.0.0.0",
        share=os.getenv("GRADIO_SHARE", "").lower() in {"1", "true", "yes"},
        allowed_paths=[str(DATA_DIR.resolve())],
        show_error=False,
    )

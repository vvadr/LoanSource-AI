# Public Loan Terms Assistant

A source-bounded educational assistant for five supplied public loan-term PDFs. It is deliberately **not** a general banking chatbot: users select one document before asking a question, answers link to retrieved source pages, and the app refuses personal financial/legal advice.

## What is included

- QLoRA training for `Qwen/Qwen2.5-1.5B-Instruct` on a free Colab T4.
- A local hybrid retrieval path: public PDF pages → source-filtered TF-IDF retrieval → tuned model → fixed retrieved citations.
- Data validation for JSONL structure, allowed source files, page references, and conflicting duplicate questions.
- A Gradio public-preview UI with no log persistence or document uploads.
- A reproducible held-out evaluation report and a deployment runbook.

## Important limits

- This is information extracted from selected public terms, not banking, legal, or financial advice.
- Never enter personal, account, identification, or payment data.
- The supplied corpus covers only the five documents in `data/source_manifest.json`; source terms may be outdated.
- A free Colab share link is a temporary public preview, not durable production hosting. See [deployment instructions](docs/deployment.md).

## Local checks

Create a Python environment, install dependencies, and run the quality gate:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python validate_data.py
PYTHONPATH=src pytest -q
```

`validate_data.py` checks each factual training/evaluation citation against the actual PDF page count. It cannot prove that a paraphrase is semantically faithful; a reviewer must approve every source-grounded response before public release.

## Run a local preview

This computer does not need a GPU for the retrieval-only preview. It displays the selected source wording and verified PDF citations, but it intentionally does not load the QLoRA model:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
LOCAL_RETRIEVAL_ONLY=1 PYTHONPATH=src python app.py
```

Open the local address printed by Gradio, normally `http://127.0.0.1:7860`. Do not set `GRADIO_SHARE` for this mode; use the Colab flow for the public tuned-model preview.

## Train, evaluate, preview

Run these commands in a CUDA-enabled Google Colab T4 runtime:

```bash
PYTHONPATH=src python train.py --output-dir artifacts/adapter
PYTHONPATH=src python evaluate.py --output artifacts/evaluation.json
GRADIO_SHARE=1 PYTHONPATH=src python app.py
```

Review `artifacts/evaluation.json` and test the public URL in an incognito browser before sharing it. The app must remain running for the public preview to work.

## Repository publishing

This workspace is not currently a Git repository. Before publishing, create a repository, add the tracked source files, and keep `.gitignore` intact. Do not commit generated adapters, model caches, Google Drive files, API tokens, or `.env` files. Complete [provenance and release approvals](docs/PROVENANCE.md) before making the repository or demo public.

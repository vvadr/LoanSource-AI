# Deployment runbook

## Free public preview: Google Colab + Gradio

This is the selected launch path. It gives everyone a browser URL while the Colab runtime is active; it is not a permanent production service.

1. Create a GitHub repository for this project. Add all source files except ignored artifacts. Do not make it public until the provenance checklist is complete.
2. In Google Colab, choose **Runtime → Change runtime type → T4 GPU**.
3. In a new Colab notebook, replace the placeholder below with the repository URL and run:

   ```bash
   !git clone https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git
   %cd YOUR-REPOSITORY
   !pip install -r requirements.txt
   !PYTHONPATH=src python validate_data.py
   !PYTHONPATH=src python train.py --output-dir artifacts/adapter
   !PYTHONPATH=src python evaluate.py --output artifacts/evaluation.json
   ```

4. Download and review `artifacts/evaluation.json`. Verify answerable, unsupported, advice, off-topic, English, Uzbek, and bank-selection cases. Test each displayed citation opens the intended public PDF page.
5. Start the preview:

   ```bash
   !GRADIO_SHARE=1 PYTHONPATH=src python app.py
   ```

6. Copy the `https://…gradio.live` address printed by Gradio. Open it in an incognito browser, select each document, verify the disclaimer, and ask the release test cases.
7. Share the URL only after the release checklist is signed off. Keep the Colab tab/runtime running; monitor the queue and stop the demo if it returns unsupported facts or becomes unavailable.

Gradio share links are tunnels to the active runtime, not independent hosting, and their official server applies a 72-hour timeout. [Gradio share-link documentation](https://gradio.app/guides/understanding-gradio-share-links)

## Durable public deployment: required upgrade path

For a permanent URL, deploy the same app to a managed GPU service. A public Hugging Face Space is the lowest-operational-overhead option:

1. Create a public Space with the Gradio SDK and a small GPU.
2. Push the application, approved PDFs, manifest, source code, `requirements.txt`, and adapter artifact; keep only public documents in the repo.
3. Set `MODEL_ID` and `ADAPTER_PATH` as non-secret variables. Store only credentials in Space secrets; never hard-code them.
4. Configure a custom domain, uptime/cold-start expectations, a health check, retention policy, and alerting before announcing a durable URL.
5. Re-run the full release checklist after every model, data, dependency, or source-document change.

Hugging Face says public Spaces are accessible and clonable by everyone; current compute Spaces have account/hardware requirements, so this path needs a funding decision. [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)

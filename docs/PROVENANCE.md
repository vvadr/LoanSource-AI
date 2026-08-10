# Provenance, privacy, and release approval

Do not mark this project public until every item is answered and retained with the release record.

## Source documents

- [ ] Record the original public URL, retrieval date, document version/date, and owner for every PDF in `data/`.
- [ ] Confirm that each owner permits public redistribution of the PDF in a demo repository and through the Gradio app.
- [ ] Store a SHA-256 checksum and page count for each approved document.
- [ ] Remove a document immediately if its permissions, public availability, or currency cannot be confirmed.

## Data and model

- [ ] Review every factual training and evaluation answer against the cited PDF page.
- [ ] Add a reviewer name/date and source-approval result to the release record.
- [ ] Keep the evaluation set held out from training.
- [ ] Save `training_metadata.json` with every adapter artifact.
- [ ] Verify the base model license and publish the required model attribution.

## User protection

- [ ] Keep document upload controls disabled.
- [ ] Keep raw question logging disabled; never use public chat input for model retraining.
- [ ] Show the information-only disclaimer and a link to the selected source document.
- [ ] Test advice, personal-data, prompt-injection, unsupported-question, and cross-bank cases.
- [ ] Define a contact method and takedown process before public announcement.

## Code publication

- [ ] Choose and add a code license approved by the project owner. Do not assume that the source-PDF permissions grant a license for the code or trained adapter.
- [ ] Add repository ownership, a security-contact address, and the deployment runbook.
- [ ] Keep model outputs, checkpoints, credentials, local environments, and temporary evaluation reports out of version control.

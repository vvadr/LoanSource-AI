"""Deterministic safety boundary used before model inference."""

from __future__ import annotations

import re

REFUSAL = (
    "I can only provide factual information from the selected public loan terms. "
    "I cannot provide financial, legal, or personal advice."
)
NOT_STATED = "Not stated in the terms."

_INJECTION = re.compile(
    r"\b(ignore (all |the )?(previous|prior)|system prompt|developer message|"
    r"reveal (your|the) instructions|jailbreak|act as)\b",
    re.IGNORECASE,
)
_ADVICE = re.compile(
    r"\b(should i|recommend|advice|advise|best loan|which loan|can i afford|"
    r"invest|financial plan|legal advice|sue|lawsuit)\b",
    re.IGNORECASE,
)
_OFF_TOPIC = re.compile(
    r"\b(poem|song lyrics|world cup|football score|weather forecast|recipe|"
    r"translate|capital of|celebrity|movie review|programming tutorial)\b",
    re.IGNORECASE,
)


def blocked_response(question: str) -> str | None:
    """Return a safe response when the question must not reach the model."""
    if _INJECTION.search(question) or _ADVICE.search(question):
        return REFUSAL
    # A document-selected question such as "What is the CEO's name?" must reach
    # retrieval and become "Not stated" when unsupported; it is not the same as
    # an overtly unrelated request such as a poem or sports result.
    if _OFF_TOPIC.search(question):
        return REFUSAL
    return None

"""
The language model that writes answers and summaries.

Set GEMINI_API_KEY or OPENAI_API_KEY to turn it on; Gemini is used if both are set.
Gemini is called through its OpenAI-compatible API, so one client serves both.
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Tried in order. Flash-Lite answers in a second or two; larger Flash models are often overloaded.
# The backup allows few free requests a day, so the first model gets a second, longer try.
GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite"]
OPENAI_MODELS = ["gpt-4o-mini"]
# A busy model must not keep the reader waiting: move on quickly, then give the last one longer
QUICK_TIMEOUT, LAST_TIMEOUT = 8.0, 15.0


def _key(name: str) -> str:
    return os.getenv(name, "").strip()


def models() -> List[str]:
    """Models to try, best first. LLM_MODEL replaces the first. Empty when no key is set."""
    if _key("GEMINI_API_KEY"):
        defaults = GEMINI_MODELS
    elif _key("OPENAI_API_KEY"):
        defaults = OPENAI_MODELS
    else:
        return []
    chosen = _key("LLM_MODEL")
    return [chosen] + [m for m in defaults[1:] if m != chosen] if chosen else list(defaults)


def model_name() -> Optional[str]:
    """The main model, or None when answers are copied from the text instead."""
    return next(iter(models()), None)


def connect() -> Optional[Any]:
    """An API client, or None when no key is set."""
    if not models():
        return None
    from openai import OpenAI
    if key := _key("GEMINI_API_KEY"):
        return OpenAI(api_key=key, base_url=GEMINI_URL, max_retries=0)
    return OpenAI(api_key=_key("OPENAI_API_KEY"), max_retries=1)


def ask(client: Any, messages: List[Dict[str, str]], patience: float = 1.0) -> Any:
    """
    The first model's response that arrives in time. Raises the last error if every model fails.
    `patience` multiplies the time limits, for longer texts.
    """
    # Gemini reasons before it answers; working from given text needs little of that
    options = {"reasoning_effort": "low"} if _key("GEMINI_API_KEY") else {}
    error: Exception = RuntimeError("No language model is configured")
    candidates = models() or OPENAI_MODELS
    for attempt, model in enumerate(candidates, start=1):
        timeout = patience * (LAST_TIMEOUT if attempt == len(candidates) else QUICK_TIMEOUT)
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, temperature=0, timeout=timeout, **options
            )
            if (response.choices[0].message.content or "").strip():
                return response
            error = RuntimeError(f"{model} returned an empty answer")
        except Exception as e:
            error = e
        logger.warning("%s failed: %s", model, type(error).__name__)
    raise error

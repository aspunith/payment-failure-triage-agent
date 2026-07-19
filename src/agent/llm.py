"""
LLM client wrapper with structured-output enforcement.

Provider-agnostic by design: set LLM_PROVIDER to 'openai' or 'anthropic'.
Structured output is enforced by parsing + Pydantic validation with a bounded
repair loop, so the agent never propagates malformed model output downstream.
"""

from __future__ import annotations

import json
import os
import re
from typing import Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
MAX_REPAIR_ATTEMPTS = 2


def _extract_json(text: str) -> str:
    """Pull a JSON object out of a model response.

    Three fallbacks, in order: fenced ```json block, fenced plain block, first
    balanced brace span. This mirrors the extraction strategy that survives
    real production model drift.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return brace.group(0)

    return text.strip()


def _raw_completion(prompt: str) -> str:
    """Single provider call returning raw text."""
    if PROVIDER == "anthropic":
        from anthropic import Anthropic

        client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        resp = client.messages.create(
            model=os.getenv("LLM_MODEL", "claude-sonnet-4-5"),
            max_tokens=800,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")

    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You respond with valid JSON only. No prose, no markdown fences.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content


def call_structured(prompt: str, schema: Type[T]) -> T:
    """Call the LLM and return a validated instance of `schema`.

    Retries with an explicit repair instruction if validation fails. Raises
    after MAX_REPAIR_ATTEMPTS so the caller's fallback path takes over —
    the agent degrades gracefully rather than crashing.
    """
    last_error: Exception | None = None
    current_prompt = prompt

    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        try:
            raw = _raw_completion(current_prompt)
            payload = json.loads(_extract_json(raw))
            return schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            if attempt < MAX_REPAIR_ATTEMPTS:
                current_prompt = (
                    f"{prompt}\n\nYour previous response was invalid: {e}\n"
                    f"Return ONLY valid JSON matching the required fields."
                )

    raise RuntimeError(f"structured output failed after repairs: {last_error}")

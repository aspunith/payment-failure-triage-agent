"""
Thin LLM wrapper that returns validated Pydantic objects instead of raw text.

Switch providers with LLM_PROVIDER (openai / anthropic). Output goes through
JSON parsing + schema validation with a couple of repair attempts, so a
malformed response gets one or two chances to fix itself before the caller
has to deal with it.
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

    Tries a fenced ```json block first, then any fenced block, then just the
    first {...} span in the text. Models don't always follow the "JSON only"
    instruction, so this has to be a little forgiving.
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

    On a parse/validation failure, re-prompts with the error message attached
    and tries again. After MAX_REPAIR_ATTEMPTS it gives up and raises, and the
    calling node is responsible for handling that (see graph.py, every node
    has a fallback).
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

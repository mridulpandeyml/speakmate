"""Shared Cohere client helper with structured JSON generation."""

import json
import re
from typing import Type, TypeVar

import cohere
from cohere.core.api_error import ApiError
from pydantic import BaseModel, ValidationError

from backend.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMConfigError(RuntimeError):
    """Raised when COHERE_API_KEY is missing or still a placeholder."""


class LLMServiceError(RuntimeError):
    """Raised when a Cohere API call fails or returns unparseable output."""


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def generate_structured_response(
    *,
    system_prompt: str,
    user_prompt: str,
    response_schema: Type[T],
    temperature: float = 0.7,
    settings: Settings | None = None,
) -> T:
    """Call Cohere Chat API and parse the response into the provided Pydantic schema."""
    cfg = settings or get_settings()
    if not cfg.has_valid_cohere_key:
        raise LLMConfigError(
            "COHERE_API_KEY is not configured. Add a valid key to your .env file."
        )

    client = cohere.Client(cfg.cohere_api_key)
    schema_dict = response_schema.model_json_schema()
    prompt_with_schema = (
        f"{user_prompt}\n\n"
        "Respond strictly with valid JSON matching this JSON schema "
        f"(no extra commentary or markdown):\n{json.dumps(schema_dict)}"
    )

    try:
        response = client.chat(
            model=cfg.cohere_model,
            preamble=system_prompt,
            message=prompt_with_schema,
            temperature=temperature,
            response_format={"type": "json_object", "schema": schema_dict},
        )
    except ApiError as exc:
        raise LLMServiceError(f"Cohere API error: {exc.body or str(exc)}") from exc
    except Exception as exc:
        raise LLMServiceError(f"Unexpected error calling Cohere API: {exc}") from exc

    raw_text = _strip_json_fences(getattr(response, "text", "") or "")
    if not raw_text:
        raise LLMServiceError("Cohere returned an empty response.")

    try:
        return response_schema.model_validate_json(raw_text)
    except ValidationError as exc:
        raise LLMServiceError(f"Cohere returned invalid JSON structure: {exc}") from exc

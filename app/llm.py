"""The only place that talks to Gemini. Everything else depends on the small LLM protocol."""

import json
import math
from typing import Literal, Protocol

from google import genai
from google.genai import errors, types

EMBED_DIM = 768
EMBED_BATCH = 100
TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}


class LLMBusy(Exception):
    """Rate limit or quota exhausted: tell the user to try again shortly."""


class LLMError(Exception):
    """Any other model failure."""


class LLM(Protocol):
    def embed(self, texts: list[str], task: Literal["document", "query"]) -> list[list[float]]: ...

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> dict: ...


def _normalise(v: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _translate(e: errors.APIError) -> Exception:
    if getattr(e, "code", None) in (429, 503):  # quota or "high demand": try again later
        return LLMBusy(str(e))
    return LLMError(str(e))


class GeminiLLM:
    def __init__(self, api_key: str, embed_model: str, client=None):
        self.client = client or genai.Client(api_key=api_key)
        self.embed_model = embed_model

    def embed(self, texts: list[str], task: Literal["document", "query"]) -> list[list[float]]:
        config = types.EmbedContentConfig(task_type=TASK_TYPES[task], output_dimensionality=EMBED_DIM)
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            try:
                result = self.client.models.embed_content(model=self.embed_model, contents=texts[i:i + EMBED_BATCH], config=config)
            except errors.APIError as e:
                raise _translate(e) from e
            out.extend(_normalise(list(emb.values)) for emb in result.embeddings)
        return out

    def generate_json(self, model: str, system: str, user: str, schema: dict) -> dict:
        config = types.GenerateContentConfig(
            system_instruction=system, response_mime_type="application/json", response_schema=schema, temperature=0.2,
        )
        try:
            response = self.client.models.generate_content(model=model, contents=user, config=config)
        except errors.APIError as e:
            raise _translate(e) from e
        try:
            return json.loads(response.text)
        except (TypeError, json.JSONDecodeError) as e:
            raise LLMError("Model did not return valid JSON") from e

import os
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Small OpenAI wrapper with a no-key fallback for local demonstrations."""

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("OPENAI_MODEL", "gpt-5-mini")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def complete_structured(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T:
        if not self.enabled:
            raise RuntimeError("OPENAI_API_KEY is not set")

        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        response = client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            text_format=schema,
        )
        if response.output_parsed is None:
            raise ValueError("OpenAI response did not match the requested Pydantic schema")
        return response.output_parsed

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        if not self.enabled:
            raise RuntimeError("OPENAI_API_KEY is not set")

        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        response = client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.output_text

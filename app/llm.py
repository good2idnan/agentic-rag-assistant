"""Thin client over any OpenAI-compatible chat-completions endpoint.

Works with OpenAI, Groq, OpenRouter, Together, and local Ollama
(which exposes an OpenAI-compatible API at /v1) — switch providers
by changing environment variables only.
"""

from openai import OpenAI

from app import config


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        self.model = model or config.LLM_MODEL
        self._client = OpenAI(
            base_url=base_url or config.LLM_BASE_URL,
            api_key=api_key or config.LLM_API_KEY,
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        """One chat-completion turn. Returns the raw message object."""
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": config.LLM_TEMPERATURE,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message

"""The only path to the API proxy: send conversations, return text, track cost.

Basic version: requests run one after another. Caching is done by the course
helper ``execute_chat_completions_request``, which always caches.
"""

from dataclasses import dataclass
from typing import Any

from aidm_semantic_query.llm.pricing import cost_for_chat_completion
from aidm_semantic_query.types import Config
from aidm_semantic_query.utils.how_to_use_api_proxy import (
    execute_chat_completions_request,
)

#: One chat message, for example {"role": "user", "content": "Say hi"}.
Message = dict[str, Any]


@dataclass
class LLMStats:
    """Usage summed over all calls since the last ``reset_stats()``."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class LLMClient:
    """Sends chat requests for one model configuration and records their cost."""

    def __init__(self, config: Config) -> None:
        if not config.cache:
            # The course helper has no switch to skip its cache; fail loudly
            # instead of silently caching anyway.
            raise NotImplementedError("cache: false is not supported yet")

        # The proxy expects the model name as a string, not the Model enum.
        self.model: str = config.model.value
        self.temperature: float = config.temperature
        self.max_completion_tokens: int = config.max_tokens
        self.stats: LLMStats = LLMStats()

    def complete(self, messages: list[Message]) -> str:
        """Send one conversation and return the model's answer text."""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
        }
        response: dict[str, Any] = execute_chat_completions_request(request)

        usage: dict[str, Any] = response["usage"]
        self.stats.calls += 1
        self.stats.prompt_tokens += usage["prompt_tokens"]
        self.stats.completion_tokens += usage["completion_tokens"]
        # A cached response still carries its usage, so a rerun reports the
        # same cost as the first run (reproducible benchmark numbers).
        self.stats.cost_usd += cost_for_chat_completion(response)

        # content can be None, e.g. when the token budget runs out first.
        content: str | None = response["choices"][0]["message"]["content"]

        if content is None:
            return ""

        return content

    def complete_many(self, conversations: list[list[Message]]) -> list[str]:
        """Answer each conversation in order; the result has the same length."""
        # Sequential on purpose: later, only this loop changes to run up to
        # 20 requests in parallel (the proxy's limit).
        return [self.complete(messages) for messages in conversations]

    def reset_stats(self) -> None:
        """Start counting from zero, e.g. before each benchmark query."""
        self.stats = LLMStats()

    def __repr__(self) -> str:
        return f"LLMClient(model={self.model})"

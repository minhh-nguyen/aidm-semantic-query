"""The only path to the API proxy: send conversations, return text, track cost.

Basic version: requests run one after another. Caching is done by the course
helper ``execute_chat_completions_request``, which always caches.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any

from aidm_semantic_query.llm.pricing import cost_for_chat_completion
from aidm_semantic_query.llm.type import EFFORT
from aidm_semantic_query.types import Config
from aidm_semantic_query.utils.how_to_use_api_proxy import (
    execute_chat_completions_request,
)

logger: logging.Logger = logging.getLogger(__name__)
#: One chat message, for example {"role": "user", "content": "Say hi"}.
Message = dict[str, Any]

import hashlib
import json

#: One lock per distinct request, so two threads never run the same request at once.
_request_locks: dict[str, threading.Lock] = {}
#: Protects ``_request_locks`` itself while a new lock is being added.
_registry_lock: threading.Lock = threading.Lock()


def request_lock(request: dict[str, Any]) -> threading.Lock:
    """Return the lock shared by every thread that sends this exact request."""
    key: str = hashlib.sha256(json.dumps(request).encode("utf-8")).hexdigest()
    with _registry_lock:
        if key not in _request_locks:
            _request_locks[key] = threading.Lock()
        return _request_locks[key]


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
        # SemFilter calls complete() from several threads; stats must not race.
        self._stats_lock: threading.Lock = threading.Lock()
        self.debug: bool = config.debug

    def complete(self, messages: list[Message]) -> str:
        """Send one conversation and return the model's answer text."""
        reasoning_effort: str = self._reasoning_effort(messages)
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": reasoning_effort,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_completion_tokens,
        }
        logger.debug("LLMClient.complete: request=%s", request)
        with request_lock(request):
            response: dict[str, Any] = execute_chat_completions_request(request)

        usage: dict[str, Any] = response["usage"]
        # A cached response still carries its usage, so a rerun reports the
        # same cost as the first run (reproducible benchmark numbers).
        cost: float = cost_for_chat_completion(response)
        with self._stats_lock:
            self.stats.calls += 1
            self.stats.prompt_tokens += usage["prompt_tokens"]
            self.stats.completion_tokens += usage["completion_tokens"]
            self.stats.cost_usd += cost
            if self.debug:
                logger.debug(
                    "LLMClient.complete: calls=%d prompt_tokens=%d completion_tokens=%d cost_usd=%.6f",
                    self.stats.calls,
                    self.stats.prompt_tokens,
                    self.stats.completion_tokens,
                    self.stats.cost_usd,
                )

        # content can be None, e.g. when the token budget runs out first.
        content: str | None = response["choices"][0]["message"]["content"]

        if content is None:
            return ""

        return content

    def reset_stats(self) -> None:
        """Start counting from zero, e.g. before each benchmark query."""
        with self._stats_lock:
            self.stats = LLMStats()

    def _reasoning_effort(self, messages: list[Message]) -> str:
        """Compute effort from the number of text characters; images are not counted."""
        total_characters: int = 0
        for message in messages:
            content: str | list[dict[str, Any]] = message["content"]
            if isinstance(content, str):
                total_characters += len(content)
            else:
                total_characters += sum(len(part.get("text", "")) for part in content)
        if total_characters < 100:
            return EFFORT.NONE.value
        elif total_characters < 1000:
            return EFFORT.LOW.value
        else:
            return EFFORT.MEDIUM.value

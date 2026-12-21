"""Fake LLM client for tests: no network, no cost, fixed answer."""

import threading

from aidm_semantic_query.llm.client import LLMClient, LLMStats, Message


class FakeClient(LLMClient):
    """Stand-in for ``LLMClient`` that always returns the same answer.

    It never calls the API proxy, so tests spend no budget and need no VPN.
    """

    def __init__(self, answer: str = "True") -> None:
        # Skip LLMClient.__init__: it needs a Config and sets up the real client.
        self.answer: str = answer
        self.model: str = "fake"
        self.temperature: float = 0.0
        self.max_completion_tokens: int = 0
        self.stats: LLMStats = LLMStats()
        self._stats_lock: threading.Lock = threading.Lock()
        self.debug: bool = False
        #: Every request received, so tests can check what was sent to the model.
        self.requests: list[list[Message]] = []

    def complete(self, messages: list[Message]) -> str:
        """Record the request and return the fixed answer."""
        with self._stats_lock:
            self.requests.append(messages)
            self.stats.calls += 1
        return self.answer

    def reset_stats(self) -> None:
        """Start counting from zero, like ``LLMClient.reset_stats``."""
        self.stats = LLMStats()

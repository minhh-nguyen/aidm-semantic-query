"""the ONLY path to the proxy: cache, retry, thread pool <=20"""

import time
from dataclasses import dataclass
from typing import Any

from aidm_semantic_query.types import LMOutput
from aidm_semantic_query.utils.how_to_use_api_proxy import execute_and_cache_request

DEFAULT_MAX_TOKENS = 512
DEFAULT_REASONING_MAX_TOKENS = 8192
URL = "http://runner-aidm.dm.informatik.tu-darmstadt.de:8080/chat_completions"


class LLMClient:
    def __init__(
        self,
        model: str = "gpt-6-luna",
        temperature: float = 0.0,
        max_ctx_len: int = 6400,
        max_tokens: int | None = None,
        cache_enable: bool = False,
        **kwargs: Any,
    ):
        self.model = model
        self.temperature = temperature
        self.max_ctx_len = max_ctx_len
        if max_tokens is None:
            max_tokens = DEFAULT_MAX_TOKENS

        self.cache_enable = cache_enable
        self.max_tokens = max_tokens

    def __call__(
        self,
        messages: list[list[Any]],
    ) -> LMOutput:
        # Build a prompt from the messages
        prompt: str = self._build_prompt(messages)
        # outputs = LMOutput(outputs=[prompt])

        # call the  execute_chat_completions_request() from `how_to_use_api_proxy.py`
        contents = []
        for message in messages:
            contents.append({"content": prompt})

        request: dict = {"role": "user", "content": contents}

        # record the cost, latency
        start = time.perf_counter()
        raw_response: dict = execute_and_cache_request(request=request, url=URL)
        elapsed_seconds = time.perf_counter() - start

        # the parse the response["choices"][0]["message"]["content"]
        response = raw_response["choices"][0]["message"]["content"]

        prompt_tokens = raw_response["usage"]["prompt_tokens"]
        total_token = raw_response["usage"]["total_tokens"]

        # use the config.get_aidm_user()

        return LMOutput(response)

    def _build_prompt(self, messages: list[list[Any]]) -> str:
        system_instruction = (
            "You are an expert semantic query processing engine. "
            "Given a predicate and a set of records, determine for each record "
            "whether the predicate is true."
        )
        user_content = "\n".join(
            f"{m.get('role')}: {m.get('content', '')}" for m in messages
        )
        return f"{system_instruction}\n{user_content}"

    def filter(self, predicate: str, rows: list[Any]) -> list[bool]:
        """Evaluate each row against a semantic predicate.

        Uses the LLM to determine whether each row satisfies the predicate.
        Returns a list of booleans (one per row) indicating pass/fail.
        """
        if not rows:
            return []
        prompt = f"Predicate: {predicate}\nRows:\n"
        for i, row in enumerate(rows):
            prompt += f"{i}: {row}\n"
        prompt += "For each row, output True or False indicating whether the predicate is true for that row."

        outputs = LMOutput(outputs=[prompt])
        verdicts = self._parse_booleans(outputs.outputs)
        return verdicts

    def _parse_booleans(self, outputs: list[str]) -> list[bool]:
        """Parse boolean values from LLM output strings."""
        results = []
        for output in outputs:
            if "True" in output:
                results.append(True)
            elif "False" in output:
                results.append(False)
            else:
                results.append(False)
        return results

    def send_request(self):
        print("LLClient starts sending a promp !")

    def __repr__(self):
        return f"LLMClient(model={self.model})"

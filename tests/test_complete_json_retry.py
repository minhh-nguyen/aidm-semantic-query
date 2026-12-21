"""complete_json retries by appending the bad answer and a format correction.

These tests check the mechanism itself: what each retry sends, that a good
answer on a later attempt is returned, and that the request sequence is
identical on a rerun (which is what makes the disk cache replay the same answers).
"""

import hashlib
import json

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.sem_ops.common import MAX_RETRIES, complete_json
from tests.client.fake_client import FakeClient

MESSAGES: list[Message] = [{"role": "user", "content": "Name the animal. Answer as JSON."}]
KEYS: list[str] = ["animal"]


class ScriptedClient(FakeClient):
    """Returns the scripted answers in order; the last one repeats forever."""

    def __init__(self, answers: list[str]) -> None:
        super().__init__()
        self.answers: list[str] = answers

    def complete(self, messages: list[Message]) -> str:
        index: int = min(len(self.requests), len(self.answers) - 1)
        # complete_json keeps appending to the same list, so record a copy of each request.
        super().complete(list(messages))
        return self.answers[index]


def request_key(messages: list[Message]) -> str:
    """Same key the disk cache uses: SHA-256 of the request JSON."""
    return hashlib.sha256(json.dumps(messages).encode("utf-8")).hexdigest()


def test_good_answer_on_first_try_sends_one_request() -> None:
    client: ScriptedClient = ScriptedClient(['{"animal": "zebra"}'])

    assert complete_json(client, MESSAGES, KEYS) == {"animal": "zebra"}
    assert client.stats.calls == 1


def test_retry_appends_bad_answer_and_format_correction() -> None:
    client: ScriptedClient = ScriptedClient(["not json", '{"animal": "zebra"}'])

    complete_json(client, MESSAGES, KEYS)

    first, second = client.requests
    assert first == MESSAGES
    # The retry is a longer conversation: the original prompt, the bad answer, the correction.
    assert second[: len(MESSAGES)] == MESSAGES
    assert second[len(MESSAGES)] == {"role": "assistant", "content": "not json"}
    assert second[len(MESSAGES) + 1] == {
        "role": "user",
        "content": f"Return only a JSON object with the keys {KEYS}.",
    }
    assert len(second) == len(MESSAGES) + 2


def test_good_answer_on_retry_is_returned() -> None:
    # Fails twice, then succeeds on the third attempt.
    client: ScriptedClient = ScriptedClient(["oops", "still oops", '{"animal": "lion"}'])

    assert complete_json(client, MESSAGES, KEYS) == {"animal": "lion"}
    assert client.stats.calls == 3


def test_each_retry_request_has_a_new_cache_key() -> None:
    client: ScriptedClient = ScriptedClient(["bad", "bad", '{"animal": "lion"}'])

    complete_json(client, MESSAGES, KEYS)

    keys: list[str] = [request_key(messages) for messages in client.requests]
    assert len(set(keys)) == len(keys), "every retry must be a distinct cache entry"


def test_all_failures_return_none_after_max_retries() -> None:
    client: ScriptedClient = ScriptedClient(["bad"])

    assert complete_json(client, MESSAGES, KEYS) == {"animal": None}
    assert client.stats.calls == 1 + MAX_RETRIES
    # The last request has MAX_RETRIES rounds of bad answer plus correction appended.
    assert len(client.requests[-1]) == len(MESSAGES) + 2 * MAX_RETRIES


def test_rerun_sends_the_same_request_sequence() -> None:
    # A rerun must produce byte-identical requests, so the cache can replay the same answers.
    first_run: ScriptedClient = ScriptedClient(["bad", '{"animal": "zebra"}'])
    second_run: ScriptedClient = ScriptedClient(["bad", '{"animal": "zebra"}'])

    complete_json(first_run, MESSAGES, KEYS)
    complete_json(second_run, MESSAGES, KEYS)

    assert [request_key(m) for m in first_run.requests] == [
        request_key(m) for m in second_run.requests
    ]

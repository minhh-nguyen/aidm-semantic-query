"""Tests for the semantic Join node, all with fake clients: no network, no cost."""

from collections.abc import Iterator

from aidm_semantic_query.llm.client import Message
from aidm_semantic_query.plan.node import Join, Row
from tests.client.fake_client import FakeClient

INSTRUCTION: str = "Which racetrack is this? {logo}"


class CountingNode:
    """Node that yields fixed rows and counts how many times it is iterated."""

    def __init__(self, rows: list[Row]) -> None:
        self.rows: list[Row] = rows
        self.times_iterated: int = 0

    def __iter__(self) -> Iterator[Row]:
        self.times_iterated += 1
        yield from self.rows


class ScriptedClient(FakeClient):
    """Fake client that returns the given labels one after another, as JSON."""

    def __init__(self, labels: list[str]) -> None:
        super().__init__()
        self.scripted_labels: list[str] = list(labels)

    def complete(self, messages: list[Message]) -> str:
        super().complete(messages)  # still records the request and counts the call
        return f'{{"label": "{self.scripted_labels.pop(0)}"}}'


def make_join(
    logos: list[Row], tracks: list[Row], client: FakeClient
) -> Join:
    """Plain lists are valid nodes: a node is anything that yields rows."""
    return Join(
        instruction=INSTRUCTION,
        classified_child=logos,
        label_child=tracks,
        label_column="Track",
        client=client,
    )


def test_each_image_is_joined_with_the_rows_of_its_label() -> None:
    logos: list[Row] = [{"logo": "a"}, {"logo": "b"}]
    tracks: list[Row] = [{"ID": 1, "Track": "Belmont"}, {"ID": 2, "Track": "Saratoga"}]
    client: ScriptedClient = ScriptedClient(["Saratoga", "Belmont"])

    result: list[Row] = list(make_join(logos, tracks, client))

    assert [(row["logo"], row["ID"]) for row in result] == [("a", 2), ("b", 1)]


def test_a_label_shared_by_several_rows_gives_one_output_row_each() -> None:
    """ap_warrior has many races on the same track; every race must come back."""
    logos: list[Row] = [{"logo": "a"}]
    tracks: list[Row] = [
        {"ID": 1, "Track": "Belmont"},
        {"ID": 2, "Track": "Belmont"},
        {"ID": 3, "Track": "Saratoga"},
    ]

    result: list[Row] = list(make_join(logos, tracks, ScriptedClient(["Belmont"])))

    assert [row["ID"] for row in result] == [1, 2]


def test_an_image_without_a_matching_label_is_dropped() -> None:
    logos: list[Row] = [{"logo": "a"}, {"logo": "b"}]
    tracks: list[Row] = [{"ID": 1, "Track": "Belmont"}]

    result: list[Row] = list(
        make_join(logos, tracks, ScriptedClient(["none", "Belmont"]))
    )

    assert [row["logo"] for row in result] == ["b"]


def test_a_label_nobody_picked_yields_nothing() -> None:
    logos: list[Row] = [{"logo": "a"}]
    tracks: list[Row] = [{"ID": 1, "Track": "Belmont"}, {"ID": 2, "Track": "Saratoga"}]

    result: list[Row] = list(make_join(logos, tracks, ScriptedClient(["Belmont"])))

    assert [row["Track"] for row in result] == ["Belmont"]


def test_one_request_per_image_not_per_pair() -> None:
    """The point of the rewrite: 3 images x 2 tracks costs 3 calls, not 6."""
    logos: list[Row] = [{"logo": "a"}, {"logo": "b"}, {"logo": "c"}]
    tracks: list[Row] = [{"ID": 1, "Track": "Belmont"}, {"ID": 2, "Track": "Saratoga"}]
    client: ScriptedClient = ScriptedClient(["Belmont", "none", "Saratoga"])

    list(make_join(logos, tracks, client))

    assert client.stats.calls == 3


def test_duplicate_labels_are_offered_to_the_model_once() -> None:
    logos: list[Row] = [{"logo": "a"}]
    tracks: list[Row] = [
        {"ID": 1, "Track": "Belmont"},
        {"ID": 2, "Track": "Belmont"},
    ]
    client: ScriptedClient = ScriptedClient(["Belmont"])

    list(make_join(logos, tracks, client))

    assert str(client.requests[0]).count('"Belmont"') == 1


def test_output_row_holds_the_columns_of_both_sides() -> None:
    logos: list[Row] = [{"logo": "a"}]
    tracks: list[Row] = [{"ID": 7, "Track": "Belmont"}]

    result: list[Row] = list(make_join(logos, tracks, ScriptedClient(["Belmont"])))

    assert result[0]["logo"] == "a"
    assert result[0]["ID"] == 7
    assert result[0]["Track"] == "Belmont"


def test_no_images_gives_no_rows_and_no_requests() -> None:
    tracks: list[Row] = [{"ID": 1, "Track": "Belmont"}]
    client: FakeClient = FakeClient()

    result: list[Row] = list(make_join([], tracks, client))

    assert result == []
    assert client.stats.calls == 0


def test_no_labels_gives_no_rows_and_no_requests() -> None:
    logos: list[Row] = [{"logo": "a"}]
    client: FakeClient = FakeClient()

    result: list[Row] = list(make_join(logos, [], client))

    assert result == []
    assert client.stats.calls == 0


def test_each_child_is_iterated_only_once() -> None:
    """A child that is a SemFilter would call the LLM again on every extra pass."""
    logos: CountingNode = CountingNode([{"logo": "a"}, {"logo": "b"}])
    tracks: CountingNode = CountingNode([{"ID": 1, "Track": "Belmont"}])
    join: Join = Join(
        instruction=INSTRUCTION,
        classified_child=logos,
        label_child=tracks,
        label_column="Track",
        client=ScriptedClient(["Belmont", "Belmont"]),
    )

    list(join)

    assert logos.times_iterated == 1
    assert tracks.times_iterated == 1

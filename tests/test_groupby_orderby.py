"""GroupBy and OrderBy are purely relational, so they are tested without any model."""

from aidm_semantic_query.plan.node import GroupBy, Limit, OrderBy, Row

sighting_rows: list[Row] = [
    {"City": "Berlin", "StationID": 1},
    {"City": "Paris", "StationID": 7},
    {"City": "Berlin", "StationID": 1},
    {"City": "Berlin", "StationID": 2},
    {"City": "Paris", "StationID": 7},
    {"City": "Paris", "StationID": 7},
]


def test_group_by_counts_each_combination_of_group_columns() -> None:
    grouped: GroupBy = GroupBy(
        group_columns=("City", "StationID"), child=sighting_rows
    )
    assert list(grouped) == [
        {"City": "Berlin", "StationID": 1, "row_count": 2},
        {"City": "Paris", "StationID": 7, "row_count": 3},
        {"City": "Berlin", "StationID": 2, "row_count": 1},
    ]


def test_group_by_uses_the_given_row_count_column_name() -> None:
    grouped: GroupBy = GroupBy(
        group_columns=("City",), child=sighting_rows, row_count_column="zebra_count"
    )
    assert list(grouped) == [
        {"City": "Berlin", "zebra_count": 3},
        {"City": "Paris", "zebra_count": 3},
    ]


def test_group_by_of_no_rows_yields_no_groups() -> None:
    assert list(GroupBy(group_columns=("City",), child=[])) == []


def test_order_by_sorts_ascending_by_default() -> None:
    ordered: OrderBy = OrderBy(sort_column="StationID", child=sighting_rows)
    station_ids: list[int] = [row["StationID"] for row in ordered]
    assert station_ids == [1, 1, 2, 7, 7, 7]


def test_order_by_descending_keeps_input_order_for_ties() -> None:
    tied_rows: list[Row] = [
        {"City": "Berlin", "row_count": 3},
        {"City": "Hamburg", "row_count": 5},
        {"City": "Paris", "row_count": 3},
    ]
    ordered: OrderBy = OrderBy(sort_column="row_count", child=tied_rows, descending=True)
    cities: list[str] = [row["City"] for row in ordered]
    assert cities == ["Hamburg", "Berlin", "Paris"]


def test_group_order_limit_returns_the_largest_group() -> None:
    """The relational half of Animals Q10."""
    largest_station: Limit = Limit(
        num_rows=1,
        child=OrderBy(
            sort_column="row_count",
            child=GroupBy(group_columns=("City", "StationID"), child=sighting_rows),
            descending=True,
        ),
    )
    assert list(largest_station) == [{"City": "Paris", "StationID": 7, "row_count": 3}]

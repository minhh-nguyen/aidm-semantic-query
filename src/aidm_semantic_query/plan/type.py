from enum import Enum


class JoinType(Enum):
    LEFT_JOIN = "LEFT JOIN"
    RIGHT_JOIN = "RIGHT JOIN"
    INNER_JOIN = "JOIN"
    OUTER_JOIN = "OUTER JOIN"

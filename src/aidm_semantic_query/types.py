from dataclasses import dataclass
from enum import Enum
from typing import Any


@dataclass
class LMOutput:
    outputs: list[str]


@dataclass
class SemanticFilterOutput:
    raw_outputs: list[str]
    outputs: list[bool]
    explanations: list[str | None]
    stats: dict[str, Any] | None = None


class Model(Enum):
    LUNA = "gpt-6-luna"
    TERRA = "gpt-6.1-terra"
    SOL = "gpt-6.1-sol"


@dataclass
class Config:
    model: Model

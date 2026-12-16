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


@dataclass(frozen=True)
class Config:
    """Validated settings read from config.yaml; defaults apply to missing keys."""

    model: Model
    temperature: float = 0.0
    max_tokens: int = 512
    max_ctx_len: int = 8192
    cache: bool = True
    debug: bool = False

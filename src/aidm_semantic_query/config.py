"""Runtime configuration and environment handling."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import cast

import yaml

from aidm_semantic_query.types import Config, Model


def setup_logging(config: Config) -> None:
    """Set the log level for the whole program from the YAML config."""
    level: int = logging.DEBUG if config.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
CACHE_DIR = PACKAGE_DIR / "openai_cache"
DEFAULT_CONFIG_PATH: Path = PACKAGE_DIR / "config.yaml"


class MissingUserError(RuntimeError):
    """Raised when the required ``AIDM_USER`` environment variable is unset."""


def get_aidm_user() -> str:
    """Return the ``AIDM_USER`` secret key, or raise a helpful error if missing."""
    print(os.environ)
    user = os.environ.get("AIDM_USER")
    if not user:
        raise MissingUserError(
            "Set the AIDM_USER environment variable with your secret user name "
            "from Moodle (e.g. add it to .env and run with --env-file .env)."
        )
    return user


class ConfigError(ValueError):
    """Raised when the YAML config file is missing keys or has wrong values."""


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML config file and return a validated ``Config``."""
    with open(path, encoding="utf-8") as config_file:
        raw: object = yaml.safe_load(config_file)

    # An empty or comment-only file parses to None, not to {}.
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{path}: expected key-value pairs such as 'model: gpt-6-luna'"
        )

    # The dataclass fields are the only allowed keys; this catches typos
    # such as 'max_token' instead of silently using the default.
    known_keys: set[str] = {field.name for field in fields(Config)}
    unknown_keys: set[str] = set(raw) - known_keys
    if unknown_keys:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown_keys)}")

    if "model" not in raw:
        raise ConfigError(f"{path}: 'model' is required")
    try:
        model: Model = Model(raw["model"])
    except ValueError:
        allowed: list[str] = [member.value for member in Model]
        raise ConfigError(
            f"{path}: unknown model {raw['model']!r}, allowed: {allowed}"
        ) from None

    # Defaults live only in the Config dataclass; read them from there.
    defaults: Config = Config(model=model)
    return Config(
        model=model,
        temperature=_read_optional(
            path, raw, "temperature", float, defaults.temperature
        ),
        max_tokens=_read_optional(path, raw, "max_tokens", int, defaults.max_tokens),
        cache=_read_optional(path, raw, "cache", bool, defaults.cache),
        debug=_read_optional(path, raw, "debug", bool, defaults.debug),
    )


def _read_optional[T](
    path: Path, raw: Mapping[str, object], key: str, expected: type[T], default: T
) -> T:
    """Return ``raw[key]`` checked against ``expected``, or ``default`` if absent."""
    if key not in raw:
        return default
    value: object = raw[key]
    error: ConfigError = ConfigError(
        f"{path}: '{key}' must be {expected.__name__}, got {value!r} ({type(value).__name__})"
    )
    if isinstance(value, expected):
        # bool is a subclass of int, so isinstance(True, int) is True:
        # reject bools unless a bool is what we expect.
        if type(value) is bool and expected is not bool:
            raise error
        return value
    # YAML reads `0` as int; accept it where a float is expected.
    # cast() is needed because the checker cannot prove float is T here.
    if expected is float and type(value) is int:
        return cast(T, float(value))
    raise error

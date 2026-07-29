"""Load PATH-RS configuration values from a JSON file."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path


class ParameterConfigError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _parameters():
    configured = os.environ.get("PATHRS_CONFIG")
    if not configured:
        raise ParameterConfigError(
            "PATHRS_CONFIG must point to the PATH-RS configuration JSON."
        )
    path = Path(configured).expanduser().resolve()
    if not path.is_file():
        raise ParameterConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ParameterConfigError("Configuration JSON must contain an object.")
    return payload


def private_value(name, cast=float):
    current = _parameters()
    for part in name.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ParameterConfigError(f"Missing parameter: {name}")
        current = current[part]
    if current is None or current == "REDACTED":
        raise ParameterConfigError(f"Parameter has no configured value: {name}")
    try:
        return cast(current)
    except (TypeError, ValueError) as error:
        raise ParameterConfigError(f"Invalid parameter: {name}") from error


def private_sequence(name, cast=float):
    current = _parameters()
    for part in name.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ParameterConfigError(f"Missing parameter: {name}")
        current = current[part]
    if not isinstance(current, list) or not current:
        raise ParameterConfigError(f"Parameter must be a nonempty list: {name}")
    try:
        return tuple(cast(value) for value in current)
    except (TypeError, ValueError) as error:
        raise ParameterConfigError(f"Invalid parameter: {name}") from error

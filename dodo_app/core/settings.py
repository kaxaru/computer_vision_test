from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv

T = TypeVar("T")
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

def _get_setting[T](name: str, default: T, parser: Callable[[str], T]) -> T:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized_value = value.strip()
    try:
        return parser(normalized_value)
    except ValueError:
        return default

def get_str_setting(name: str, default: str) -> str:
    return _get_setting(name, default, str)


def get_float_setting(name: str, default: float) -> float:
    return _get_setting(name, default, float)


def get_int_setting(name: str, default: int) -> int:
    return _get_setting(name, default, int)

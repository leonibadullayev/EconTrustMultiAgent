"""Configuration loading with environment-variable substitution.

The whole system is driven by ``config.yaml``. This module reads that file once,
recursively substitutes ``${VAR}`` / ``${VAR:-default}`` placeholders from the
process environment, and exposes the resulting nested ``dict`` through
:func:`get_config`. A small :class:`Config` wrapper adds dotted-path access
(``cfg.get("agents.retrieval.top_k")``) for convenience.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# ${VAR} or ${VAR:-default}
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _substitute_env(value: str) -> str:
    """Replace ``${VAR}`` / ``${VAR:-default}`` markers inside *value*."""

    def _replace(match: "re.Match[str]") -> str:
        var_name, default = match.group(1), match.group(2)
        return os.environ.get(var_name, default if default is not None else "")

    return _ENV_PATTERN.sub(_replace, value)


def _walk(node: Any) -> Any:
    """Recursively apply environment substitution to every string leaf."""
    if isinstance(node, dict):
        return {key: _walk(val) for key, val in node.items()}
    if isinstance(node, list):
        return [_walk(item) for item in node]
    if isinstance(node, str):
        return _substitute_env(node)
    return node


class Config:
    """Lightweight read-only view over the configuration ``dict``."""

    def __init__(self, data: Dict[str, Any]) -> None:
        self._data = data

    def get(self, path: str, default: Any = None) -> Any:
        """Return the value at a dotted *path*, e.g. ``"trust.learning_rate"``."""
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, path: str) -> Dict[str, Any]:
        """Return a sub-dictionary (never ``None``) for a dotted *path*."""
        value = self.get(path, {})
        return value if isinstance(value, dict) else {}

    def as_dict(self) -> Dict[str, Any]:
        """Return the underlying dictionary."""
        return self._data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data


def load_config(path: Optional[str | os.PathLike] = None) -> Config:
    """Load ``config.yaml`` (or *path*) and return a :class:`Config`.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return Config(_walk(raw))


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return a process-wide cached :class:`Config` instance.

    The path may be overridden with the ``ECONTRUST_CONFIG`` environment
    variable, which is handy inside containers and tests.
    """
    return load_config(os.environ.get("ECONTRUST_CONFIG"))

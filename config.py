"""Config loading: a thin wrapper turning a YAML file into a nested, dot-accessible object."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent


class ConfigDict(dict):
    """dict that also supports attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            value = ConfigDict(value)
            self[key] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load_config(path: str | Path) -> ConfigDict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ConfigDict(raw)


def resolve_path(cfg_path: str) -> Path:
    """Resolve a config-relative path (e.g. cfg.data.processed_dir) against the repo root."""
    p = Path(cfg_path)
    return p if p.is_absolute() else ROOT / p

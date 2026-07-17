# config/configuration.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ConfigNode:
    """Represents a node in the configuration tree."""

    def __init__(self, data: dict[str, Any]):
        for key, value in data.items():
            setattr(self, key, self._convert(value))

    @classmethod
    def _convert(cls, value: Any):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._convert(v) for v in value]
        return value

    def to_dict(self):
        result = {}
        for k, v in self.__dict__.items():
            if isinstance(v, ConfigNode):
                result[k] = v.to_dict()
            elif isinstance(v, list):
                result[k] = [
                    x.to_dict() if isinstance(x, ConfigNode) else x
                    for x in v
                ]
            else:
                result[k] = v
        return result


class Config:
    """Global configuration."""

    config: ConfigNode | None = None

    @classmethod
    def from_file(cls, filename: str | Path):
        with open(filename, "r", encoding="utf-8") as f:
            cls.config = ConfigNode(json.load(f))

    @classmethod
    def get(cls) -> ConfigNode:
        if cls.config is None:
            raise RuntimeError("Configuration has not been loaded.")
        return cls.config
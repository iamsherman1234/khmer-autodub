"""Small shared .env reader for local VPS service integrations."""

from __future__ import annotations

import os
from pathlib import Path


def read_env_value(key: str, env_path: Path) -> str:
    """Return environment variable value from process env or a .env file."""
    if os.environ.get(key):
        return os.environ[key]
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip("\"'")
    return ""

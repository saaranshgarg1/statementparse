"""User settings storage.

API key + default processing mode persisted to a JSON file in the
platform-specific user config directory. Env vars take priority as a
fallback when no key is stored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from platformdirs import user_config_dir

APP_NAME = "statementparse"

# Env vars checked (in order) when no key is stored in the config file.
_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

_VALID_MODES = ("fast", "thorough")


def config_path() -> Path:
    return Path(user_config_dir(APP_NAME)) / "config.json"


def load_settings() -> dict:
    """Return {"api_key": str|None, "default_mode": "fast"|"thorough"}."""
    settings = {"api_key": None, "default_mode": "fast"}
    path = config_path()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("api_key"), str) and data["api_key"].strip():
                settings["api_key"] = data["api_key"].strip()
            if data.get("default_mode") in _VALID_MODES:
                settings["default_mode"] = data["default_mode"]
        except (json.JSONDecodeError, OSError):
            pass
    if not settings["api_key"]:
        for var in _KEY_ENV_VARS:
            val = os.environ.get(var, "").strip()
            if val:
                settings["api_key"] = val
                break
    return settings


def save_settings(api_key: str | None = None, default_mode: str | None = None) -> dict:
    """Persist settings; only the provided fields are updated."""
    current = load_settings()
    if api_key is not None:
        current["api_key"] = api_key.strip() if api_key else None
    if default_mode in _VALID_MODES:
        current["default_mode"] = default_mode
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(current, indent=2), encoding="utf-8"
    )
    return current


def mask_key(key: str | None) -> str | None:
    if not key:
        return None
    return "****" + key[-4:] if len(key) > 4 else "****"

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


def get_env(key: str, default: Optional[str] = None, required: bool = False) -> str:
    value = os.getenv(key, default)
    if required and (value is None or value == ""):
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value or ""


def get_nvidia_key(var_name: str) -> str:
    value = os.getenv(var_name, "")
    if value:
        return value
    return get_env("NVIDIA_API_KEY", required=True)


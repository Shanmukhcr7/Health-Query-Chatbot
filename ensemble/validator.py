from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jsonschema import Draft7Validator


_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "ensemble_response.json"

with _SCHEMA_PATH.open("r", encoding="utf-8-sig") as f:
    _SCHEMA = json.load(f)

_VALIDATOR = Draft7Validator(_SCHEMA)


def validate_response(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda e: e.path)
    if not errors:
        return True, []
    return False, [e.message for e in errors]


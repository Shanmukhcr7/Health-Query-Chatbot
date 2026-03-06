from __future__ import annotations

from typing import Any, Dict, List

from health_ai.safety.rules import filter_conditions, sanitize_text


ALLOWED_SEVERITY = {"low", "medium", "high"}


def _to_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()]


def normalize_response(data: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {
        "model_name": str(data.get("model_name", "")),
        "detected_symptoms": _to_list(data.get("detected_symptoms")),
        "possible_conditions": _to_list(data.get("possible_conditions")),
        "severity": str(data.get("severity", "medium")).lower(),
        "general_advice": sanitize_text(str(data.get("general_advice", "")).strip()),
        "needs_doctor_consultation": bool(data.get("needs_doctor_consultation", True)),
        "disclaimer": True,
    }

    if normalized["severity"] not in ALLOWED_SEVERITY:
        normalized["severity"] = "medium"

    normalized["possible_conditions"] = filter_conditions(normalized["possible_conditions"])
    return normalized


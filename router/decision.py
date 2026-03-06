from __future__ import annotations

from typing import Dict


def decide_route(classification: Dict[str, object]) -> str:
    query_type = str(classification.get("query_type", "health_info"))
    complexity = str(classification.get("complexity", "low"))
    risk = str(classification.get("risk_level", "low"))
    requires_ensemble = bool(classification.get("requires_ensemble", False))
    can_wait = bool(classification.get("can_wait", True))

    if query_type == "emergency" and not can_wait:
        return "emergency"
    if risk == "high" and not can_wait:
        return "emergency"

    if query_type == "health_info" and complexity == "low" and not requires_ensemble:
        return "simple"

    if query_type == "symptom_analysis":
        return "ensemble"

    if requires_ensemble or complexity in {"medium", "high"}:
        return "ensemble"

    return "simple"


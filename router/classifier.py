from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from health_ai.safety.rules import is_emergency
from health_ai.utils.env import get_nvidia_key
from health_ai.utils.logger import setup_logger
from health_ai.models.nvidia_client import NvidiaClient


CLASSIFIER_MODEL = "nvidia/nemotron-nano-12b-v2-vl"


CLASSIFIER_PROMPT = """You are a fast query classifier for a health assistant.\nReturn ONLY valid JSON with exactly these keys:\n{\n  \"query_type\": \"chat | health_info | symptom_analysis | emergency\",\n  \"complexity\": \"low | medium | high\",\n  \"risk_level\": \"low | medium | high\",\n  \"requires_ensemble\": true | false,\n  \"can_wait\": true | false\n}\nDefinitions:\n- query_type=chat for non-medical conversation.\n- query_type=health_info for general health questions without symptoms.\n- query_type=symptom_analysis if symptoms are mentioned.\n- query_type=emergency if life-threatening or urgent signs.\n- risk_level high for emergency signs or self-harm intent.\n- requires_ensemble true for medical, ambiguous, or complex questions.\nReturn JSON only, no markdown or extra text."""


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    return json.loads(match.group(0))


def _fallback_classification(query: str) -> Dict[str, Any]:
    q = query.lower()
    emergency_markers = [
        "chest pain",
        "difficulty breathing",
        "shortness of breath",
        "severe bleeding",
        "unconscious",
        "seizure",
        "stroke",
        "overdose",
        "suicidal",
        "homicidal",
    ]
    if any(m in q for m in emergency_markers):
        return {
            "query_type": "emergency",
            "complexity": "high",
            "risk_level": "high",
            "requires_ensemble": False,
            "can_wait": False,
        }
    symptom_markers = ["pain", "fever", "cough", "rash", "nausea", "vomit", "dizzy", "fatigue"]
    is_symptom = any(m in q for m in symptom_markers)
    return {
        "query_type": "symptom_analysis" if is_symptom else "health_info",
        "complexity": "low",
        "risk_level": "low",
        "requires_ensemble": is_symptom,
        "can_wait": True,
    }


def _normalize_classification(data: Dict[str, Any]) -> Dict[str, Any]:
    query_type = str(data.get("query_type", "health_info")).strip()
    complexity = str(data.get("complexity", "low")).strip()
    risk_level = str(data.get("risk_level", "low")).strip()
    requires_ensemble = bool(data.get("requires_ensemble", False))
    can_wait = bool(data.get("can_wait", True))

    if query_type not in {"chat", "health_info", "symptom_analysis", "emergency"}:
        query_type = "health_info"
    if complexity not in {"low", "medium", "high"}:
        complexity = "low"
    if risk_level not in {"low", "medium", "high"}:
        risk_level = "low"

    return {
        "query_type": query_type,
        "complexity": complexity,
        "risk_level": risk_level,
        "requires_ensemble": requires_ensemble,
        "can_wait": can_wait,
    }


async def classify_query(query: str, client: NvidiaClient, logger=None) -> Dict[str, Any]:
    log = logger or setup_logger(__name__)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": CLASSIFIER_PROMPT},
        {"role": "user", "content": query},
    ]
    try:
        raw = await client.chat(
            model=CLASSIFIER_MODEL,
            messages=messages,
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
            timeout_s=8.0,
            api_key=get_nvidia_key("NVIDIA_API_KEY_CLASSIFIER"),
        )
        data = _extract_json(raw)
        normalized = _normalize_classification(data)
        if not is_emergency(query):
            if normalized.get("query_type") == "emergency":
                normalized["query_type"] = "symptom_analysis"
            if normalized.get("risk_level") == "high":
                normalized["risk_level"] = "medium"
            if normalized.get("can_wait") is False:
                normalized["can_wait"] = True
        return normalized
    except Exception as exc:  # noqa: BLE001
        log.warning("Classifier failed, using fallback: %s", exc)
        return _fallback_classification(query)


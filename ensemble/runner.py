from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Tuple

import httpx

from health_ai.ensemble.normalizer import normalize_response
from health_ai.ensemble.validator import validate_response
from health_ai.models import mistral, nemotron, qwen
from health_ai.utils.logger import setup_logger


ENSEMBLE_PROMPT = """You are a medical safety triage assistant. Follow these rules:\n- No diagnosis.\n- No prescriptions.\n- No medicine names or dosages.\n- No definitive claims.\n- Use broad categories only (e.g., 'respiratory irritation', 'digestive upset').\n- Always encourage professional consultation.\nReturn ONLY JSON with this exact schema:\n{\n  \"model_name\": \"\",\n  \"detected_symptoms\": [],\n  \"possible_conditions\": [],\n  \"severity\": \"low | medium | high\",\n  \"general_advice\": \"\",\n  \"needs_doctor_consultation\": true | false,\n  \"disclaimer\": true\n}\nIf any high severity signs are present, set severity to high and needs_doctor_consultation to true.\nReturn JSON only, no extra text."""


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    return json.loads(match.group(0))


async def _call_model(name: str, coro, logger) -> Tuple[str, str, str]:
    try:
        result = await coro
        return name, result, ""
    except httpx.HTTPStatusError as exc:
        body = ""
        if exc.response is not None:
            body = exc.response.text[:300]
        logger.warning("Model %s failed: HTTP %s %s", name, exc.response.status_code if exc.response else "?", body)
        return name, "", f"HTTP {exc.response.status_code if exc.response else '?'} {body}".strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Model %s failed: %s", name, exc)
        return name, "", str(exc)


async def run_ensemble(query: str, client, logger=None) -> List[Dict[str, Any]]:
    log = logger or setup_logger(__name__)

    tasks = [
        _call_model(nemotron.MODEL_NAME, nemotron.generate_json(query, client, ENSEMBLE_PROMPT), log),
        _call_model(mistral.MODEL_NAME, mistral.generate_json(query, client, ENSEMBLE_PROMPT), log),
        _call_model(qwen.MODEL_NAME, qwen.generate_json(query, client, ENSEMBLE_PROMPT), log),
    ]

    results = await asyncio.gather(*tasks)
    normalized: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for name, raw, error in results:
        if not raw:
            status = "empty" if not error else "error"
            log.info("Ensemble checkpoint: model=%s status=%s", name, status)
            if error:
                errors.append({"model": name, "error": error})
            else:
                errors.append({"model": name, "error": "empty_response"})
            continue
        try:
            data = _extract_json(raw)
            data["model_name"] = name
            is_valid, errors = validate_response(data)
            if not is_valid:
                log.warning("Invalid JSON from %s: %s", name, errors)
                continue
            normalized.append(normalize_response(data))
            log.info("Ensemble checkpoint: model=%s status=ok", name)
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to parse/normalize %s: %s", name, exc)
            continue

    if errors:
        log.info("Ensemble errors: %s", errors)

    # Attach errors to each response for optional debugging
    if errors:
        normalized.append({"model_name": "_errors", "errors": errors})
    return normalized


def summarize_ensemble(responses: List[Dict[str, Any]]) -> Dict[str, object]:
    statuses = []
    errors: List[Dict[str, str]] = []
    for resp in responses:
        name = resp.get("model_name", "")
        if name == "_errors":
            errors = resp.get("errors", []) or []
            continue
        statuses.append({"model": name, "status": "ok"})
    return {
        "received": len(statuses),
        "models": statuses,
        "errors": errors,
    }


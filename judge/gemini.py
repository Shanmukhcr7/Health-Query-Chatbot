from __future__ import annotations

import json
import asyncio
from collections import Counter
import re
from typing import Any, Dict, List

import google.generativeai as genai

from health_ai.safety.rules import ensure_disclaimer, sanitize_text
from health_ai.utils.env import get_env
from health_ai.utils.logger import setup_logger


DEFAULT_GEMINI_MODEL = "gemini-1.5-pro"

ADVICE_TAGS = {
    "rest": [r"rest", r"sleep", r"take it easy"],
    "hydration": [r"drink water", r"fluids", r"hydration"],
    "monitor": [r"monitor", r"track", r"watch for"],
    "seek_care": [r"see a doctor", r"seek medical care", r"professional care", r"medical evaluation"],
    "gentle_activity": [r"gentle", r"light activity", r"avoid overexertion"],
}


JUDGE_PROMPT_TEMPLATE = """You are a strict medical safety aggregator.\nRules:\n- Use ONLY facts that appear in the provided overlap summary.\n- Do NOT add new medical facts or suggestions.\n- No diagnosis and no medication names or dosages.\n- Keep tone calm and clear.\n- If the overlap summary is sparse, give only general, safe guidance and advise professional care.\n- Output plain text only.\n- Use complete sentences only, no truncation.\n- Produce 4-7 short sentences for medical/symptom queries.\n- Always include a medical disclaimer as the last line.\n\nAdvice tag meanings:\n- rest: suggest rest and sleep\n- hydration: suggest fluids and hydration\n- monitor: suggest monitoring symptoms\n- seek_care: suggest professional evaluation\n- gentle_activity: suggest light activity and avoiding overexertion\n\nUser query:\n{query}\n\nOverlap summary (only use these items):\n{overlap}\n"""


def _extract_advice_tags(text: str) -> List[str]:
    found = set()
    lower = text.lower()
    for tag, patterns in ADVICE_TAGS.items():
        for pattern in patterns:
            if re.search(pattern, lower):
                found.add(tag)
                break
    return sorted(found)


def _overlap_list(responses: List[Dict[str, Any]], key: str) -> List[str]:
    counter: Counter[str] = Counter()
    for resp in responses:
        for item in resp.get(key, []) or []:
            normalized = str(item).strip().lower()
            if normalized:
                counter[normalized] += 1
    return [item for item, count in counter.items() if count >= 2]


def _compute_overlap(responses: List[Dict[str, Any]]) -> Dict[str, Any]:
    symptoms = _overlap_list(responses, "detected_symptoms")
    conditions = _overlap_list(responses, "possible_conditions")
    severity_counts = Counter([str(r.get("severity", "")).lower() for r in responses])
    severity = None
    for level in ("high", "medium", "low"):
        if severity_counts.get(level, 0) >= 2:
            severity = level
            break

    advice_counts: Counter[str] = Counter()
    for resp in responses:
        advice_counts.update(_extract_advice_tags(str(resp.get("general_advice", ""))))
    advice_tags = [tag for tag, count in advice_counts.items() if count >= 2]

    needs_doctor = sum(1 for r in responses if r.get("needs_doctor_consultation")) >= 2

    return {
        "detected_symptoms": symptoms,
        "possible_conditions": conditions,
        "severity_consensus": severity or "unknown",
        "advice_tags": advice_tags,
        "needs_doctor_consultation": needs_doctor,
    }


def _build_prompt(query: str, responses: List[Dict[str, Any]]) -> str:
    overlap = _compute_overlap(responses)
    return JUDGE_PROMPT_TEMPLATE.format(
        query=query,
        overlap=json.dumps(overlap, ensure_ascii=True, indent=2),
    )


def _trim_incomplete_sentence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if cleaned[-1] in {".", "!", "?"}:
        return cleaned
    last = max(cleaned.rfind("."), cleaned.rfind("!"), cleaned.rfind("?"))
    if last == -1:
        return cleaned
    return cleaned[: last + 1].strip()


async def aggregate_response(query: str, responses: List[Dict[str, Any]], logger=None) -> str:
    log = logger or setup_logger(__name__)
    api_key = get_env("GEMINI_API_KEY", required=True)
    model_name = get_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name=model_name)

    prompt = _build_prompt(query, responses)

    try:
        result = await asyncio.to_thread(
            model.generate_content,
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 900},
        )
        text = result.text or ""
    except Exception as exc:  # noqa: BLE001
        log.warning("Gemini aggregation failed: %s", exc)
        text = (
            "I can provide general information, but I cannot offer a diagnosis. "
            "If your symptoms persist or worsen, please seek professional care."
        )

    text = sanitize_text(text)
    text = _trim_incomplete_sentence(text)
    return ensure_disclaimer(text)


from __future__ import annotations

import re
from typing import List


EMERGENCY_KEYWORDS: List[str] = [
    "chest pain",
    "pressure in chest",
    "difficulty breathing",
    "shortness of breath",
    "severe bleeding",
    "unconscious",
    "passed out",
    "fainting",
    "seizure",
    "stroke",
    "face drooping",
    "slurred speech",
    "sudden weakness",
    "overdose",
    "poisoning",
    "suicidal",
    "homicidal",
    "severe allergic reaction",
    "anaphylaxis",
    "blue lips",
]

DISALLOWED_CONDITIONS = {
    "heart attack",
    "myocardial infarction",
    "stroke",
    "cancer",
    "appendicitis",
    "meningitis",
    "sepsis",
    "pulmonary embolism",
    "covid",
    "covid-19",
    "influenza",
    "flu",
    "asthma",
    "diabetes",
}

DISALLOWED_TERMS = set(DISALLOWED_CONDITIONS)


DISCLAIMER_TEXT = (
    "This is general information, not medical advice. "
    "If you are concerned or your symptoms are severe, seek professional care."
)


def is_emergency(query: str) -> bool:
    q = query.lower()
    return any(k in q for k in EMERGENCY_KEYWORDS)


def emergency_message() -> str:
    return (
        "Your message suggests a possible medical emergency. "
        "Please call your local emergency number or go to the nearest emergency department now."
    )


def ensure_disclaimer(text: str) -> str:
    if DISCLAIMER_TEXT.lower() in text.lower():
        return text
    return f"{text.strip()}\n\n{DISCLAIMER_TEXT}"


def sanitize_text(text: str) -> str:
    # Remove sentences that look like medication dosing or prescriptions.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    safe_sentences = []
    dose_pattern = re.compile(r"\b\d+\s*(mg|ml|mcg|g|units)\b", re.IGNORECASE)
    take_pattern = re.compile(r"\b(take|dose|dosage|prescribe|prescription)\b", re.IGNORECASE)
    for sentence in sentences:
        if dose_pattern.search(sentence) or take_pattern.search(sentence):
            continue
        safe_sentences.append(sentence)
    cleaned = " ".join(safe_sentences).strip()
    return redact_disallowed_terms(cleaned)


def redact_disallowed_terms(text: str) -> str:
    cleaned = text
    for term in DISALLOWED_TERMS:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        cleaned = pattern.sub("a medical condition", cleaned)
    return cleaned


def filter_conditions(conditions: List[str]) -> List[str]:
    filtered = []
    for condition in conditions:
        c = condition.strip()
        if not c:
            continue
        if c.lower() in DISALLOWED_CONDITIONS:
            continue
        filtered.append(c)
    return filtered


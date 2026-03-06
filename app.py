from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path
from pydantic import BaseModel, Field

from health_ai.ensemble.runner import run_ensemble, summarize_ensemble
from health_ai.judge.gemini import aggregate_response
from health_ai.models.nvidia_client import NvidiaClient
from health_ai.router.classifier import classify_query
from health_ai.router.decision import decide_route
from health_ai.safety.rules import (
    emergency_message,
    ensure_disclaimer,
    is_emergency,
    sanitize_text,
)
from health_ai.utils.env import get_env, get_nvidia_key
from health_ai.utils.logger import setup_logger


FAST_MODEL = "nvidia/nemotron-nano-12b-v2-vl"

SIMPLE_PROMPT = """You are a safe health information assistant.\nRules:\n- Provide brief, educational guidance only.\n- No diagnosis, no prescriptions, no medication names or dosages.\n- Avoid definitive claims.\n- Encourage professional consultation if needed.\n- End with a medical disclaimer.\nWhen the user asks a general, non-symptom health question (e.g., hydration, sleep, nutrition), give a concise, practical, general answer.\n"""


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    route: str
    response: str
    classification: Dict[str, Any] | None = None
    model_count: int | None = None
    latency_ms: int
    debug: Dict[str, Any] | None = None


logger = setup_logger("health_ai")


@asynccontextmanager
async def lifespan(app: FastAPI):
    nvidia_key = get_env("NVIDIA_API_KEY", required=True)
    nvidia_base = get_env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    timeout_s = float(get_env("NVIDIA_TIMEOUT_S", "20"))
    app.state.nvidia_client = NvidiaClient(nvidia_key, nvidia_base, timeout_s=timeout_s)
    yield
    await app.state.nvidia_client.close()


app = FastAPI(title="Health Query Chatbot", lifespan=lifespan)


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def ui() -> HTMLResponse:
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def _simple_response(query: str, client: NvidiaClient) -> str:
    messages = [
        {"role": "system", "content": SIMPLE_PROMPT},
        {"role": "user", "content": query},
    ]
    raw = await client.chat(
        model=FAST_MODEL,
        messages=messages,
        temperature=0.2,
        max_tokens=450,
        timeout_s=10.0,
        api_key=get_nvidia_key("NVIDIA_API_KEY_FAST"),
    )
    text = sanitize_text(raw)
    return ensure_disclaimer(text)


@app.post("/query", response_model=QueryResponse)
async def query_health(request: QueryRequest) -> QueryResponse:
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    start = time.perf_counter()

    if is_emergency(query):
        response = ensure_disclaimer(emergency_message())
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Latency ms=%s route=emergency", latency_ms)
        return QueryResponse(
            route="emergency",
            response=response,
            classification=None,
            model_count=0,
            latency_ms=latency_ms,
            debug={"checkpoint": "emergency_precheck"},
        )

    classification = await classify_query(query, app.state.nvidia_client, logger)
    can_wait = bool(classification.get("can_wait", True))
    route = decide_route(classification)

    logger.info("Routing decision: route=%s classification=%s", route, classification)

    if route == "emergency" and not is_emergency(query):
        route = "ensemble"

    if route == "emergency":
        response = ensure_disclaimer(emergency_message())
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Latency ms=%s route=emergency", latency_ms)
        return QueryResponse(
            route="emergency",
            response=response,
            classification=classification,
            model_count=0,
            latency_ms=latency_ms,
            debug={"checkpoint": "emergency_classifier"},
        )

    if route == "simple":
        try:
            response = await _simple_response(query, app.state.nvidia_client)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Simple response failed: %s", exc)
            response = ensure_disclaimer(
                "I can share general health information, but I cannot provide a diagnosis. "
                "If you have concerns, please consult a healthcare professional."
            )
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Latency ms=%s route=simple", latency_ms)
        return QueryResponse(
            route="simple",
            response=response,
            classification=classification,
            model_count=1,
            latency_ms=latency_ms,
            debug={"checkpoint": "simple_response"},
        )

    # Ensemble path
    responses = await run_ensemble(query, app.state.nvidia_client, logger)
    ensemble_summary = summarize_ensemble(responses)
    if ensemble_summary.get("errors"):
        logger.warning("Ensemble errors: %s", ensemble_summary.get("errors"))
    if not responses or (len(responses) == 1 and responses[0].get("model_name") == "_errors"):
        response = ensure_disclaimer(
            "I can provide general information, but I cannot offer a diagnosis. "
            "If your symptoms persist or worsen, please seek professional care."
        )
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Latency ms=%s route=ensemble model_count=0", latency_ms)
        return QueryResponse(
            route="ensemble",
            response=response,
            classification=classification,
            model_count=ensemble_summary.get("received", 0),
            latency_ms=latency_ms,
            debug={"checkpoint": "ensemble_empty", "ensemble": ensemble_summary},
        )

    if any(r.get("severity") == "high" for r in responses) and (is_emergency(query) or not can_wait):
        response = ensure_disclaimer(emergency_message())
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Latency ms=%s route=emergency", latency_ms)
        return QueryResponse(
            route="emergency",
            response=response,
            classification=classification,
            model_count=ensemble_summary.get("received", 0),
            latency_ms=latency_ms,
            debug={"checkpoint": "ensemble_emergency", "ensemble": ensemble_summary},
        )

    final_text = await aggregate_response(query, responses, logger)
    latency_ms = int((time.perf_counter() - start) * 1000)
    logger.info("Latency ms=%s route=ensemble model_count=%s", latency_ms, len(responses))
    return QueryResponse(
        route="ensemble",
        response=final_text,
        classification=classification,
        model_count=ensemble_summary.get("received", 0),
        latency_ms=latency_ms,
        debug={"checkpoint": "ensemble_judge", "ensemble": ensemble_summary, "judge": "gemini"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("health_ai.app:app", host="0.0.0.0", port=8000, reload=True)


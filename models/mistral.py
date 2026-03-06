from __future__ import annotations

from typing import Dict, List

from .nvidia_client import NvidiaClient
from health_ai.utils.env import get_nvidia_key


MODEL_NAME = "mistralai/mistral-large-3-675b-instruct-2512"


async def generate_json(
    query: str,
    client: NvidiaClient,
    system_prompt: str,
    timeout_s: float = 30.0,
) -> str:
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    return await client.chat(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.1,
        max_tokens=700,
        response_format={"type": "json_object"},
        timeout_s=timeout_s,
        api_key=get_nvidia_key("NVIDIA_API_KEY_MISTRAL"),
    )


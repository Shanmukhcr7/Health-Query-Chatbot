from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx


class NvidiaClient:
    def __init__(self, api_key: str, base_url: str, timeout_s: float = 20.0) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_s
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout)

    async def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
        response_format: Optional[Dict[str, Any]] = None,
        timeout_s: Optional[float] = None,
        api_key: Optional[str] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {api_key or self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            resp = await self._client.post(
                "/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout_s or self._timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if response_format and exc.response is not None and exc.response.status_code in {400, 422}:
                payload.pop("response_format", None)
                resp = await self._client.post(
                    "/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout_s or self._timeout,
                )
                resp.raise_for_status()
            else:
                raise
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def close(self) -> None:
        await self._client.aclose()


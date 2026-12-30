import json
import re
from pathlib import Path
from typing import Any

import httpx

from app.db import get_conn, utc_now

SYSTEM_PROMPT = """You are a CAD geometry parser for curved linear lighting metal strips.
Convert the user's Persian (or English) description of a linear lighting strip into STRICT JSON only (no markdown, no explanation outside JSON).

All dimensions MUST be converted to MILLIMETERS (mm). Remember: 1 cm = 10 mm, 1 m = 1000 mm.

Supported JSON schema:
1. Open or chained path (most common: arcs, S-curves, L-corners, wavy strips):
{
  "shape": "chain",
  "segments": [
    {"type": "line", "length_mm": 200},
    {"type": "arc", "angle_deg": 35, "arc_length_mm": 750, "direction": "left", "arc_ref": "center"},
    {"type": "arc", "angle_deg": 90, "radius_mm": 250, "direction": "right", "arc_ref": "outer"}
  ],
  "quantity": 1,
  "notes": "short Persian summary"
}
- For each arc, provide either "arc_length_mm" OR "radius_mm" (never both 0).
- "direction" is "left" (CCW) or "right" (CW). Default "left" if unspecified.
- "arc_ref" is "center" by default, or "outer"/"inner" if the user explicitly mentions outer/inner arc.

2. Closed shapes:
- Ring / circle:
  {"shape": "ring", "diameter_mm": 800, "diameter_ref": "outer", "splits": 4, "quantity": 1, "notes": "..."}
- Stadium / oval / capsule:
  {"shape": "stadium", "length_mm": 1200, "width_mm": 500, "splits": 2, "quantity": 1, "notes": "..."}
- Rounded rectangle:
  {"shape": "rounded_rect", "length_mm": 1200, "height_mm": 800, "corner_radius_mm": 250, "splits": 4, "quantity": 1, "notes": "..."}

If the request is missing critical dimensions, return:
{"error": "توضیح کوتاه فارسی که چه عددی کم است"}
"""


def get_provider(provider_id: int | None = None, db_path: Path | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        if provider_id is not None:
            row = conn.execute("SELECT * FROM llm_providers WHERE id = ?", (provider_id,)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM llm_providers ORDER BY is_default DESC, id ASC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None


def log_token_usage(
    provider_id: int | None,
    provider_name: str,
    model: str,
    user: dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    action: str = "design",
    db_path: Path | None = None,
) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO llm_usage
            (provider_id, provider_name, model, user_id, username, prompt_tokens, completion_tokens, total_tokens, action, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                provider_id,
                provider_name,
                model,
                user.get("id"),
                user.get("username", "guest"),
                int(prompt_tokens or 0),
                int(completion_tokens or 0),
                int(total_tokens or (prompt_tokens or 0) + (completion_tokens or 0)),
                action,
                utc_now(),
            ),
        )


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _normalize_chat_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


async def call_llm_json(
    prompt: str,
    provider: dict[str, Any],
    user: dict[str, Any],
    action: str = "design",
    db_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    url = _normalize_chat_url(provider["base_url"])
    headers = {"Content-Type": "application/json"}
    if provider.get("api_key"):
        headers["Authorization"] = f"Bearer {provider['api_key'].strip()}"

    payload = {
        "model": provider["model"],
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    tt = int(usage.get("total_tokens", pt + ct))

    log_token_usage(
        provider_id=provider.get("id"),
        provider_name=provider["name"],
        model=provider["model"],
        user=user,
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=tt,
        action=action,
        db_path=db_path,
    )

    parsed = _extract_json(content)
    return parsed, {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}


async def test_llm_provider(provider: dict[str, Any], user: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    url = _normalize_chat_url(provider["base_url"])
    headers = {"Content-Type": "application/json"}
    if provider.get("api_key"):
        headers["Authorization"] = f"Bearer {provider['api_key'].strip()}"

    payload = {
        "model": provider["model"],
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with OK"}],
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    tt = int(usage.get("total_tokens", pt + ct))
    log_token_usage(
        provider_id=provider.get("id"),
        provider_name=provider["name"],
        model=provider["model"],
        user=user,
        prompt_tokens=pt,
        completion_tokens=ct,
        total_tokens=tt,
        action="test",
        db_path=db_path,
    )
    reply = data["choices"][0]["message"]["content"]
    return {"ok": True, "reply": reply.strip(), "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}}

"""Async wrapper around the Fly.io Sprites Connector gateway.

The gateway injects credentials server-side, so this module NEVER sends an
Authorization header through it. The one exception is ``sprites_api``: Fly's
gateway refuses to proxy to ``api.sprites.dev`` itself, so when
``SPRITES_API_TOKEN`` is set that connector is called directly with the token.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from court import config, telemetry

_FORBIDDEN_HEADERS: frozenset[str] = frozenset({"authorization", "proxy-authorization"})
SPRITES_API_CONNECTOR = "sprites_api"
SPRITES_API_BASE = "https://api.sprites.dev"


def _sprites_api_token(connector_name: str) -> str:
    if connector_name != SPRITES_API_CONNECTOR:
        return ""
    return os.environ.get("SPRITES_API_TOKEN", "").strip()


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


class GatewayError(RuntimeError):
    def __init__(self, connector: str, path: str, status_code: int | None, detail: str) -> None:
        super().__init__(f"{connector} {path} -> {status_code}: {detail}")
        self.connector = connector
        self.path = path
        self.status_code = status_code
        self.detail = detail


def _clean_headers(headers: Any) -> dict[str, str]:
    if not headers:
        return {}
    items = headers.items() if hasattr(headers, "items") else headers
    return {str(k): str(v) for k, v in items if str(k).lower() not in _FORBIDDEN_HEADERS}


def build_url(connector_name: str, path: str) -> str:
    base = config.resolve_gateway_url(connector_name)
    return f"{base}/{path.lstrip('/')}" if path else base


async def gateway_call(
    connector_name: str,
    path: str,
    method: str = "GET",
    *,
    budget_bucket: str | None = None,
    budget_limit: int | None = None,
    raw_response: bool = False,
    timeout_s: float = 45.0,
    **kwargs: Any,
) -> Any:
    """Call ``path`` on a connector through the Fly gateway.

    ``kwargs`` are passed to ``httpx.AsyncClient.request`` (``json``, ``params``,
    ``data``, ``files`` for multipart, ``headers``, ``content``).

    Returns parsed JSON (or text if the body is not JSON), or the raw
    ``httpx.Response`` when ``raw_response=True``. Raises ``GatewayError`` on
    non-2xx responses unless ``raw_response=True``.
    """
    method = method.upper()
    kwargs["headers"] = _clean_headers(kwargs.get("headers"))
    kwargs.pop("auth", None)
    token = _sprites_api_token(connector_name)
    if token:
        url = f"{SPRITES_API_BASE}/{path.lstrip('/')}"
        kwargs["headers"]["Authorization"] = f"Bearer {token}"
    else:
        url = build_url(connector_name, path)

    if budget_bucket is not None:
        telemetry.reserve_budget(budget_bucket, budget_limit)

    started = time.perf_counter()
    response: httpx.Response | None = None
    try:
        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            response = await client.request(method, url, **kwargs)
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        if budget_bucket is not None:
            telemetry.release_budget(budget_bucket)
        detail = _redact(f"{type(exc).__name__}: {exc}", token)
        telemetry.log_tool_call(connector_name, method, path, None, latency_ms, False, detail)
        raise GatewayError(connector_name, path, None, detail) from None if token else exc

    latency_ms = (time.perf_counter() - started) * 1000.0
    ok = response.is_success
    if budget_bucket is not None and response.status_code >= 500:
        telemetry.release_budget(budget_bucket)
    telemetry.log_tool_call(
        connector_name,
        method,
        path,
        response.status_code,
        latency_ms,
        ok,
        None if ok else _redact(response.text[:500], token),
    )

    if raw_response:
        return response
    if not ok:
        raise GatewayError(
            connector_name, path, response.status_code, _redact(response.text[:500], token)
        )
    try:
        return response.json()
    except ValueError:
        return response.text

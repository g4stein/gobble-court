"""Routing/auth rules in ``court.gateway`` when ``SPRITES_API_TOKEN`` is set."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from court import config, gateway, telemetry

FAKE_GATEWAY = "https://gateway.test/custom/conn"
TOKEN = "sprites-secret-123"


@pytest.fixture
def captured(tmp_path, monkeypatch):
    telemetry.set_db_path(tmp_path / "hud.db")
    monkeypatch.setenv("SPRITES_API_TOKEN", TOKEN)
    monkeypatch.setattr(config, "resolve_gateway_url", lambda name: f"{FAKE_GATEWAY}/{name}")

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(gateway.httpx, "AsyncClient", client_factory)
    return requests


def test_sprites_api_goes_direct_with_bearer_token(captured):
    result = asyncio.run(
        gateway.gateway_call(
            "sprites_api", "v1/sprites", headers={"Authorization": "Bearer leak"}
        )
    )
    assert result == {"ok": True}
    (req,) = captured
    assert str(req.url) == "https://api.sprites.dev/v1/sprites"
    assert req.headers.get_list("authorization") == [f"Bearer {TOKEN}"]


def test_other_connectors_still_use_gateway_without_auth(captured):
    asyncio.run(
        gateway.gateway_call("openrouter", "v1/models", headers={"Authorization": "Bearer leak"})
    )
    (req,) = captured
    assert str(req.url) == f"{FAKE_GATEWAY}/openrouter/v1/models"
    assert "authorization" not in req.headers

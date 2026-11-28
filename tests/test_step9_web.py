"""Step 9 smoke tests: the static courtroom UI and its wiring to the live API."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from court import main

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB = REPO_ROOT / "web"
APP_JS = (WEB / "app.js").read_text(encoding="utf-8")

# Every quoted / template-literal path in app.js that targets the backend API.
JS_PATH_RE = re.compile(r"""[`'"](/(?:api/[^`'"\s]*|health))[`'"]""")
TEMPLATE_EXPR_RE = re.compile(r"\$\{[^}]*\}")

EXPECTED_API_PATHS = {
    "/health",
    "/api/hud",
    "/api/cases",
    "/api/docket",
    "/api/docket/poll",
    "/api/cases/{case_id}",
    "/api/cases/{case_id}/stream",
    "/api/cases/{case_id}/mugshot.svg",
    "/api/appeal/{case_id}",
    "/api/archive-github/{case_id}",
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # The /web StaticFiles mount uses the cwd-relative directory "web", and
    # GET / reads main.WEB_DIR. Pin both to the real repo so the test does not
    # depend on where pytest is launched. No `with` block: the lifespan (worker,
    # data dirs, hud.db) is not needed to serve static files.
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(main, "WEB_DIR", WEB)
    return TestClient(main.app)


def _route_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns = []
    for route in main.app.routes:
        if not isinstance(route, APIRoute):
            continue
        pieces = re.split(r"(\{[^}]+\})", route.path)
        regex = "".join("[^/]+" if p.startswith("{") else re.escape(p) for p in pieces)
        patterns.append((route.path, re.compile(f"^{regex}$")))
    return patterns


def _js_api_paths() -> set[str]:
    paths = set()
    for raw in JS_PATH_RE.findall(APP_JS):
        concrete = TEMPLATE_EXPR_RE.sub("PARAM", raw).split("?", 1)[0]
        paths.add(concrete)
    return paths


def test_index_serves_web_index_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    assert body == (WEB / "index.html").read_text(encoding="utf-8")
    assert "THE GOBBLE COURT GAZETTE" in body
    assert "Dual-Sprite Forensics Division (gobble-clerk + gobble-stunt)" in body
    assert 'src="/web/app.js"' in body
    assert 'href="/web/styles.css"' in body
    assert "Court is in Session" in body


@pytest.mark.parametrize(
    ("path", "mime_prefixes"),
    [
        ("/web/app.js", ("text/javascript", "application/javascript")),
        ("/web/styles.css", ("text/css",)),
    ],
)
def test_static_assets_have_proper_mime_types(client: TestClient, path: str, mime_prefixes: tuple[str, ...]) -> None:
    resp = client.get(path)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith(mime_prefixes)
    assert resp.content == (REPO_ROOT / path.lstrip("/")).read_bytes()


def test_missing_static_asset_is_404(client: TestClient) -> None:
    assert client.get("/web/does-not-exist.js").status_code == 404


def test_every_api_path_in_app_js_is_a_registered_route() -> None:
    patterns = _route_patterns()
    js_paths = _js_api_paths()
    assert js_paths, "no /api paths found in web/app.js"
    unmatched = sorted(p for p in js_paths if not any(rx.match(p) for _, rx in patterns))
    assert not unmatched, f"app.js references unknown routes: {unmatched}"


def test_app_js_covers_every_ui_endpoint() -> None:
    used = {route for route, rx in _route_patterns() for p in _js_api_paths() if rx.match(p)}
    missing = EXPECTED_API_PATHS - used
    assert not missing, f"app.js never calls: {sorted(missing)}"


def test_app_js_sse_and_archive_contract() -> None:
    # Events arrive as default "message" events with the type inside the JSON.
    assert ".onmessage" in APP_JS
    assert not re.search(r"addEventListener\(\s*['\"](DONE|ERROR|VERDICT_STAMPED)['\"]", APP_JS)
    # Decrees are local files only.
    assert "/archive/" in APP_JS
    assert "box.com" not in APP_JS.lower()
    # API text is never injected as HTML.
    assert "innerHTML" not in APP_JS
    assert "alert(" not in APP_JS

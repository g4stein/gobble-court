"""Gobble Court FastAPI backend (``gobble-clerk``, port 8080).

Run with ``python -m court.main`` or ``uvicorn court.main:app --port 8080``.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from court import __version__, archive, brain, certificates, config, docket, system1, telemetry, trial, worker
from court.config import ConfigError
from court.gateway import GatewayError, gateway_call
from court.trial import ACTIVE_STATUSES, store, utc_now

log = logging.getLogger("court.main")

WEB_DIR: Path = Path("web")
MAX_USER_REPOS = 10
ARCHIVE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.(?:pdf|md)$")
ARCHIVE_MEDIA_TYPES = {".pdf": "application/pdf", ".md": "text/markdown; charset=utf-8"}
ADMIN_TOKEN_ENV = "GOBBLE_ADMIN_TOKEN"

PLACEHOLDER_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gobble Court</title>
<style>body{font-family:Georgia,serif;background:#f3ead3;color:#1b1611;max-width:40rem;margin:4rem auto;padding:0 1rem}
code{background:#e6d6ad;padding:0 .25rem}</style></head>
<body><h1>Gobble Court &middot; Federal Turkey Tribunal</h1>
<p>The clerk is in session. The courtroom UI arrives in Step 9 (<code>web/index.html</code>).</p>
<p>Try <code>GET /health</code>, <code>GET /api/cases</code> or <code>POST /api/docket</code>.</p>
</body></html>
"""


class OptionalStaticFiles(StaticFiles):
    """StaticFiles that answers 404 (instead of 500) while ``web/`` does not exist yet."""

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001 - ASGI signature
        if self.directory is None or not Path(self.directory).is_dir():
            await Response("Not Found", status_code=404, media_type="text/plain")(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    config.ensure_data_dirs()
    telemetry.init_db()
    court_worker = worker.CourtWorker()
    worker.set_worker(court_worker)
    await court_worker.start()
    try:
        yield
    finally:
        await court_worker.stop()
        worker.set_worker(None)


app = FastAPI(title="Gobble Court", version=__version__, lifespan=lifespan)
app.mount("/web", OptionalStaticFiles(directory=WEB_DIR, check_dir=False), name="web")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _worker() -> worker.CourtWorker:
    court_worker = worker.get_worker()
    if court_worker is None:
        raise HTTPException(status_code=503, detail="trial worker is not running")
    return court_worker


def _case_or_404(case_id: str) -> dict[str, Any]:
    record = store.get(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown case {case_id!r}")
    return record


def _links(case_id: str) -> dict[str, str]:
    return {
        "case_id": case_id,
        "detail_url": f"/api/cases/{case_id}",
        "stream_url": f"/api/cases/{case_id}/stream",
        "mugshot_url": trial.mugshot_url(case_id),
    }


def _queue_case(court_worker: worker.CourtWorker, repo: str, skip_dynamic: bool) -> dict[str, Any]:
    record = store.create(trial.new_case_record(repo, skip_dynamic=skip_dynamic))
    court_worker.submit_trial(record["case_id"])
    return {**_links(record["case_id"]), "repo": record["request"]["repo"]}


# --------------------------------------------------------------------------- #
# Pages, static files, archive
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> Response:
    page = WEB_DIR / "index.html"
    if page.is_file():
        return FileResponse(page, media_type="text/html")
    return HTMLResponse(PLACEHOLDER_HTML)


@app.get("/archive/{filename}")
async def archive_file(filename: str) -> FileResponse:
    if not ARCHIVE_NAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="invalid archive filename")
    root = archive.ARCHIVE_DIR.resolve()
    target = (root / filename).resolve()
    if target.parent != root or not target.is_file():
        raise HTTPException(status_code=404, detail="archive file not found")
    return FileResponse(
        target,
        media_type=ARCHIVE_MEDIA_TYPES[target.suffix.lower()],
        headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": f'inline; filename="{filename}"'},
    )


# --------------------------------------------------------------------------- #
# Health + HUD
# --------------------------------------------------------------------------- #
@app.get("/health")
async def health() -> dict[str, Any]:
    status = await brain.ollama_status(timeout_s=2.0)
    return {
        "status": "ok",
        "ollama_ok": status["ollama_ok"],
        "ollama_model": status["ollama_model"],
        "ollama_model_available": status["ollama_model_available"],
        "total_cost_usd": 0.0,
    }


@app.get("/api/hud")
async def hud() -> dict[str, Any]:
    snapshot: dict[str, Any] = dict(telemetry.get_hud_snapshot())
    court_worker = worker.get_worker()
    snapshot["queue"] = court_worker.status() if court_worker else {"worker_alive": False}
    snapshot["ollama"] = await brain.ollama_status(timeout_s=2.0)
    snapshot["system1"] = system1.engine_info()
    return snapshot


# --------------------------------------------------------------------------- #
# Docket
# --------------------------------------------------------------------------- #
class DocketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    repo_url: str | None = Field(default=None, min_length=1, max_length=300)
    github_username: str | None = Field(default=None, min_length=1, max_length=39)
    limit: int = Field(default=5, ge=1, le=MAX_USER_REPOS)
    skip_dynamic: bool = False

    @model_validator(mode="after")
    def _exactly_one_target(self) -> DocketRequest:
        if (self.repo_url is None) == (self.github_username is None):
            raise ValueError("provide exactly one of repo_url or github_username")
        return self


@app.post("/api/docket", status_code=202)
async def post_docket(body: DocketRequest) -> dict[str, Any]:
    court_worker = _worker()
    if body.repo_url is not None:
        try:
            queued = [_queue_case(court_worker, body.repo_url, body.skip_dynamic)]
        except docket.DocketInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        try:
            defendants = await docket.fetch_user_repos(body.github_username or "", limit=body.limit)
        except docket.DocketInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not defendants:
            raise HTTPException(
                status_code=404,
                detail=f"no repositories found for {body.github_username!r} (or GitHub is unreachable)",
            )
        queued = []
        for d in defendants[: body.limit]:
            repo = d.full_name or f"{d.github_login}/{d.repo}"
            try:
                queued.append(_queue_case(court_worker, repo, body.skip_dynamic))
            except docket.DocketInputError as exc:
                log.warning("main: skipping malformed repo %r: %s", repo, exc)
    return {"case_ids": [q["case_id"] for q in queued], "queued": len(queued), "cases": queued}


@app.post("/api/docket/poll", status_code=202)
async def poll_docket() -> dict[str, Any]:
    court_worker = _worker()
    existing = {c.get("repo_slug") for c in store.all() if c.get("status") != "error"}
    queued: list[dict[str, Any]] = []
    skipped: list[str] = []
    invalid: list[str] = []
    for entry in archive.load_local_docket_queue():
        try:
            owner, name = docket.parse_repo_slug(entry)
        except docket.DocketInputError:
            invalid.append(entry)
            continue
        slug = f"{owner}/{name}".lower()
        if slug in existing:
            skipped.append(entry)
            continue
        queued.append(_queue_case(court_worker, f"{owner}/{name}", False))
        existing.add(slug)
    return {
        "case_ids": [q["case_id"] for q in queued],
        "queued": queued,
        "skipped": skipped,
        "invalid": invalid,
    }


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #
@app.get("/api/cases")
async def list_cases() -> dict[str, Any]:
    cases = [trial.case_summary(c) for c in store.all()]
    return {"cases": cases, "total": len(cases)}


@app.get("/api/cases/{case_id}")
async def get_case(case_id: str) -> dict[str, Any]:
    _case_or_404(case_id)
    record = store.snapshot(case_id) or {}
    record["stream_url"] = f"/api/cases/{case_id}/stream"
    record["archive_urls"] = [
        {"version": v.get("version"), **{k: (v.get("archive") or {}).get(k, "") for k in ("md_url", "pdf_url")}}
        for v in record.get("versions") or []
    ]
    return record


@app.get("/api/cases/{case_id}/mugshot.svg")
async def get_mugshot(case_id: str) -> Response:
    record = _case_or_404(case_id)
    defendant = record.get("defendant") or {}
    verdict = record.get("verdict") or {}
    seed = defendant.get("mugshot_seed") or docket.mugshot_seed(record.get("repo_slug") or case_id)
    charges: list[str] = []
    for c in verdict.get("charges") or []:
        charges += [str(c.get("id") or ""), str(c.get("title") or "")]
    svg = certificates.render_turkey_mugshot_svg(seed, case_id, charges, verdict.get("verdict") or "PENDING")
    return Response(
        svg,
        media_type="image/svg+xml",
        headers={
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
        },
    )


@app.get("/api/cases/{case_id}/stream")
async def stream_case(
    case_id: str,
    request: Request,
    last_event_id: str | None = Header(default=None),
) -> StreamingResponse:
    _case_or_404(case_id)
    court_worker = _worker()
    try:
        last = max(int(last_event_id or 0), 0)
    except ValueError:
        last = 0
    return StreamingResponse(
        court_worker.sse_stream(case_id, last_event_id=last, is_disconnected=request.is_disconnected),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# --------------------------------------------------------------------------- #
# Appeals
# --------------------------------------------------------------------------- #
class AppealRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rebuttal: str = Field(min_length=1, max_length=brain.REBUTTAL_MAX_CHARS)

    @field_validator("rebuttal")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("rebuttal must not be blank")
        return v.strip()


@app.post("/api/appeal/{case_id}", status_code=202)
async def appeal(case_id: str, body: AppealRequest) -> dict[str, Any]:
    record = _case_or_404(case_id)
    court_worker = _worker()
    if record.get("status") in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="case is still queued or running")
    if not record.get("verdict"):
        raise HTTPException(status_code=409, detail="case has no verdict to appeal")
    version = int(record.get("version") or 1) + 1
    now = utc_now()
    store.update(
        case_id,
        status="queued",
        job=f"appeal-v{version}",
        queued_at=now,
        pending_appeal={"rebuttal": body.rebuttal, "version": version, "requested_at": now},
        appeal_error=None,
    )
    court_worker.submit_appeal(case_id, body.rebuttal, version)
    return {**_links(case_id), "version": version, "previous_version": version - 1, "status": "queued"}


# --------------------------------------------------------------------------- #
# Archive on GitHub (never delete)
# --------------------------------------------------------------------------- #
def _require_admin(token: str | None) -> None:
    expected = os.environ.get(ADMIN_TOKEN_ENV) or ""
    if not expected or not token or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=403, detail="admin token required")


@app.post("/api/archive-github/{case_id}")
async def archive_on_github(
    case_id: str,
    request: Request,
    x_gobble_admin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_admin(x_gobble_admin)
    try:
        payload = await request.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict) or payload.get("confirm") is not True:
        raise HTTPException(status_code=400, detail='archiving requires the body {"confirm": true}')
    record = _case_or_404(case_id)
    defendant = record.get("defendant") or {}
    try:
        owner, name = docket.parse_repo_slug(defendant.get("full_name") or record["request"]["repo"])
    except docket.DocketInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        result = await gateway_call("github", f"repos/{owner}/{name}", method="PATCH", json={"archived": True})
    except (GatewayError, ConfigError) as exc:
        status = getattr(exc, "status_code", None)
        raise HTTPException(
            status_code=502, detail=f"GitHub did not archive {owner}/{name} (HTTP {status or 'error'})"
        ) from exc
    archived = bool(result.get("archived")) if isinstance(result, dict) else False
    store.update(case_id, github_archived=archived, github_archived_at=utc_now())
    return {"case_id": case_id, "repo": f"{owner}/{name}", "archived": archived}


def run() -> None:
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8080")))


if __name__ == "__main__":
    run()

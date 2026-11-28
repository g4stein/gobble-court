"""The Docket: GitHub connector for summoning defendants.

All calls go through ``gateway_call("github", ...)``; the Fly gateway injects
credentials, so no token ever touches this process or disk.

Connector failures never crash a trial: they are logged and a degraded result
(empty list, or a stub ``Defendant`` built from the slug) is returned instead.
Only malformed input raises (``DocketInputError``).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from court.config import ConfigError
from court.gateway import GatewayError, gateway_call
from court.telemetry import BudgetExceededError
from court.verdict import Defendant

log = logging.getLogger("court.docket")

README_MAX_BYTES = 4096

_OWNER = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
_REPO = r"[A-Za-z0-9._-]{1,100}"
_SLUG_RE = re.compile(rf"^(?P<owner>{_OWNER})/(?P<repo>{_REPO})$")
_URL_RE = re.compile(
    rf"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>{_OWNER})/(?P<repo>{_REPO}?)"
    r"(?:\.git)?(?:/.*)?$"
)
_USERNAME_RE = re.compile(rf"^{_OWNER}$")

_CONNECTOR_ERRORS = (ConfigError, GatewayError, BudgetExceededError, ValidationError, ValueError, KeyError, TypeError)


class DocketInputError(ValueError):
    """Raised when a username or repo slug/URL is malformed."""


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def parse_repo_slug(repo_url_or_slug: str) -> tuple[str, str]:
    """Return ``(owner, repo)`` from ``owner/repo`` or a github.com URL."""
    if not isinstance(repo_url_or_slug, str):
        raise DocketInputError("repo must be a string")
    candidate = repo_url_or_slug.strip().rstrip("/")
    match = _SLUG_RE.match(candidate) or _URL_RE.match(candidate)
    if not match:
        raise DocketInputError(f"not an owner/repo slug or github.com URL: {repo_url_or_slug!r}")
    owner, repo = match.group("owner"), match.group("repo")
    if repo.endswith(".git"):
        repo = repo[: -len(".git")]
    if not repo or repo in (".", ".."):
        raise DocketInputError(f"invalid repo name in {repo_url_or_slug!r}")
    return owner, repo


def mugshot_seed(full_name: str) -> str:
    """Deterministic 16-hex-char seed for the woodcut mugshot."""
    return hashlib.sha256(full_name.encode("utf-8")).hexdigest()[:16]


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def compute_days_idle(pushed_at: datetime | None, now: datetime | None = None) -> int | None:
    if pushed_at is None:
        return None
    now = now or datetime.now(timezone.utc)
    return max((now - pushed_at).days, 0)


def defendant_from_repo_json(data: dict[str, Any], now: datetime | None = None) -> Defendant:
    """Map a GitHub ``repo`` object to a ``Defendant``."""
    full_name = str(data["full_name"])
    owner = data.get("owner") or {}
    login = str(owner.get("login") or full_name.split("/", 1)[0])
    pushed_at = _parse_ts(data.get("pushed_at"))
    return Defendant(
        github_login=login,
        repo=str(data.get("name") or full_name.split("/", 1)[-1]),
        display_name=full_name,
        profile_url=owner.get("html_url") or f"https://github.com/{login}",
        full_name=full_name,
        html_url=data.get("html_url") or f"https://github.com/{full_name}",
        description=(data.get("description") or None),
        language=data.get("language") or None,
        stars=int(data.get("stargazers_count") or 0),
        archived=bool(data.get("archived", False)),
        pushed_at=pushed_at,
        days_idle=compute_days_idle(pushed_at, now),
        mugshot_seed=mugshot_seed(full_name),
    )


def stub_defendant(owner: str, repo: str) -> Defendant:
    full_name = f"{owner}/{repo}"
    return Defendant(
        github_login=owner,
        repo=repo,
        display_name=full_name,
        profile_url=f"https://github.com/{owner}",
        full_name=full_name,
        html_url=f"https://github.com/{full_name}",
        mugshot_seed=mugshot_seed(full_name),
    )


def decode_readme(payload: Any, max_bytes: int = README_MAX_BYTES) -> str:
    """Decode GitHub's base64 README payload, truncated on a UTF-8 boundary."""
    if not isinstance(payload, dict):
        return ""
    content = payload.get("content")
    if not isinstance(content, str) or not content:
        return ""
    if str(payload.get("encoding", "base64")).lower() != "base64":
        raw = content.encode("utf-8", errors="replace")
    else:
        try:
            raw = base64.b64decode(content, validate=False)
        except (binascii.Error, ValueError):
            return ""
    return raw[:max_bytes].decode("utf-8", errors="ignore")


# --------------------------------------------------------------------------- #
# Connector calls
# --------------------------------------------------------------------------- #
async def fetch_user_repos(username: str, limit: int = 12, *, now: datetime | None = None) -> list[Defendant]:
    """Return up to ``limit`` of ``username``'s stalest repos (least recently pushed first)."""
    if not isinstance(username, str) or not _USERNAME_RE.match(username.strip()):
        raise DocketInputError(f"invalid GitHub username: {username!r}")
    username = username.strip()
    limit = max(1, min(int(limit), 30))
    try:
        data = await gateway_call(
            "github", f"users/{username}/repos?sort=pushed&direction=asc&per_page=30"
        )
    except _CONNECTOR_ERRORS as exc:
        log.warning("docket: listing repos for %s failed: %s", username, exc)
        return []
    if not isinstance(data, list):
        log.warning("docket: unexpected repos payload for %s: %s", username, type(data).__name__)
        return []

    defendants: list[Defendant] = []
    for item in data:
        if not isinstance(item, dict) or item.get("fork"):
            continue
        try:
            defendants.append(defendant_from_repo_json(item, now))
        except _CONNECTOR_ERRORS as exc:
            log.warning("docket: skipping malformed repo entry: %s", exc)
        if len(defendants) >= limit:
            break
    return defendants


async def fetch_single_repo(
    repo_url_or_slug: str, *, now: datetime | None = None
) -> tuple[Defendant, str]:
    """Return ``(Defendant, readme_snippet)``; degrades to a stub and ``""`` on errors."""
    owner, repo = parse_repo_slug(repo_url_or_slug)
    try:
        data = await gateway_call("github", f"repos/{owner}/{repo}")
        defendant = defendant_from_repo_json(data, now)
    except _CONNECTOR_ERRORS as exc:
        log.warning("docket: fetching %s/%s failed, using stub defendant: %s", owner, repo, exc)
        defendant = stub_defendant(owner, repo)

    full_name = defendant.full_name or f"{owner}/{repo}"
    try:
        readme = decode_readme(await gateway_call("github", f"repos/{full_name}/readme"))
    except _CONNECTOR_ERRORS as exc:
        log.info("docket: no README for %s: %s", full_name, exc)
        readme = ""
    return defendant, readme

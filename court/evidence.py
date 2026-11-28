"""The Evidence Locker: Apify Google Search connector.

Starts one budget-capped ``apify~google-search-scraper`` run per defendant via
``gateway_call("apify", ...)``, waits briefly for it, then converts organic
search results into ``Evidence`` exhibits with real URLs and snippets.

Any connector failure (budget exhausted, gateway error, malformed payload) is
logged and yields ``[]`` so the trial continues without web evidence.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from pydantic import ValidationError

from court.config import ConfigError, get_settings
from court.gateway import GatewayError, gateway_call
from court.telemetry import BudgetExceededError
from court.verdict import Defendant, Evidence

log = logging.getLogger("court.evidence")

ACTOR_ID = "apify~google-search-scraper"
WAIT_FOR_FINISH_S = 45
DATASET_LIMIT = 10
MAX_QUERIES = 4
MAX_EVIDENCE = 10
POLL_ATTEMPTS = 3
POLL_INTERVAL_S = 3.0
EXCERPT_MAX = 400

_RUNNING_STATES = frozenset({"READY", "RUNNING"})
_QUERY_UNSAFE = re.compile(r'["\n\r\t]+')
# Commands inside lifecycle scripts that are worth a targeted search.
_SUSPICIOUS_TOKENS = (
    "curl", "wget", "powershell", "bash", "sh", "node", "python", "eval", "exec",
    "os.system", "subprocess", "base64", "nc", "chmod",
)
_CONNECTOR_ERRORS = (ConfigError, GatewayError, BudgetExceededError, ValidationError, ValueError, KeyError, TypeError)


def _clean(term: str) -> str:
    return _QUERY_UNSAFE.sub(" ", term).strip()


def _script_query(name: str, script: str) -> str | None:
    """Turn ``package.json:postinstall: curl x | sh`` into a targeted search query."""
    parts = script.split(":", 2)
    hook = parts[1].strip() if len(parts) >= 2 else script.strip()
    body = parts[2] if len(parts) == 3 else ""
    tokens = re.findall(r"[A-Za-z0-9_.]+", body.lower())
    hits = [t for t in _SUSPICIOUS_TOKENS if t in tokens][:2]
    hook = _clean(hook)[:40]
    if not hook:
        return None
    suffix = " ".join(hits) if hits else "malicious"
    return f'"{name}" {hook} {suffix} install script'


def build_queries(defendant: Defendant, lifecycle_scripts: list[str]) -> list[str]:
    """Targeted queries for deprecation, CVEs, advisories and suspicious install scripts."""
    full_name = _clean(defendant.full_name or f"{defendant.github_login}/{defendant.repo or ''}").strip("/")
    name = _clean(defendant.repo or full_name.split("/")[-1])
    queries = [
        f'"{full_name}" deprecated OR unmaintained OR abandoned',
        f'"{name}" CVE OR vulnerability',
        f'"{full_name}" GHSA OR "security advisory"',
    ]
    for script in lifecycle_scripts or []:
        if len(queries) >= MAX_QUERIES:
            break
        q = _script_query(name, str(script))
        if q and q not in queries:
            queries.append(q)
    return queries[:MAX_QUERIES]


def evidence_from_dataset(items: Any, start_index: int = 1, max_items: int = MAX_EVIDENCE) -> list[Evidence]:
    """Flatten Google Search scraper pages into deduplicated ``Evidence`` exhibits."""
    if not isinstance(items, list):
        return []
    seen: set[str] = set()
    exhibits: list[Evidence] = []
    for page in items:
        if not isinstance(page, dict):
            continue
        term = ""
        sq = page.get("searchQuery")
        if isinstance(sq, dict):
            term = str(sq.get("term") or "")
        for result in page.get("organicResults") or []:
            if not isinstance(result, dict):
                continue
            url = str(result.get("url") or "").strip()
            title = str(result.get("title") or "").strip()
            if not url.lower().startswith(("http://", "https://")) or not title or url in seen:
                continue
            seen.add(url)
            snippet = str(result.get("description") or result.get("snippet") or "").strip()
            excerpt = snippet[:EXCERPT_MAX]
            if term:
                excerpt = f"{excerpt} [query: {term}]".strip()
            try:
                exhibits.append(
                    Evidence(
                        id=f"W{start_index + len(exhibits)}",
                        source="apify",
                        title=title[:200],
                        excerpt=excerpt,
                        url=url,
                    )
                )
            except ValidationError as exc:
                log.debug("evidence: skipping invalid result %s: %s", url, exc)
                continue
            if len(exhibits) >= max_items:
                return exhibits
    return exhibits


async def _await_run(run: dict[str, Any]) -> dict[str, Any]:
    """Poll ``actor-runs/{id}`` briefly while the run is still going."""
    for _ in range(POLL_ATTEMPTS):
        if run.get("status") not in _RUNNING_STATES:
            break
        await asyncio.sleep(POLL_INTERVAL_S)
        try:
            polled = await gateway_call("apify", f"v2/actor-runs/{run['id']}")
        except GatewayError as exc:
            log.warning("evidence: polling run %s failed: %s", run.get("id"), exc)
            break
        run = (polled or {}).get("data") or run
    return run


async def gather_web_evidence(defendant: Defendant, lifecycle_scripts: list[str]) -> list[Evidence]:
    """Search the web for incriminating evidence about ``defendant``. Never raises."""
    try:
        queries = build_queries(defendant, lifecycle_scripts)
        cap = get_settings().budget_caps["apify_runs_max"]
        started = await gateway_call(
            "apify",
            f"v2/actors/{ACTOR_ID}/runs?waitForFinish={WAIT_FOR_FINISH_S}",
            "POST",
            json={"queries": "\n".join(queries), "maxPagesPerQuery": 1},
            budget_bucket="apify",
            budget_limit=cap,
            timeout_s=WAIT_FOR_FINISH_S + 15,
        )
        run = (started or {}).get("data") or {}
        if not run.get("id"):
            log.warning("evidence: Apify run response had no id")
            return []
        run = await _await_run(run)
        dataset_id = run.get("defaultDatasetId")
        if not dataset_id:
            log.warning("evidence: Apify run %s has no dataset", run.get("id"))
            return []
        if run.get("status") in _RUNNING_STATES:
            log.info("evidence: run %s still %s, reading partial dataset", run["id"], run["status"])
        items = await gateway_call("apify", f"v2/datasets/{dataset_id}/items?limit={DATASET_LIMIT}")
        return evidence_from_dataset(items)
    except BudgetExceededError as exc:
        log.warning("evidence: Apify budget exhausted, no web evidence: %s", exc)
    except _CONNECTOR_ERRORS as exc:
        log.warning("evidence: Apify search failed, no web evidence: %s", exc)
    except Exception as exc:  # noqa: BLE001 - a connector must never crash the trial
        log.exception("evidence: unexpected failure: %s", exc)
    return []

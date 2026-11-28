"""Case Law: Pinecone precedent store with honest fallbacks.

Retrieval tiers, tried in order:

1. **Integrated index** (index has an ``embed`` config): records upsert/search
   in namespace ``case-law``, then ``POST rerank`` (budget-capped).
2. **Standard vector index**: embeddings from local Ollama
   (``http://localhost:11434/api/embed``), then ``vectors/upsert`` / ``query``.
3. **SQLite fallback**: token overlap against the ``cases`` table in
   ``data/hud.db``. It only knows case ids, defendants, verdicts and charge
   counts, and its summaries say exactly that.

Every Pinecone call goes through ``gateway_call("pinecone", ...)``; Fly routes
data-plane calls by index name under ``indexes/{index_name}/...``. The index is
never created from here (Fly's connector does not allow ``POST indexes``).
Nothing in this module raises on connector failure.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from court import telemetry
from court.config import ConfigError, get_settings
from court.gateway import GatewayError, gateway_call
from court.telemetry import BudgetExceededError
from court.verdict import PrecedentCite, Verdict

log = logging.getLogger("court.precedent")

NAMESPACE = "case-law"
RERANK_MODEL = "bge-reranker-v2-m3"
PINECONE_API_VERSION = "2025-04"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
OLLAMA_EMBED_MODEL = os.environ.get("GOBBLE_EMBED_MODEL", "nomic-embed-text")
TOP_K_MAX = 20
SUMMARY_MAX = 600

IndexKind = Literal["integrated", "vector", "missing"]

_HEADERS = {"X-Pinecone-API-Version": PINECONE_API_VERSION}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONNECTOR_ERRORS = (ConfigError, GatewayError, ValidationError, ValueError, KeyError, TypeError)

# Cached result of ``GET indexes`` for this process (only cached on success).
_index_info: dict[str, Any] | None = None


def reset_index_cache() -> None:
    global _index_info
    _index_info = None


def _index_name() -> str:
    return get_settings().pinecone_index_name


# --------------------------------------------------------------------------- #
# Index discovery
# --------------------------------------------------------------------------- #
async def describe_index() -> dict[str, Any]:
    """Return ``{"kind": IndexKind, "dimension": int | None, "text_field": str}``."""
    global _index_info
    if _index_info is not None:
        return _index_info
    name = _index_name()
    try:
        payload = await gateway_call("pinecone", "indexes", headers=_HEADERS)
    except _CONNECTOR_ERRORS as exc:
        log.warning("precedent: GET indexes failed: %s", exc)
        return {"kind": "missing", "dimension": None, "text_field": "chunk_text"}

    indexes = payload.get("indexes", []) if isinstance(payload, dict) else []
    match = next((i for i in indexes if isinstance(i, dict) and i.get("name") == name), None)
    if match is None:
        log.warning("precedent: Pinecone index %r not found; using SQLite fallback", name)
        info: dict[str, Any] = {"kind": "missing", "dimension": None, "text_field": "chunk_text"}
    elif isinstance(match.get("embed"), dict):
        field_map = match["embed"].get("field_map") or {}
        info = {
            "kind": "integrated",
            "dimension": match.get("dimension"),
            "text_field": str(field_map.get("text") or "chunk_text"),
        }
    else:
        info = {"kind": "vector", "dimension": match.get("dimension"), "text_field": "chunk_text"}
    _index_info = info
    return info


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def precedent_summary(verdict: Verdict) -> str:
    d = verdict.defendant
    who = d.full_name or (f"{d.github_login}/{d.repo}" if d.repo else d.github_login)
    charges = "; ".join(c.title for c in verdict.charges) or "no charges"
    text = f"{verdict.verdict} · {who} · charges: {charges} · uncle: {verdict.uncle_remark}"
    return text[:SUMMARY_MAX]


def _record_fields(verdict: Verdict) -> dict[str, Any]:
    d = verdict.defendant
    return {
        "case_id": verdict.case_id,
        "verdict": verdict.verdict,
        "defendant": d.full_name or d.github_login,
        "charges": len(verdict.charges),
        "version": verdict.version,
    }


def _cite(case_id: Any, score: Any, summary: Any, verdict: Any) -> PrecedentCite | None:
    try:
        return PrecedentCite(
            case_id=str(case_id),
            score=float(score or 0.0),
            summary=str(summary or "")[:SUMMARY_MAX],
            verdict=verdict if verdict in ("PARDON", "ROAST") else None,
        )
    except (ValidationError, ValueError, TypeError):
        return None


async def embed_text(text: str) -> list[float] | None:
    """Local Ollama embedding (not an external API, so no gateway). ``None`` on failure."""
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(OLLAMA_EMBED_URL, json={"model": OLLAMA_EMBED_MODEL, "input": text})
            resp.raise_for_status()
            vectors = resp.json().get("embeddings") or []
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        log.warning("precedent: Ollama embedding failed: %s", exc)
        return None
    if not vectors or not isinstance(vectors[0], list) or not vectors[0]:
        return None
    return [float(v) for v in vectors[0]]


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}


def sqlite_precedents(query_text: str, top_k: int = 3) -> list[PrecedentCite]:
    """Token-overlap search over the HUD ``cases`` table."""
    q = _tokens(query_text)
    if not q:
        return []
    try:
        conn = telemetry._connect()
        try:
            rows = conn.execute(
                "SELECT case_id, defendant, verdict, charges_total FROM cases"
            ).fetchall()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - fallback of last resort must not raise
        log.warning("precedent: SQLite fallback unavailable: %s", exc)
        return []

    scored: list[tuple[float, PrecedentCite]] = []
    for row in rows:
        overlap = q & (_tokens(str(row["defendant"])) | _tokens(str(row["case_id"])))
        if not overlap:
            continue
        score = round(len(overlap) / len(q), 4)
        verdict = row["verdict"] or "UNDECIDED"
        summary = f"{verdict} · {row['defendant']} · {int(row['charges_total'] or 0)} charges"
        cite = _cite(row["case_id"], score, summary, row["verdict"])
        if cite:
            scored.append((score, cite))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [c for _, c in scored[:top_k]]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
async def upsert_precedent(verdict: Verdict) -> bool:
    """Store ``verdict`` as case law. Returns ``False`` (never raises) if Pinecone is unavailable.

    The SQLite fallback reads the ``cases`` table, which ``telemetry.record_case``
    populates for every trial, so nothing extra is written here when Pinecone is down.
    """
    try:
        info = await describe_index()
        name = _index_name()
        summary = precedent_summary(verdict)
        fields = _record_fields(verdict)
        record_id = f"{verdict.case_id}-v{verdict.version}"

        if info["kind"] == "integrated":
            record = {"_id": record_id, info["text_field"]: summary, **fields}
            await gateway_call(
                "pinecone",
                f"indexes/{name}/records/namespaces/{NAMESPACE}/upsert",
                "POST",
                content=json.dumps(record) + "\n",
                headers={**_HEADERS, "Content-Type": "application/x-ndjson"},
            )
            return True

        if info["kind"] == "vector":
            vector = await embed_text(summary)
            if vector is None or (info["dimension"] and len(vector) != info["dimension"]):
                log.warning("precedent: no usable embedding for %s; skipping upsert", record_id)
                return False
            await gateway_call(
                "pinecone",
                f"indexes/{name}/vectors/upsert",
                "POST",
                json={
                    "namespace": NAMESPACE,
                    "vectors": [{"id": record_id, "values": vector, "metadata": {**fields, "summary": summary}}],
                },
                headers=_HEADERS,
            )
            return True
    except _CONNECTOR_ERRORS as exc:
        log.warning("precedent: upsert of %s failed: %s", verdict.case_id, exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("precedent: unexpected upsert failure: %s", exc)
    return False


async def _search_integrated(name: str, text_field: str, query_text: str, top_k: int) -> list[PrecedentCite]:
    fetch_k = min(top_k * 3, TOP_K_MAX)
    payload = await gateway_call(
        "pinecone",
        f"indexes/{name}/records/namespaces/{NAMESPACE}/search",
        "POST",
        json={
            "query": {"inputs": {"text": query_text}, "top_k": fetch_k},
            "fields": [text_field, "case_id", "verdict", "defendant", "charges"],
        },
        headers=_HEADERS,
    )
    hits = ((payload or {}).get("result") or {}).get("hits") or []
    candidates: list[dict[str, Any]] = []
    for hit in hits:
        f = hit.get("fields") or {}
        candidates.append(
            {
                "case_id": f.get("case_id") or hit.get("_id"),
                "score": hit.get("_score", 0.0),
                "summary": f.get(text_field, ""),
                "verdict": f.get("verdict"),
            }
        )
    candidates = await _rerank(query_text, candidates, top_k)
    cites = [_cite(c["case_id"], c["score"], c["summary"], c["verdict"]) for c in candidates[:top_k]]
    return [c for c in cites if c]


async def _rerank(query_text: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rerank with Pinecone; on budget exhaustion or error keep the original order."""
    if len(candidates) < 2:
        return candidates
    try:
        payload = await gateway_call(
            "pinecone",
            "rerank",
            "POST",
            json={
                "model": RERANK_MODEL,
                "query": query_text,
                "documents": [{"id": str(i), "text": str(c["summary"])} for i, c in enumerate(candidates)],
                "top_n": min(top_k, len(candidates)),
                "rank_fields": ["text"],
                "return_documents": False,
            },
            headers=_HEADERS,
            budget_bucket="pinecone_rerank",
            budget_limit=get_settings().budget_caps["pinecone_reranks_max"],
        )
        ranked = []
        for item in (payload or {}).get("data") or []:
            idx = int(item["index"])
            if 0 <= idx < len(candidates):
                ranked.append({**candidates[idx], "score": float(item.get("score", 0.0))})
        return ranked or candidates
    except BudgetExceededError as exc:
        log.info("precedent: rerank budget exhausted, keeping search order: %s", exc)
    except _CONNECTOR_ERRORS as exc:
        log.warning("precedent: rerank failed, keeping search order: %s", exc)
    return candidates


async def _search_vectors(name: str, dimension: Any, query_text: str, top_k: int) -> list[PrecedentCite] | None:
    vector = await embed_text(query_text)
    if vector is None or (dimension and len(vector) != dimension):
        return None
    payload = await gateway_call(
        "pinecone",
        f"indexes/{name}/query",
        "POST",
        json={"namespace": NAMESPACE, "vector": vector, "topK": top_k, "includeMetadata": True},
        headers=_HEADERS,
    )
    cites = []
    for m in (payload or {}).get("matches") or []:
        meta = m.get("metadata") or {}
        cites.append(_cite(meta.get("case_id") or m.get("id"), m.get("score"), meta.get("summary"), meta.get("verdict")))
    return [c for c in cites if c]


async def find_precedents(query_text: str, top_k: int = 3) -> list[PrecedentCite]:
    """Return up to ``top_k`` precedents. Falls back to SQLite; never raises."""
    top_k = max(1, min(int(top_k), TOP_K_MAX))
    query_text = (query_text or "").strip()
    if not query_text:
        return []
    try:
        info = await describe_index()
        name = _index_name()
        if info["kind"] == "integrated":
            return await _search_integrated(name, info["text_field"], query_text, top_k)
        if info["kind"] == "vector":
            result = await _search_vectors(name, info["dimension"], query_text, top_k)
            if result is not None:
                return result
            log.warning("precedent: no usable embedding; using SQLite fallback")
    except _CONNECTOR_ERRORS as exc:
        log.warning("precedent: Pinecone search failed, using SQLite fallback: %s", exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("precedent: unexpected search failure, using SQLite fallback: %s", exc)
    return sqlite_precedents(query_text, top_k)

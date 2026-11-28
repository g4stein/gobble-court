"""The courtroom: full case pipeline, appeals, and persistent case state.

Pipeline (each step reports through ``on_event({"type": ..., "data": {...}})``):

1. ``docket.fetch_single_repo`` -> defendant + README -> exhibits ``G1``, ``G2``.
2. ``detonate.detonate_repo`` on ``gobble-stunt`` -> exhibits ``D1``... (chamber
   summary, lifecycle scripts, egress attempts, stray writes, TODO count).
3. ``evidence.gather_web_evidence`` -> exhibits ``W1``...
4. ``precedent.find_precedents`` (Pinecone, SQLite fallback).
5. ``system1.evaluate_system1`` -> route.
6. Rubric (Ollama), Prosecution, Defense, Judge (``Verdict``), Weird Uncle.
7. ``archive.archive_case_artifacts``, ``precedent.upsert_precedent``,
   ``telemetry.record_case``.

Case state lives in ``data/cases/{case_id}.json`` (atomic writes), so cases
survive a Sprite sleep or restart. All mutations go through ``CaseStore``.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from court import archive, brain, checkpoints, config, detonate, docket, evidence, precedent, system1, telemetry, uncle
from court.brain import CaseFile
from court.verdict import Defendant, DetonationReport, Evidence, PrecedentCite, System1Gate, Verdict

log = logging.getLogger("court.trial")

CASES_DIR: Path = config.DATA_DIR / "cases"
CASE_ID_RE = re.compile(r"^GC-[A-Za-z0-9-]{1,56}$")
MAX_LIFECYCLE_EXHIBITS = 5
MAX_EGRESS_EXHIBITS = 5
README_EXCERPT_CHARS = 600

ACTIVE_STATUSES = frozenset({"queued", "running"})

OnEvent = Callable[[dict[str, Any]], Any] | None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_case_id() -> str:
    return f"GC-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(3)}"


def valid_case_id(case_id: str) -> bool:
    return isinstance(case_id, str) and bool(CASE_ID_RE.match(case_id))


def mugshot_url(case_id: str) -> str:
    return f"/api/cases/{case_id}/mugshot.svg"


# --------------------------------------------------------------------------- #
# Persistent case store
# --------------------------------------------------------------------------- #
class CaseStore:
    """In-memory cache of case records backed by one JSON file per case."""

    def __init__(self) -> None:
        self._cases: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._loaded_from: Path | None = None

    @property
    def directory(self) -> Path:
        return CASES_DIR

    def _ensure_loaded(self) -> None:
        directory = self.directory
        if self._loaded_from == directory:
            return
        self._cases = {}
        self._loaded_from = directory
        if not directory.is_dir():
            return
        for path in directory.glob("GC-*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                log.warning("trial: skipping unreadable case file %s: %s", path, exc)
                continue
            if isinstance(record, dict) and valid_case_id(str(record.get("case_id"))):
                self._cases[record["case_id"]] = record

    def reset(self) -> None:
        with self._lock:
            self._cases = {}
            self._loaded_from = None

    def get(self, case_id: str) -> dict[str, Any] | None:
        if not valid_case_id(case_id):
            return None
        with self._lock:
            self._ensure_loaded()
            return self._cases.get(case_id)

    def snapshot(self, case_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self.get(case_id)
            return copy.deepcopy(record) if record is not None else None

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_loaded()
            return sorted(self._cases.values(), key=lambda c: c.get("created_at", ""), reverse=True)

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded()
            self._cases[record["case_id"]] = record
            self.save(record["case_id"])
            return record

    def update(self, case_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get(case_id)
            if record is None:
                raise KeyError(case_id)
            record.update(fields)
            self.save(case_id)
            return record

    def append_event(self, case_id: str, event_type: str, data: dict[str, Any] | None, job: str | None) -> dict[str, Any] | None:
        """Append a sequenced event to the case history and persist it."""
        with self._lock:
            record = self.get(case_id)
            if record is None:
                return None
            events = record.setdefault("events", [])
            seq = int(record.get("event_seq") or len(events)) + 1
            event = {
                "seq": seq,
                "type": event_type,
                "case_id": case_id,
                "job": job,
                "ts": utc_now(),
                "data": data or {},
            }
            events.append(event)
            record["event_seq"] = seq
            self.save(case_id)
            return event

    def save(self, case_id: str) -> None:
        with self._lock:
            record = self._cases[case_id]
            record["updated_at"] = utc_now()
            directory = self.directory
            directory.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(record, indent=1, default=str)
            fd, tmp = tempfile.mkstemp(prefix=f".{case_id}.", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp, directory / f"{case_id}.json")
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise


store = CaseStore()


def new_case_record(repo: str, *, skip_dynamic: bool = False, case_id: str | None = None) -> dict[str, Any]:
    owner, name = docket.parse_repo_slug(repo)
    case_id = case_id or new_case_id()
    now = utc_now()
    return {
        "case_id": case_id,
        "status": "queued",
        "job": "trial",
        "created_at": now,
        "updated_at": now,
        "queued_at": now,
        "request": {"repo": f"{owner}/{name}", "skip_dynamic": bool(skip_dynamic)},
        "repo_slug": f"{owner}/{name}".lower(),
        "defendant": None,
        "evidence": [],
        "exhibit_kinds": {},
        "detonation": None,
        "system1": None,
        "precedents": [],
        "verdict": None,
        "version": 0,
        "versions": [],
        "pending_appeal": None,
        "archive": {},
        "mugshot_url": mugshot_url(case_id),
        "github_archived": False,
        "events": [],
        "error": None,
        "appeal_error": None,
    }


def case_summary(record: dict[str, Any]) -> dict[str, Any]:
    verdict = record.get("verdict") or {}
    gate = (record.get("system1") or {}).get("gate") or {}
    return {
        "case_id": record["case_id"],
        "status": record.get("status"),
        "repo": (record.get("request") or {}).get("repo"),
        "verdict": verdict.get("verdict"),
        "model_reported_confidence": verdict.get("model_reported_confidence"),
        "version": record.get("version", 0),
        "risk_score": gate.get("risk_score"),
        "route": gate.get("route"),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "mugshot_url": record.get("mugshot_url"),
        "archive": record.get("archive") or {},
        "error": record.get("error"),
    }


# --------------------------------------------------------------------------- #
# Exhibit builders
# --------------------------------------------------------------------------- #
def build_base_exhibits(defendant: Defendant, readme: str) -> tuple[list[Evidence], dict[str, str]]:
    full_name = defendant.full_name or f"{defendant.github_login}/{defendant.repo or ''}".rstrip("/")
    url = defendant.html_url or f"https://github.com/{full_name}"
    pushed = defendant.pushed_at.date().isoformat() if defendant.pushed_at else "unknown"
    idle = "unknown" if defendant.days_idle is None else str(defendant.days_idle)
    meta = (
        f"Last push {pushed} ({idle} days idle); {defendant.stars} star(s); language "
        f"{defendant.language or 'unknown'}; archived: {'yes' if defendant.archived else 'no'}."
    )
    if defendant.description:
        meta += f" Description: {defendant.description[:200]}"
    exhibits = [Evidence(id="G1", source="github", title=f"Repository record: {full_name}", excerpt=meta, url=url)]
    snippet = " ".join(readme.split())[:README_EXCERPT_CHARS]
    exhibits.append(
        Evidence(
            id="G2",
            source="github",
            title="README excerpt" if snippet else "No README retrieved",
            excerpt=snippet,
            url=f"{url}#readme",
        )
    )
    return exhibits, {"G1": "repo_meta", "G2": "readme"}


def _script_url(repo_url: str | None, script: str) -> str | None:
    if not repo_url:
        return None
    filename = script.split(":", 1)[0]
    if filename in ("package.json", "setup.py"):
        return f"{repo_url}/blob/HEAD/{filename}"
    return repo_url


def build_detonation_exhibits(report: DetonationReport | None, repo_url: str | None) -> tuple[list[Evidence], dict[str, str]]:
    if report is None:
        return [], {}
    exhibits: list[Evidence] = []
    kinds: dict[str, str] = {}

    def add(kind: str, title: str, excerpt: str, url: str | None = None) -> None:
        eid = f"D{len(exhibits) + 1}"
        exhibits.append(Evidence(id=eid, source="detonation", title=title[:200], excerpt=excerpt[:600], url=url))
        kinds[eid] = kind

    summary = (
        f"Sprite {report.sprite_name}; ecosystem {report.ecosystem}; exit code {report.exit_code}; "
        f"trace mode {report.trace_mode}; network isolated: {'yes' if report.network_isolated else 'no'}; "
        f"checkpoint {report.checkpoint_id or 'none'} restored: {'yes' if report.checkpoint_restored else 'no'}; "
        f"{len(report.lifecycle_scripts)} lifecycle script(s), {len(report.egress_attempts)} egress attempt(s), "
        f"{len(report.unexpected_writes)} stray write(s)."
    )
    if report.errors:
        summary += " Chamber notes: " + "; ".join(report.errors)[:250]
    add("chamber", "Detonation chamber report", summary, repo_url)

    for script in report.lifecycle_scripts[:MAX_LIFECYCLE_EXHIBITS]:
        add("lifecycle", f"Install hook: {script[:150]}", script, _script_url(repo_url, script))
    for attempt in report.egress_attempts[:MAX_EGRESS_EXHIBITS]:
        port = attempt.port if attempt.port is not None else "?"
        add(
            "egress",
            f"Outbound connect to {attempt.ip}:{port}",
            f"{attempt.family} connect() during install, result {attempt.result or '?'}, seen {attempt.count}x (strace).",
        )
    if report.unexpected_writes:
        n = len(report.unexpected_writes)
        add("writes", f"{n} file(s) written outside the trial directory", "\n".join(report.unexpected_writes[:10]))
    if report.todo_shame_count > 0:
        add(
            "todo",
            f"{report.todo_shame_count} TODO/FIXME/HACK/XXX markers",
            f"grep counted {report.todo_shame_count} TODO/FIXME/HACK/XXX lines in the cloned tree.",
            repo_url,
        )
    return exhibits, kinds


def precedent_query(defendant: Defendant, report: DetonationReport | None, exhibits: list[Evidence]) -> str:
    parts = [defendant.full_name or defendant.github_login, defendant.repo or "", defendant.language or ""]
    if defendant.description:
        parts.append(defendant.description[:150])
    if report is not None:
        parts += [s.split(":")[1] for s in report.lifecycle_scripts if ":" in s][:3]
        if report.egress_attempts:
            parts.append("egress")
    if any(system1.mentions_security_issue(e) for e in exhibits):
        parts.append("CVE vulnerability")
    return " ".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------- #
# Event helpers
# --------------------------------------------------------------------------- #
async def _call(on_event: OnEvent, event_type: str, **data: Any) -> None:
    if on_event is None:
        return
    result = on_event({"type": event_type, "data": data})
    if inspect.isawaitable(result):
        await result


_DETONATION_STEP_EVENTS = {
    "checkpoint_created": "CHECKPOINT_CREATED",
    "restored": "CHECKPOINT_RESTORED",
    "restore_failed": "CHECKPOINT_RESTORED",
}


def _detonation_forwarder(on_event: OnEvent) -> Callable[[dict[str, Any]], Any]:
    async def forward(raw: dict[str, Any]) -> None:
        step = str(raw.get("step") or "")
        event_type = _DETONATION_STEP_EVENTS.get(step, "DETONATING")
        data = dict(raw)
        if step == "restore_failed":
            data.setdefault("restored", False)
        await _call(on_event, event_type, **data)

    return forward


# --------------------------------------------------------------------------- #
# Case-file (de)serialisation
# --------------------------------------------------------------------------- #
def case_file_from_record(record: dict[str, Any], *, rebuttal: str | None = None, version: int = 1) -> CaseFile:
    s1 = record.get("system1") or {}
    return CaseFile(
        case_id=record["case_id"],
        defendant=Defendant.model_validate(record["defendant"]),
        evidence=[Evidence.model_validate(e) for e in record.get("evidence") or []],
        exhibit_kinds=dict(record.get("exhibit_kinds") or {}),
        detonation=DetonationReport.model_validate(record["detonation"]) if record.get("detonation") else None,
        gate=System1Gate.model_validate(s1["gate"]) if s1.get("gate") else None,
        signals=dict(s1.get("raw_signals") or {}),
        precedents=[PrecedentCite.model_validate(p) for p in record.get("precedents") or []],
        rebuttal=rebuttal,
        version=version,
    )


def _dump(model: Any) -> Any:
    return model.model_dump(mode="json") if model is not None else None


# --------------------------------------------------------------------------- #
# Deliberation (shared by trials and appeals)
# --------------------------------------------------------------------------- #
async def deliberate(case_id: str, case: CaseFile, on_event: OnEvent = None) -> Verdict:
    await _call(on_event, "DELIBERATING", stage="rubric", version=case.version, route=case.route)
    rubric = await brain.tag_rubric(case)
    await _call(on_event, "DELIBERATING", stage="rubric_done", engine=rubric["engine"], tags=rubric["tags"])

    prosecution = await brain.prosecute(case, rubric)
    await _call(on_event, "DELIBERATING", stage="prosecution", engine=prosecution.engine, text=prosecution.text)

    defense = await brain.defend(case, prosecution.text)
    await _call(on_event, "DELIBERATING", stage="defense", engine=defense.engine, text=defense.text)

    ruling = await brain.judge(case, prosecution.text, defense.text, rubric)
    await _call(
        on_event,
        "DELIBERATING",
        stage="judge",
        engine=ruling.engine,
        schema_valid=ruling.schema_valid,
        attempts=ruling.attempts,
        ruling=ruling.ruling,
        overridden=ruling.overridden,
    )

    remark = await uncle.weird_uncle_remark(case, ruling.verdict, ruling.charges)
    verdict = brain.validate_verdict(
        case, ruling.verdict, ruling.confidence, ruling.charges, prosecution.text, defense.text, remark.text
    )
    await _call(
        on_event,
        "VERDICT_STAMPED",
        version=case.version,
        verdict=verdict.verdict,
        model_reported_confidence=verdict.model_reported_confidence,
        charges=[c.model_dump(mode="json") for c in verdict.charges],
        uncle_remark=verdict.uncle_remark,
        uncle_exhibit=remark.exhibit_id,
        schema_valid=ruling.schema_valid,
        mugshot_url=mugshot_url(case_id),
    )

    artifacts = archive.archive_case_artifacts(verdict)
    verdict = verdict.model_copy(
        update={
            "archive_pdf_path": artifacts.get("pdf_path") or None,
            "archive_md_path": artifacts.get("md_path") or None,
        }
    )
    upserted = await precedent.upsert_precedent(verdict)
    charges_with_evidence = sum(1 for c in verdict.charges if c.exhibit_refs)
    try:
        telemetry.record_case(
            case_id=verdict.case_id,
            defendant=case.full_name,
            verdict=verdict.verdict,
            charges_total=len(verdict.charges),
            charges_with_evidence=charges_with_evidence,
            schema_valid=ruling.schema_valid,
            version=verdict.version,
            archive_pdf_path=verdict.archive_pdf_path,
            archive_md_path=verdict.archive_md_path,
        )
    except Exception as exc:  # noqa: BLE001 - HUD telemetry must not lose a stamped verdict
        log.error("trial: telemetry.record_case failed for %s: %s", case_id, exc)

    archive_info = {k: artifacts.get(k, "") for k in ("md_url", "pdf_url", "md_path", "pdf_path")}
    record = store.get(case_id)
    if record is not None:
        entry = {
            "version": verdict.version,
            "verdict": _dump(verdict),
            "rebuttal": case.rebuttal,
            "archive": archive_info,
            "schema_valid": ruling.schema_valid,
            "judge_ruling": ruling.ruling,
            "judge_errors": ruling.errors,
            "overridden": ruling.overridden,
            "engines": {
                "rubric": rubric["engine"],
                "prosecution": prosecution.engine,
                "defense": defense.engine,
                "judge": ruling.engine,
                "uncle": remark.engine,
            },
            "rubric": rubric,
            "uncle_exhibit": remark.exhibit_id,
            "precedent_upserted": upserted,
            "created_at": utc_now(),
        }
        versions = [v for v in record.get("versions") or [] if v.get("version") != verdict.version]
        store.update(
            case_id,
            verdict=_dump(verdict),
            version=verdict.version,
            versions=versions + [entry],
            archive=archive_info,
        )

    await _call(
        on_event,
        "ARCHIVED",
        version=verdict.version,
        md_url=archive_info["md_url"],
        pdf_url=archive_info["pdf_url"],
        mugshot_url=mugshot_url(case_id),
        precedent_upserted=upserted,
    )
    return verdict


# --------------------------------------------------------------------------- #
# Full trial
# --------------------------------------------------------------------------- #
async def run_trial(case_id: str, on_event: OnEvent = None) -> Verdict:
    record = store.get(case_id)
    if record is None:
        raise KeyError(f"unknown case {case_id}")
    request = record["request"]

    # 1. Docket.
    defendant, readme = await docket.fetch_single_repo(request["repo"])
    exhibits, kinds = build_base_exhibits(defendant, readme)
    store.update(case_id, defendant=_dump(defendant), evidence=[_dump(e) for e in exhibits], exhibit_kinds=kinds)
    await _call(
        on_event,
        "DOCKET_LOADED",
        defendant=_dump(defendant),
        exhibits=[_dump(e) for e in exhibits],
        readme_chars=len(readme),
    )

    # 2. Detonation chamber (remote gobble-stunt only).
    owner, name = docket.parse_repo_slug(defendant.full_name or request["repo"])
    repo_url = f"https://github.com/{owner}/{name}"
    await _call(on_event, "DETONATING", step="starting", repo_url=repo_url, skip_dynamic=request["skip_dynamic"])
    report: DetonationReport | None
    try:
        report = await detonate.detonate_repo(
            repo_url, case_id, on_event=_detonation_forwarder(on_event), skip_dynamic=request["skip_dynamic"]
        )
    except detonate.DetonationInputError as exc:
        log.warning("trial: %s could not be detonated: %s", case_id, exc)
        report = None
        await _call(on_event, "DETONATING", step="skipped", error=str(exc))
    det_exhibits, det_kinds = build_detonation_exhibits(report, repo_url)
    exhibits += det_exhibits
    kinds.update(det_kinds)
    store.update(case_id, detonation=_dump(report), evidence=[_dump(e) for e in exhibits], exhibit_kinds=kinds)
    await _call(
        on_event,
        "DETONATING",
        step="report",
        exhibits=[_dump(e) for e in det_exhibits],
        checkpoint_id=report.checkpoint_id if report else None,
        checkpoint_restored=report.checkpoint_restored if report else False,
    )

    # 3. Web evidence (Apify).
    web = await evidence.gather_web_evidence(defendant, report.lifecycle_scripts if report else [])
    taken = {e.id for e in exhibits}
    web = [w for w in web if w.id not in taken]
    exhibits += web
    kinds.update({w.id: "web" for w in web})
    store.update(case_id, evidence=[_dump(e) for e in exhibits], exhibit_kinds=kinds)
    await _call(on_event, "APIFY_EVIDENCE", count=len(web), exhibits=[_dump(e) for e in web])

    # 4. Precedents.
    found = await precedent.find_precedents(precedent_query(defendant, report, exhibits), top_k=3)
    precedents = [p for p in found if p.case_id != case_id and not p.case_id.startswith(f"{case_id}-")]
    store.update(case_id, precedents=[_dump(p) for p in precedents])
    await _call(on_event, "PINECONE_PRECEDENT", count=len(precedents), precedents=[_dump(p) for p in precedents])

    # 5. System-1 gate.
    started = time.perf_counter()
    signals = system1.compute_signals(defendant, report, exhibits)
    gate = system1.gate_from_signals(signals, (time.perf_counter() - started) * 1000.0)
    breakdown = system1.breakdown_from_signals(signals)
    breakdown.update(risk_score=gate.risk_score, route=gate.route, latency_ms=gate.latency_ms)
    store.update(case_id, system1={"gate": _dump(gate), "breakdown": breakdown, "raw_signals": signals})
    await _call(
        on_event,
        "SYSTEM1_GATE",
        risk_score=gate.risk_score,
        route=gate.route,
        passed=gate.passed,
        reasons=gate.reasons,
        breakdown=breakdown,
    )

    # 6-7. Deliberation, verdict, archive, precedent, telemetry.
    case = case_file_from_record(store.get(case_id), version=1)
    return await deliberate(case_id, case, on_event)


# --------------------------------------------------------------------------- #
# Appeal
# --------------------------------------------------------------------------- #
async def run_appeal(case_id: str, rebuttal: str, version: int, on_event: OnEvent = None) -> Verdict:
    record = store.get(case_id)
    if record is None or not record.get("defendant"):
        raise KeyError(f"case {case_id} has no trial record to appeal")

    checkpoint_id = (record.get("detonation") or {}).get("checkpoint_id")
    if checkpoint_id:
        try:
            result = await checkpoints.restore_checkpoint(checkpoint_id)
        except Exception as exc:  # noqa: BLE001 - a failed restore must not block the appeal
            result = {"restored": False, "checkpoint_id": checkpoint_id, "detail": f"{type(exc).__name__}: {exc}"}
        await _call(
            on_event,
            "CHECKPOINT_RESTORED",
            checkpoint_id=checkpoint_id,
            restored=bool(result.get("restored")),
            detail=result.get("detail"),
            appeal_version=version,
        )
    else:
        await _call(
            on_event,
            "CHECKPOINT_RESTORED",
            checkpoint_id=None,
            restored=False,
            skipped=True,
            detail="no checkpoint recorded for this case",
            appeal_version=version,
        )

    case = case_file_from_record(record, rebuttal=rebuttal, version=version)
    return await deliberate(case_id, case, on_event)


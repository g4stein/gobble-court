"""Local persistent court archive (no Box).

Dossiers (Markdown) and decrees (PDF) are written under ``ARCHIVE_DIR``
(``data/archive/``) on ``gobble-clerk`` so FastAPI can serve them directly from
``/archive/<filename>``. ``load_local_docket_queue`` reads an optional
``data/docket.txt`` so batch trials can be queued headlessly.

Archive failures are logged and reported as empty strings; they never crash a trial.
"""

from __future__ import annotations

import logging
import re
import shutil
from datetime import timezone
from pathlib import Path

from court import config
from court.certificates import generate_pardon_pdf
from court.verdict import Verdict

log = logging.getLogger("court.archive")

ARCHIVE_DIR: Path = config.ARCHIVE_DIR
DOCKET_FILE: Path = config.DATA_DIR / "docket.txt"
URL_PREFIX = "/archive"

_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def ensure_archive_dir() -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    return ARCHIVE_DIR


def repo_slug(verdict: Verdict) -> str:
    """Filesystem-safe slug: ``owner/repo`` becomes ``owner__repo``."""
    d = verdict.defendant
    raw = d.full_name or (f"{d.github_login}/{d.repo}" if d.repo else d.github_login)
    slug = "__".join(_SLUG_UNSAFE.sub("-", part).strip(".-") for part in raw.split("/") if part)
    return slug[:120] or "unknown"


def _inside_archive(path: Path) -> Path:
    root = ARCHIVE_DIR.resolve()
    resolved = path.resolve()
    if resolved.parent != root:
        raise ValueError(f"refusing to write outside the archive: {path}")
    return resolved


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def render_dossier_md(verdict: Verdict) -> str:
    d = verdict.defendant
    who = d.full_name or (f"{d.github_login}/{d.repo}" if d.repo else d.github_login)
    filed = verdict.created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Federal Turkey Tribunal Dossier: {verdict.case_id}",
        "",
        f"**Verdict:** {verdict.verdict}  ",
        f"**Model-reported confidence:** {verdict.model_reported_confidence:.2f}  ",
        f"**Version:** v{verdict.version}  ",
        f"**Filed:** {filed}",
        "",
        "## Defendant",
        "",
        f"- **Repository:** {who}",
        f"- **URL:** {d.html_url or d.profile_url or '-'}",
        f"- **Owner:** {d.github_login}",
        f"- **Language:** {d.language or '-'}",
        f"- **Stars:** {d.stars}",
        f"- **Archived:** {'yes' if d.archived else 'no'}",
        f"- **Last push:** {d.pushed_at.isoformat() if d.pushed_at else '-'}",
        f"- **Days idle:** {'-' if d.days_idle is None else d.days_idle}",
    ]
    if d.description:
        lines.append(f"- **Description:** {_cell(d.description)}")

    lines += ["", "## Charges", ""]
    if verdict.charges:
        for ch in verdict.charges:
            lines.append(f"### {ch.id}: {ch.title} ({ch.severity.replace('_', ' ')})")
            if ch.description:
                lines += ["", ch.description.strip()]
            lines += ["", f"Exhibits cited: {', '.join(ch.exhibit_refs)}", ""]
    else:
        lines += ["No charges were brought.", ""]

    lines += ["## Exhibits", ""]
    if verdict.evidence:
        lines += ["| ID | Source | Title | URL | Excerpt |", "|---|---|---|---|---|"]
        for ev in verdict.evidence:
            lines.append(
                f"| {_cell(ev.id)} | {ev.source} | {_cell(ev.title)} | {_cell(ev.url or '-')} | "
                f"{_cell(ev.excerpt[:300]) or '-'} |"
            )
    else:
        lines.append("No exhibits entered.")

    lines += ["", "## Detonation Chamber", ""]
    det = verdict.detonation
    if det is None:
        lines.append("The defendant was not detonated.")
    else:
        lines += [
            f"- **Sprite:** {det.sprite_name}",
            f"- **Ecosystem:** {det.ecosystem}",
            f"- **Command:** `{det.command}`",
            f"- **Exit code:** {det.exit_code}  (timed out: {'yes' if det.timed_out else 'no'})",
            f"- **Duration:** {det.duration_ms:.0f} ms",
            f"- **Network isolated:** {'yes' if det.network_isolated else 'NO'}",
            f"- **Trace mode:** {det.trace_mode}",
            f"- **Checkpoint restored:** {'yes' if det.checkpoint_restored else 'no'}"
            + (f" ({det.checkpoint_id})" if det.checkpoint_id else ""),
            f"- **TODO/FIXME shame count:** {det.todo_shame_count}",
        ]
        if det.lifecycle_scripts:
            lines += ["", "**Lifecycle scripts:**", ""] + [f"- `{s}`" for s in det.lifecycle_scripts]
        if det.egress_attempts:
            lines += ["", "**Egress attempts:**", ""] + [
                f"- {a.ip}:{a.port if a.port is not None else '?'} ({a.family}) result={a.result or '?'} x{a.count}"
                for a in det.egress_attempts
            ]
        if det.unexpected_writes:
            lines += ["", "**Unexpected writes:**", ""] + [f"- `{w}`" for w in det.unexpected_writes]
        if det.errors:
            lines += ["", "**Chamber errors:**", ""] + [f"- {_cell(e)}" for e in det.errors]

    gate = verdict.system1_gate
    lines += ["", "## System-1 Gate", ""]
    if gate is None:
        lines.append("No System-1 screening on record.")
    else:
        lines.append(
            f"- **Model:** {gate.model}\n- **Passed:** {'yes' if gate.passed else 'no'}"
            f"\n- **Risk score:** {'-' if gate.risk_score is None else f'{gate.risk_score:.2f}'}"
            f"\n- **Route:** {gate.route or '-'}"
        )
        lines += [f"- {r}" for r in gate.reasons]

    if verdict.precedents:
        lines += ["", "## Precedents Cited", ""]
        lines += [
            f"- {p.case_id} (score {p.score:.2f}, {p.verdict or 'n/a'}): {_cell(p.summary)}"
            for p in verdict.precedents
        ]

    lines += [
        "", "## Prosecutor's Brief", "", verdict.prosecutor_brief.strip() or "-",
        "", "## Defense Brief", "", verdict.defense_brief.strip() or "-",
        "", "## The Weird Uncle Remarks", "", f"> {verdict.uncle_remark.strip() or '...'}",
        "", "---", "_Gobble Court, Federal Turkey Tribunal. AI-assisted proceedings; satire, not legal advice._", "",
    ]
    return "\n".join(lines)


def archive_case_artifacts(verdict: Verdict, pdf_path: Path | None = None) -> dict[str, str]:
    """Write the dossier and store the decree PDF. Returns local paths and ``/archive/`` URLs.

    Any value is ``""`` if that artifact could not be written.
    """
    result = {"md_path": "", "pdf_path": "", "md_url": "", "pdf_url": ""}
    try:
        ensure_archive_dir()
        slug = repo_slug(verdict)
    except OSError as exc:
        log.error("archive: cannot create %s: %s", ARCHIVE_DIR, exc)
        return result

    md_name = f"DOSSIER_{slug}_v{verdict.version}.md"
    pdf_name = f"DECREE_{slug}_v{verdict.version}.pdf"

    try:
        md_target = _inside_archive(ARCHIVE_DIR / md_name)
        md_target.write_text(render_dossier_md(verdict), encoding="utf-8")
        result["md_path"] = str(ARCHIVE_DIR / md_name)
        result["md_url"] = f"{URL_PREFIX}/{md_name}"
    except (OSError, ValueError) as exc:
        log.error("archive: writing dossier for %s failed: %s", verdict.case_id, exc)

    try:
        pdf_target = _inside_archive(ARCHIVE_DIR / pdf_name)
        source = Path(pdf_path) if pdf_path else None
        if source is not None and source.is_file():
            if source.resolve() != pdf_target:
                shutil.copy2(source, pdf_target)
        else:
            generate_pardon_pdf(verdict, pdf_target)
        result["pdf_path"] = str(ARCHIVE_DIR / pdf_name)
        result["pdf_url"] = f"{URL_PREFIX}/{pdf_name}"
    except Exception as exc:  # noqa: BLE001 - PDF problems must not crash the trial
        log.error("archive: storing decree for %s failed: %s", verdict.case_id, exc)

    return result


def load_local_docket_queue(path: Path | None = None) -> list[str]:
    """Read queued repos (one URL or ``owner/repo`` per line). Missing file means an empty queue."""
    docket = Path(path) if path is not None else DOCKET_FILE
    try:
        text = docket.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        log.warning("archive: cannot read docket queue %s: %s", docket, exc)
        return []

    queue: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry and entry not in seen:
            seen.add(entry)
            queue.append(entry)
    return queue

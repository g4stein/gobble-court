"""Pydantic v2 schema for Gobble Court verdicts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Evidence(_Strict):
    id: str = Field(min_length=1, description="Exhibit id, e.g. 'E1'")
    source: Literal["github", "apify", "pinecone", "detonation", "ollama", "openrouter"]
    title: str = Field(min_length=1)
    excerpt: str = ""
    url: str | None = None
    collected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Charge(_Strict):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    severity: Literal["misdemeanor", "felony", "fowl_play"] = "misdemeanor"
    exhibit_refs: list[str]

    @field_validator("exhibit_refs")
    @classmethod
    def _at_least_one_exhibit(cls, refs: list[str]) -> list[str]:
        cleaned = [r.strip() for r in refs if r.strip()]
        if not cleaned:
            raise ValueError("a charge must cite at least 1 exhibit ref")
        return cleaned


class EgressAttempt(_Strict):
    """A single non-loopback ``connect()`` syscall observed under strace."""

    ip: str = Field(min_length=1)
    port: int | None = None
    family: Literal["ipv4", "ipv6"] = "ipv4"
    result: str = ""
    count: int = Field(default=1, ge=1)


class DetonationReport(_Strict):
    sprite_name: str = "gobble-stunt"
    command: str
    exit_code: int | None
    stdout_tail: str = ""
    stderr_tail: str = ""
    duration_ms: float = Field(ge=0)
    timed_out: bool = False
    network_isolated: bool = True

    # Structured fields populated by court.detonate.detonate_repo.
    case_id: str | None = None
    repo_url: str | None = None
    ecosystem: Literal["node", "python", "go", "rust", "static", "unknown"] = "unknown"
    checkpoint_id: str | None = None
    checkpoint_restored: bool = False
    trace_mode: Literal["strace", "logs_only", "skipped"] = "skipped"
    egress_attempts: list[EgressAttempt] = Field(default_factory=list)
    unexpected_writes: list[str] = Field(default_factory=list)
    lifecycle_scripts: list[str] = Field(default_factory=list)
    todo_shame_count: int = Field(default=0, ge=0)
    errors: list[str] = Field(default_factory=list)


class System1Gate(_Strict):
    model: str = "gemma3:1b"
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0)
    # Populated by court.system1 (Step 8).
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    route: Literal["AUTO_CLEAR", "ESCALATE", "HARD_STOP"] | None = None


class PrecedentCite(_Strict):
    case_id: str
    score: float
    summary: str = ""
    verdict: Literal["PARDON", "ROAST"] | None = None


class Defendant(_Strict):
    github_login: str = Field(min_length=1)
    repo: str | None = None
    display_name: str | None = None
    profile_url: str | None = None
    # Repo metadata populated by court.docket.
    full_name: str | None = None
    html_url: str | None = None
    description: str | None = None
    language: str | None = None
    stars: int = Field(default=0, ge=0)
    archived: bool = False
    pushed_at: datetime | None = None
    days_idle: int | None = Field(default=None, ge=0)
    mugshot_seed: str | None = None


class Verdict(_Strict):
    case_id: str = Field(min_length=1)
    defendant: Defendant
    evidence: list[Evidence]
    charges: list[Charge]
    detonation: DetonationReport | None = None
    system1_gate: System1Gate | None = None
    precedents: list[PrecedentCite] = Field(default_factory=list)
    verdict: Literal["PARDON", "ROAST"]
    model_reported_confidence: float = Field(ge=0.0, le=1.0)
    prosecutor_brief: str
    defense_brief: str
    uncle_remark: str
    archive_pdf_path: str | None = None
    archive_md_path: str | None = None
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _exhibits_exist(self) -> Verdict:
        ids = [e.id for e in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence ids must be unique")
        known = set(ids)
        for charge in self.charges:
            missing = [r for r in charge.exhibit_refs if r not in known]
            if missing:
                raise ValueError(f"charge {charge.id!r} cites unknown exhibits: {missing}")
        return self

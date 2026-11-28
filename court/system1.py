"""System-1 risk gate: fast, deterministic, $0.00.

Inspired by TypeSafe AI's "System One" idea (typed, calibrated decisions
instead of generated text), this gate does no LLM text generation at all. It
turns the collected facts about a defendant into six normalized signals in
``[0, 1]``, combines them with a weighted noisy-OR into a ``risk_score`` and
routes the case:

* ``risk_score < 0.25``          -> ``AUTO_CLEAR`` (``passed=True``)
* ``0.25 <= risk_score <= 0.72`` -> ``ESCALATE``   (``passed=False``)
* ``risk_score > 0.72``          -> ``HARD_STOP``  (``passed=False``)

Noisy-OR (``1 - prod(1 - w_i * s_i)``) is used instead of a weighted average so
one strong signal (e.g. install-time egress) can escalate a case on its own,
and two strong signals can hard-stop it, without needing every signal maxed.

``TYPESAFE_API_KEY`` adapter hook: no TypeSafe connector exists on the Fly
gateway, so nothing is ever sent to TypeSafe from here. The gate always reports
``engine="deterministic_local"`` at ``$0.00`` unless an adapter is explicitly
registered with :func:`set_typesafe_adapter` *and* the key is present.
"""

from __future__ import annotations

import logging
import os
import re
import time
from types import MappingProxyType
from typing import Any, Callable, Final, Iterable, Literal, Mapping

from court.verdict import Defendant, DetonationReport, Evidence, System1Gate

log = logging.getLogger("court.system1")

Route = Literal["AUTO_CLEAR", "ESCALATE", "HARD_STOP"]

ENGINE_LOCAL: Final[str] = "deterministic_local"
GATE_MODEL: Final[str] = "system1-deterministic"
AUTO_CLEAR_BELOW: Final[float] = 0.25
HARD_STOP_ABOVE: Final[float] = 0.72

IDLE_SATURATION_DAYS: Final[int] = 730
TODO_SATURATION: Final[int] = 50

# Maximum contribution of each signal to the noisy-OR.
WEIGHTS: Final[Mapping[str, float]] = MappingProxyType(
    {
        "egress_risk": 0.60,
        "lifecycle_script_risk": 0.50,
        "cve_evidence_risk": 0.45,
        "typosquat_risk": 0.45,
        "days_idle_norm": 0.35,
        "todo_shame_norm": 0.10,
    }
)
SIGNAL_NAMES: Final[tuple[str, ...]] = tuple(WEIGHTS)

# Popular package names that typosquatters like to imitate.
POPULAR_PACKAGES: Final[frozenset[str]] = frozenset(
    {
        # npm
        "react", "lodash", "express", "axios", "chalk", "moment", "webpack", "typescript",
        "eslint", "jquery", "commander", "dotenv", "left-pad", "request", "underscore",
        "electron", "prettier", "nodemon", "mongoose", "socket.io", "babel-core", "cross-env",
        "event-stream", "colors", "debug", "uuid", "yargs", "inquirer",
        # PyPI
        "requests", "numpy", "pandas", "django", "flask", "urllib3", "setuptools", "boto3",
        "pytest", "colorama", "matplotlib", "scipy", "pillow", "cryptography", "pyyaml",
        "selenium", "beautifulsoup4", "tensorflow", "pytorch", "fastapi", "httpx", "pydantic",
    }
)

_DANGEROUS_SCRIPT_RE = re.compile(
    r"\b(curl|wget|eval|base64|powershell|nc|ncat|telnet)\b|\|\s*(?:ba)?sh\b|chmod\s+\+x|https?://",
    re.IGNORECASE,
)
_SETUP_HIGH = ("os.system", "subprocess", "exec", "eval", "__import__")
_SETUP_MEDIUM = ("cmdclass", "custom_build")
_CVE_ID_RE = re.compile(r"\b(CVE-\d{4}-\d{4,}|GHSA(?:-[23456789cfghjmpqrvwx]{4}){3})\b", re.IGNORECASE)
_SECURITY_WORDS_RE = re.compile(r"vulnerab|security advisory|malware|malicious|exploit", re.IGNORECASE)
_CONNECTED_RE = re.compile(r"^\s*(0\b|-1\s+EINPROGRESS)")
_HOMOGLYPHS: Final[tuple[tuple[str, str], ...]] = (
    ("rn", "m"), ("vv", "w"), ("0", "o"), ("1", "l"), ("3", "e"), ("5", "s"), ("_", "-"), (".", "-"),
)

# --------------------------------------------------------------------------- #
# Optional TypeSafe adapter hook
# --------------------------------------------------------------------------- #
TypeSafeAdapter = Callable[[dict[str, float]], float | None]
_typesafe_adapter: TypeSafeAdapter | None = None


def set_typesafe_adapter(adapter: TypeSafeAdapter | None) -> None:
    """Register (or clear) a callable that may return a calibrated risk score.

    Only used when ``TYPESAFE_API_KEY`` is also set. Returning ``None`` or
    raising falls back to the local score.
    """
    global _typesafe_adapter
    _typesafe_adapter = adapter


def engine_info() -> dict[str, Any]:
    key_present = bool(os.environ.get("TYPESAFE_API_KEY"))
    adapter_active = key_present and _typesafe_adapter is not None
    return {
        "engine": "typesafe_adapter" if adapter_active else ENGINE_LOCAL,
        "model": GATE_MODEL,
        "cost_usd": 0.0,
        "typesafe_key_present": key_present,
        "remote_adapter": "registered" if adapter_active else "not_configured",
    }


# --------------------------------------------------------------------------- #
# Individual signals (all return a float in [0, 1])
# --------------------------------------------------------------------------- #
def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def days_idle_norm(defendant: Defendant | None) -> float:
    if defendant is None or defendant.days_idle is None:
        return 0.0
    return _clamp(defendant.days_idle / IDLE_SATURATION_DAYS)


def _script_risk(script: str) -> float:
    if script.startswith("setup.py:"):
        label = script.split(":", 1)[1].strip()
        if label in _SETUP_HIGH:
            return 0.8
        if label in _SETUP_MEDIUM:
            return 0.5
        return 0.4
    return 1.0 if _DANGEROUS_SCRIPT_RE.search(script) else 0.4


def lifecycle_script_risk(detonation: DetonationReport | None) -> float:
    """Install-time hooks plus files written outside the trial directory."""
    if detonation is None:
        return 0.0
    scripts = max((_script_risk(s) for s in detonation.lifecycle_scripts), default=0.0)
    n_writes = len(detonation.unexpected_writes)
    writes = 0.0 if n_writes == 0 else (0.7 if n_writes >= 5 else 0.5)
    return _clamp(1.0 - (1.0 - scripts) * (1.0 - writes))


def egress_risk(detonation: DetonationReport | None) -> float:
    if detonation is None or not detonation.egress_attempts:
        return 0.0
    attempts = detonation.egress_attempts
    if any(_CONNECTED_RE.match(a.result or "") for a in attempts):
        return 1.0
    return _clamp(0.6 + 0.1 * (len(attempts) - 1))


def mentions_security_issue(ev: Evidence) -> bool:
    """True if a web exhibit names a CVE/GHSA id or security keywords."""
    text = f"{ev.title} {ev.excerpt}"
    return ev.source == "apify" and bool(_CVE_ID_RE.search(text) or _SECURITY_WORDS_RE.search(text))


def cve_evidence_risk(evidence: Iterable[Evidence]) -> float:
    ids: set[str] = set()
    keyword = False
    for ev in evidence:
        if ev.source != "apify":
            continue
        text = f"{ev.title} {ev.excerpt}"
        ids.update(m.upper() for m in _CVE_ID_RE.findall(text))
        keyword = keyword or bool(_SECURITY_WORDS_RE.search(text))
    if ids:
        return _clamp(0.7 + 0.15 * (len(ids) - 1))
    return 0.4 if keyword else 0.0


def todo_shame_norm(detonation: DetonationReport | None) -> float:
    if detonation is None:
        return 0.0
    return _clamp(detonation.todo_shame_count / TODO_SATURATION)


def _osa_distance(a: str, b: str) -> int:
    """Optimal string alignment distance (Levenshtein + adjacent transpositions)."""
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[-1][-1]


def _deglyph(name: str) -> str:
    for src, dst in _HOMOGLYPHS:
        name = name.replace(src, dst)
    return name


def typosquat_match(repo_name: str | None, targets: Iterable[str] = POPULAR_PACKAGES) -> tuple[float, str | None]:
    """Return ``(risk, imitated_package)`` for a repo name."""
    name = (repo_name or "").strip().lower()
    if not name or name in targets:
        return 0.0, None
    best: tuple[float, str | None] = (0.0, None)
    for target in targets:
        if len(target) < 4:
            continue
        if _deglyph(name) == _deglyph(target):
            return 1.0, target
        dist = _osa_distance(name, target)
        if dist == 1:
            # Short names have many innocent one-letter neighbours.
            risk = 1.0 if len(target) >= 6 else 0.6
        elif dist == 2 and len(target) >= 7:
            risk = 0.6
        else:
            continue
        if risk > best[0]:
            best = (risk, target)
    return best


def typosquat_risk(defendant: Defendant | None, targets: Iterable[str] = POPULAR_PACKAGES) -> float:
    if defendant is None:
        return 0.0
    return typosquat_match(defendant.repo, targets)[0]


# --------------------------------------------------------------------------- #
# Combination + routing
# --------------------------------------------------------------------------- #
def compute_signals(
    defendant: Defendant | None,
    detonation: DetonationReport | None,
    evidence: Iterable[Evidence],
    *,
    typosquat_targets: Iterable[str] = POPULAR_PACKAGES,
) -> dict[str, float]:
    evidence = list(evidence)
    return {
        "days_idle_norm": days_idle_norm(defendant),
        "lifecycle_script_risk": lifecycle_script_risk(detonation),
        "egress_risk": egress_risk(detonation),
        "cve_evidence_risk": cve_evidence_risk(evidence),
        "todo_shame_norm": todo_shame_norm(detonation),
        "typosquat_risk": typosquat_risk(defendant, typosquat_targets),
    }


def combine(signals: Mapping[str, float]) -> float:
    survival = 1.0
    for name, weight in WEIGHTS.items():
        survival *= 1.0 - weight * _clamp(signals.get(name, 0.0))
    return _clamp(1.0 - survival)


def route_for(risk_score: float) -> Route:
    if risk_score < AUTO_CLEAR_BELOW:
        return "AUTO_CLEAR"
    if risk_score > HARD_STOP_ABOVE:
        return "HARD_STOP"
    return "ESCALATE"


_REASON_TEXT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "days_idle_norm": "idle for a long time",
        "lifecycle_script_risk": "install-time hooks or stray file writes",
        "egress_risk": "outbound network connections during install",
        "cve_evidence_risk": "web evidence of CVEs or security advisories",
        "todo_shame_norm": "TODO/FIXME backlog",
        "typosquat_risk": "name resembles a popular package",
    }
)


def _reasons(signals: Mapping[str, float]) -> list[str]:
    contributions = sorted(
        ((WEIGHTS[n] * signals.get(n, 0.0), n) for n in SIGNAL_NAMES), reverse=True
    )
    return [
        f"{name}={signals[name]:.2f} ({_REASON_TEXT[name]}), contribution {c:.2f}"
        for c, name in contributions
        if c > 0
    ] or ["no risk signals fired"]


def _adapter_score(signals: dict[str, float]) -> float | None:
    if _typesafe_adapter is None or not os.environ.get("TYPESAFE_API_KEY"):
        return None
    try:
        score = _typesafe_adapter(dict(signals))
    except Exception as exc:  # noqa: BLE001 - adapter must never break the gate
        log.warning("system1: TypeSafe adapter failed, using local score: %s", exc)
        return None
    return None if score is None else _clamp(score)


def gate_from_signals(signals: Mapping[str, float], latency_ms: float = 0.0) -> System1Gate:
    remote = _adapter_score(dict(signals))
    score = remote if remote is not None else combine(signals)
    route = route_for(score)
    return System1Gate(
        model=GATE_MODEL,
        passed=route == "AUTO_CLEAR",
        reasons=_reasons(signals),
        latency_ms=round(max(latency_ms, 0.0), 3),
        risk_score=score,
        route=route,
    )


def evaluate_system1(
    defendant: Defendant | None,
    detonation: DetonationReport | None,
    evidence: Iterable[Evidence],
    *,
    typosquat_targets: Iterable[str] = POPULAR_PACKAGES,
) -> System1Gate:
    started = time.perf_counter()
    signals = compute_signals(defendant, detonation, evidence, typosquat_targets=typosquat_targets)
    return gate_from_signals(signals, (time.perf_counter() - started) * 1000.0)


def breakdown_from_signals(signals: Mapping[str, float]) -> dict[str, Any]:
    """Per-signal breakdown for the analog gauge UI."""
    score = combine(signals)
    return {
        "signals": {
            name: {
                "value": _clamp(signals.get(name, 0.0)),
                "weight": WEIGHTS[name],
                "contribution": round(WEIGHTS[name] * _clamp(signals.get(name, 0.0)), 4),
            }
            for name in SIGNAL_NAMES
        },
        "risk_score": score,
        "route": route_for(score),
        "thresholds": {"auto_clear_below": AUTO_CLEAR_BELOW, "hard_stop_above": HARD_STOP_ABOVE},
        "combination": "noisy_or",
        **engine_info(),
    }


def signal_breakdown(
    defendant: Defendant | None,
    detonation: DetonationReport | None,
    evidence: Iterable[Evidence],
    *,
    typosquat_targets: Iterable[str] = POPULAR_PACKAGES,
) -> dict[str, Any]:
    return breakdown_from_signals(
        compute_signals(defendant, detonation, evidence, typosquat_targets=typosquat_targets)
    )

"""The Stunt Turkey Detonation Chamber.

Clones an untrusted GitHub repo onto the disposable ``gobble-stunt`` sprite,
installs it, traces its install-time ``connect()`` syscalls with strace, and
then ALWAYS restores the sprite to a pre-detonation checkpoint. The clerk
(``gobble-clerk``) never runs any of this locally and never restores its own
checkpoint.

All remote work goes through :mod:`court.checkpoints`, which talks to the Fly
Sprites API via ``gateway_call``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shlex
from typing import Any, Callable, Literal

from court import checkpoints, config
from court.verdict import DetonationReport, EgressAttempt

Ecosystem = Literal["node", "python", "go", "rust", "static"]

OnEvent = Callable[[dict[str, Any]], Any] | None

# Only one detonation at a time: restore is a whole-sprite operation.
_DETONATION_LOCK = asyncio.Lock()

# https://github.com/<owner>/<repo> with optional .git / trailing slash.
_GITHUB_URL_RE = re.compile(
    r"^https://github\.com/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100})$"
)
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SHELL_META = set(";|&`$><\n\r\t\\\"'(){}[]*?! ")

_TODO_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")
_NODE_LIFECYCLE = ("preinstall", "install", "postinstall", "prepare")

# strace connect() line, e.g.:
#   connect(3, {sa_family=AF_INET, sin_port=htons(443),
#            sin_addr=inet_addr("140.82.112.3")}, 16) = 0
_CONNECT_RE = re.compile(r"connect\((\d+),\s*\{(?P<body>.*?)\}(?:,\s*\d+)?\)\s*=\s*(?P<result>.+)$")
_FAMILY_RE = re.compile(r"sa_family=(AF_[A-Z0-9_]+)")
_INET_ADDR_RE = re.compile(r'sin_addr=inet_addr\("([^"]+)"\)')
_INET6_ADDR_RE = re.compile(r'inet_pton\(AF_INET6,\s*"([^"]+)"|sin6_addr=inet_pton\(AF_INET6,\s*"([^"]+)"')
_INET6_ADDR_RE2 = re.compile(r'sin6_addr=.*?"([0-9A-Fa-f:.]+)"')
_PORT4_RE = re.compile(r"sin_port=htons\((\d+)\)")
_PORT6_RE = re.compile(r"sin6_port=htons\((\d+)\)")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
class DetonationInputError(ValueError):
    """Raised when repo_url or case_id fails strict validation."""


def validate_repo_url(repo_url: str) -> str:
    """Strictly validate and normalise a GitHub repo URL.

    Strips an optional trailing ``/`` and ``.git`` suffix, rejects shell
    metacharacters and any non-``github.com`` URL. Returns the canonical
    ``https://github.com/<owner>/<repo>`` form.
    """
    if not isinstance(repo_url, str):
        raise DetonationInputError("repo_url must be a string")
    candidate = repo_url.strip()
    if any(ch in _SHELL_META for ch in candidate):
        raise DetonationInputError("repo_url contains forbidden characters")
    candidate = candidate.rstrip("/")
    if candidate.endswith(".git"):
        candidate = candidate[: -len(".git")]
    match = _GITHUB_URL_RE.match(candidate)
    if not match:
        raise DetonationInputError(f"not a valid https://github.com/<owner>/<repo> URL: {repo_url!r}")
    return f"https://github.com/{match.group('owner')}/{match.group('repo')}"


def validate_case_id(case_id: str) -> str:
    if not isinstance(case_id, str) or not _CASE_ID_RE.match(case_id):
        raise DetonationInputError(f"invalid case_id (expected [A-Za-z0-9_-]{{1,64}}): {case_id!r}")
    return case_id


# --------------------------------------------------------------------------- #
# strace connect() parsing
# --------------------------------------------------------------------------- #
def _is_loopback(ip: str, family: str) -> bool:
    if family == "ipv4":
        return ip.startswith("127.")
    low = ip.lower()
    if low in ("::1", "0:0:0:0:0:0:0:1"):
        return True
    # IPv4-mapped loopback, e.g. ::ffff:127.0.0.1
    if low.startswith("::ffff:") and low.rsplit(":", 1)[-1].startswith("127."):
        return True
    return False


def parse_strace_connects(log: str) -> list[EgressAttempt]:
    """Extract non-loopback ``connect()`` targets from an strace log.

    Filters out loopback (127.0.0.0/8, ::1, ::ffff:127.*), UNIX sockets
    (AF_UNIX), and AF_UNSPEC. IPv4 and IPv6 are both handled. Repeated
    connects to the same ip/port are collapsed with a count.
    """
    collapsed: dict[tuple[str, int | None, str], EgressAttempt] = {}
    for raw_line in log.splitlines():
        line = raw_line.strip()
        match = _CONNECT_RE.search(line)
        if not match:
            continue
        body = match.group("body")
        result = match.group("result").strip()
        fam_match = _FAMILY_RE.search(body)
        if not fam_match:
            continue
        sa_family = fam_match.group(1)

        if sa_family in ("AF_UNIX", "AF_LOCAL", "AF_UNSPEC", "AF_NETLINK"):
            continue

        if sa_family == "AF_INET":
            family = "ipv4"
            addr_match = _INET_ADDR_RE.search(body)
            if not addr_match:
                continue
            ip = addr_match.group(1)
            port_match = _PORT4_RE.search(body)
        elif sa_family == "AF_INET6":
            family = "ipv6"
            ip = _parse_inet6(body)
            if not ip:
                continue
            port_match = _PORT6_RE.search(body)
        else:
            continue

        if _is_loopback(ip, family):
            continue

        port = int(port_match.group(1)) if port_match else None
        key = (ip, port, family)
        existing = collapsed.get(key)
        if existing is None:
            collapsed[key] = EgressAttempt(ip=ip, port=port, family=family, result=result, count=1)
        else:
            collapsed[key] = existing.model_copy(update={"count": existing.count + 1})
    return list(collapsed.values())


def _parse_inet6(body: str) -> str | None:
    m = _INET6_ADDR_RE2.search(body)
    if m:
        return m.group(1)
    m = _INET6_ADDR_RE.search(body)
    if m:
        return m.group(1) or m.group(2)
    return None


# --------------------------------------------------------------------------- #
# Static scanning
# --------------------------------------------------------------------------- #
def scan_package_json(text: str) -> list[str]:
    """Return install-time lifecycle scripts declared in a package.json."""
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    scripts = data.get("scripts")
    if not isinstance(scripts, dict):
        return []
    found: list[str] = []
    for name in _NODE_LIFECYCLE:
        value = scripts.get(name)
        if isinstance(value, str) and value.strip():
            found.append(f"package.json:{name}: {value.strip()}")
    return found


_SETUP_SUSPICIOUS = (
    ("os.system", re.compile(r"os\.system\s*\(")),
    ("subprocess", re.compile(r"subprocess\.(?:run|call|Popen|check_output|check_call)\s*\(")),
    ("cmdclass", re.compile(r"cmdclass\s*=")),
    ("custom_build", re.compile(r"class\s+\w+\s*\(\s*(?:build_py|install|develop|build_ext)\s*\)")),
    ("eval", re.compile(r"\beval\s*\(")),
    ("exec", re.compile(r"\bexec\s*\(")),
    ("__import__", re.compile(r"__import__\s*\(")),
)


def scan_setup_py(text: str) -> list[str]:
    """Return suspicious install-hook indicators from a setup.py."""
    found: list[str] = []
    for label, pattern in _SETUP_SUSPICIOUS:
        if pattern.search(text):
            found.append(f"setup.py:{label}")
    return found


def count_todo_shame(text: str) -> int:
    return len(_TODO_RE.findall(text))


def detect_ecosystem(files_present: set[str]) -> Ecosystem:
    """Pick an ecosystem from the set of marker filenames present in the repo root."""
    if "package.json" in files_present:
        return "node"
    if files_present & {"pyproject.toml", "requirements.txt", "setup.py"}:
        return "python"
    if "go.mod" in files_present:
        return "go"
    if "Cargo.toml" in files_present:
        return "rust"
    return "static"


# --------------------------------------------------------------------------- #
# Event emission
# --------------------------------------------------------------------------- #
async def _emit(on_event: OnEvent, event: dict[str, Any]) -> None:
    """Emit a structured progress event, swallowing callback errors.

    A buggy callback must never skip the restore in the ``finally`` block.
    """
    if on_event is None:
        return
    try:
        result = on_event(event)
        if inspect.isawaitable(result):
            await result
    except Exception:  # noqa: BLE001 - UI callbacks are best-effort
        pass


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
async def detonate_repo(
    repo_url: str,
    case_id: str,
    on_event: OnEvent = None,
    skip_dynamic: bool = False,
) -> DetonationReport:
    """Detonate ``repo_url`` on ``gobble-stunt`` and return a report.

    The checkpoint restore in the ``finally`` block ALWAYS runs, even if the
    clone/install/trace raises or times out.
    """
    repo_url = validate_repo_url(repo_url)
    case_id = validate_case_id(case_id)
    stunt = config.get_settings().stunt_sprite_name
    trial_dir = f"/tmp/trial/{case_id}"

    report = DetonationReport(
        sprite_name=stunt,
        command=f"detonate {repo_url}",
        exit_code=None,
        duration_ms=0.0,
        case_id=case_id,
        repo_url=repo_url,
        network_isolated=False,
    )

    async with _DETONATION_LOCK:
        # Honestly report whether the sprite's network is locked down.
        report.network_isolated = await _network_is_isolated(stunt)

        # --- Step A: pre-detonation checkpoint -------------------------------
        comment = f"pre-detonation-{case_id}"
        cp_id: str | None = None
        try:
            cp_id = await checkpoints.create_checkpoint(comment)
            report.checkpoint_id = cp_id
            await _emit(on_event, {"step": "checkpoint_created", "checkpoint_id": cp_id, "case_id": case_id})
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"checkpoint_create_failed: {exc}")
            await _emit(on_event, {"step": "checkpoint_failed", "error": str(exc)})
            # No checkpoint means no safe way to detonate. Abort.
            return report

        # --- Step B: clone + analyse + detonate (restore guaranteed below) ---
        try:
            await _run_detonation(report, repo_url, case_id, trial_dir, skip_dynamic, on_event)
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"detonation_error: {type(exc).__name__}: {exc}")
            await _emit(on_event, {"step": "detonation_error", "error": str(exc)})
        finally:
            # --- Step C: ALWAYS restore --------------------------------------
            await _emit(on_event, {"step": "restoring", "checkpoint_id": cp_id})
            try:
                result = await asyncio.shield(checkpoints.restore_checkpoint(cp_id))
                report.checkpoint_restored = bool(result.get("restored"))
                if not report.checkpoint_restored:
                    report.errors.append(f"restore_incomplete: {result.get('detail')}")
                await _emit(
                    on_event,
                    {"step": "restored", "restored": report.checkpoint_restored, "detail": result.get("detail")},
                )
            except Exception as exc:  # noqa: BLE001
                report.errors.append(f"restore_failed: {type(exc).__name__}: {exc}")
                await _emit(on_event, {"step": "restore_failed", "error": str(exc)})

    return report


async def _run_detonation(
    report: DetonationReport,
    repo_url: str,
    case_id: str,
    trial_dir: str,
    skip_dynamic: bool,
    on_event: OnEvent,
) -> None:
    q_dir = shlex.quote(trial_dir)
    q_url = shlex.quote(repo_url)

    # Shallow clone; GIT_TERMINAL_PROMPT=0 so private/broken repos never hang.
    clone_cmd = (
        f"rm -rf {q_dir} && mkdir -p {q_dir} && "
        f"GIT_TERMINAL_PROMPT=0 git clone --depth=50 {q_url} {q_dir}"
    )
    await _emit(on_event, {"step": "cloning", "repo_url": repo_url})
    clone = await checkpoints.exec_on_stunt(clone_cmd, timeout_s=120)
    report.exit_code = clone.get("exit_code")
    report.stdout_tail = _tail(clone.get("stdout", ""))
    report.stderr_tail = _tail(clone.get("stderr", ""))
    report.duration_ms = round(float(clone.get("duration_s") or 0.0) * 1000.0, 1)
    if clone.get("exit_code") != 0:
        report.timed_out = clone.get("exit_code") in (124, 137, None)
        report.errors.append("clone_failed")
        await _emit(on_event, {"step": "clone_failed", "exit_code": clone.get("exit_code")})
        return
    await _emit(on_event, {"step": "cloned"})

    # List root files to detect ecosystem + read scannable files in one call.
    listing = await checkpoints.exec_on_stunt(
        f"cd {q_dir} && ls -1a", timeout_s=30
    )
    files_present = {
        line.strip()
        for line in listing.get("stdout", "").splitlines()
        if line.strip() and line.strip() not in (".", "..")
    }
    report.ecosystem = detect_ecosystem(files_present)
    await _emit(on_event, {"step": "ecosystem_detected", "ecosystem": report.ecosystem})

    # TODO/FIXME/HACK/XXX shame count across tracked files.
    shame = await checkpoints.exec_on_stunt(
        f"cd {q_dir} && grep -rIE '\\b(TODO|FIXME|HACK|XXX)\\b' . 2>/dev/null | wc -l",
        timeout_s=60,
    )
    report.todo_shame_count = _safe_int(shame.get("stdout", "0"))

    # Static lifecycle-script scan.
    if "package.json" in files_present:
        pkg = await checkpoints.exec_on_stunt(f"cat {q_dir}/package.json", timeout_s=30)
        report.lifecycle_scripts.extend(scan_package_json(pkg.get("stdout", "")))
    if "setup.py" in files_present:
        setup = await checkpoints.exec_on_stunt(f"cat {q_dir}/setup.py", timeout_s=30)
        report.lifecycle_scripts.extend(scan_setup_py(setup.get("stdout", "")))
    await _emit(on_event, {"step": "static_scan_done", "lifecycle_scripts": report.lifecycle_scripts})

    if skip_dynamic:
        await _emit(on_event, {"step": "dynamic_skipped"})
        return

    # Mark the filesystem before dynamic work so we can detect stray writes.
    await checkpoints.exec_on_stunt("touch /tmp/.gobble_marker", timeout_s=30)

    strace_ok = await _strace_available()
    report.trace_mode = "strace" if strace_ok else "logs_only"

    if report.ecosystem == "node":
        await _detonate_node(report, trial_dir, files_present, strace_ok, on_event)
    elif report.ecosystem == "python":
        await _detonate_python(report, trial_dir, files_present, strace_ok, on_event)
    else:
        await _emit(on_event, {"step": "no_dynamic_step", "ecosystem": report.ecosystem})
        return

    # Egress parsing (only meaningful with strace).
    if strace_ok:
        trace = await checkpoints.exec_on_stunt("cat /tmp/trace.log 2>/dev/null", timeout_s=30)
        report.egress_attempts = parse_strace_connects(trace.get("stdout", ""))
        await _emit(
            on_event,
            {"step": "egress_parsed", "count": len(report.egress_attempts)},
        )

    # Detect writes outside the trial dir.
    report.unexpected_writes = await _find_unexpected_writes(trial_dir)
    if report.unexpected_writes:
        await _emit(on_event, {"step": "unexpected_writes", "count": len(report.unexpected_writes)})


async def _detonate_node(
    report: DetonationReport,
    trial_dir: str,
    files_present: set[str],
    strace_ok: bool,
    on_event: OnEvent,
) -> None:
    q_dir = shlex.quote(trial_dir)
    # 1. Install WITHOUT scripts and UNTRACED so registry traffic isn't logged.
    await _emit(on_event, {"step": "npm_install"})
    install = await checkpoints.exec_on_stunt(
        f"cd {q_dir} && npm install --ignore-scripts --no-audit --no-fund",
        timeout_s=180,
    )
    report.stdout_tail = _tail(install.get("stdout", ""))
    report.stderr_tail = _tail(install.get("stderr", ""))
    if install.get("exit_code") not in (0, None):
        report.errors.append(f"npm_install_exit_{install.get('exit_code')}")

    # 2. Run lifecycle scripts under strace (if available).
    root_scripts = [s.split(":")[1] for s in report.lifecycle_scripts if s.startswith("package.json:")]
    run_if_present = " ; ".join(f"npm run --if-present {shlex.quote(s)}" for s in root_scripts)
    build = "npm rebuild"
    if run_if_present:
        build = f"{build} ; {run_if_present}"

    if strace_ok:
        traced = (
            f"cd {q_dir} && strace -f -e trace=connect -o /tmp/trace.log bash -lc {shlex.quote(build)}"
        )
    else:
        traced = f"cd {q_dir} && {build}"

    await _emit(on_event, {"step": "npm_rebuild_traced", "trace_mode": report.trace_mode})
    rebuild = await checkpoints.exec_on_stunt(traced, timeout_s=120)
    report.exit_code = rebuild.get("exit_code")
    report.stdout_tail = _tail(rebuild.get("stdout", ""))
    report.stderr_tail = _tail(rebuild.get("stderr", ""))
    if rebuild.get("exit_code") in (124, 137, None):
        report.timed_out = True


async def _detonate_python(
    report: DetonationReport,
    trial_dir: str,
    files_present: set[str],
    strace_ok: bool,
    on_event: OnEvent,
) -> None:
    q_dir = shlex.quote(trial_dir)
    # Only a repo that has build metadata (pyproject/setup.py) executes code on
    # install. A requirements-only repo gets static analysis only.
    if not (files_present & {"pyproject.toml", "setup.py"}):
        await _emit(on_event, {"step": "python_static_only"})
        return

    cmd = "pip install --dry-run --no-deps --no-build-isolation --no-index ."
    if strace_ok:
        traced = f"cd {q_dir} && strace -f -e trace=connect -o /tmp/trace.log bash -lc {shlex.quote(cmd)}"
    else:
        traced = f"cd {q_dir} && {cmd}"
    await _emit(on_event, {"step": "pip_dry_run", "trace_mode": report.trace_mode})
    result = await checkpoints.exec_on_stunt(traced, timeout_s=90)
    report.exit_code = result.get("exit_code")
    report.stdout_tail = _tail(result.get("stdout", ""))
    report.stderr_tail = _tail(result.get("stderr", ""))
    if result.get("exit_code") in (124, 137, None):
        report.timed_out = True


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
async def _network_is_isolated(stunt: str) -> bool:
    """Read (never mutate) the sprite network policy; True iff it denies ``*``."""
    if checkpoints._local_dev():
        return False
    from court.gateway import gateway_call

    try:
        policy = await gateway_call(_SPRITES_GATEWAY, f"v1/sprites/{stunt}/policy/network", method="GET")
    except Exception:  # noqa: BLE001
        return False
    rules = policy.get("rules") if isinstance(policy, dict) else None
    if not isinstance(rules, list):
        return False
    for rule in rules:
        if (
            isinstance(rule, dict)
            and rule.get("action") == "deny"
            and rule.get("domain") in ("*", "*.*")
        ):
            return True
    return False


_SPRITES_GATEWAY = "sprites_api"


async def _strace_available() -> bool:
    """Probe whether strace can actually trace (ptrace/seccomp may block it)."""
    probe = await checkpoints.exec_on_stunt(
        "strace -f -e trace=connect -o /dev/null true", timeout_s=30
    )
    return probe.get("exit_code") == 0


async def _find_unexpected_writes(trial_dir: str) -> list[str]:
    q_dir = shlex.quote(trial_dir)
    cmd = (
        "find / -xdev -newer /tmp/.gobble_marker -type f "
        rf"-not -path '/proc/*' -not -path '/sys/*' -not -path '/dev/*' "
        rf"-not -path '/run/*' -not -path '/tmp/.gobble_*' "
        rf"-not -path '/tmp/trace.log' -not -path {shlex.quote(trial_dir + '/*')} "
        rf"-not -path '*/.npm/_logs/*' 2>/dev/null | head -n 200"
    )
    result = await checkpoints.exec_on_stunt(cmd, timeout_s=60)
    return [line.strip() for line in result.get("stdout", "").splitlines() if line.strip()]


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


def _safe_int(text: str) -> int:
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else 0

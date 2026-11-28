"""Remote orchestration of the Stunt Turkey sprite (``gobble-stunt``).

Everything in this module runs on the *remote* ``gobble-stunt`` sprite through
``gateway_call("sprites_api", ...)``. The clerk (``gobble-clerk``) NEVER
restores its own checkpoint or runs untrusted code locally.

Fly.io Sprites REST conventions used here:

* ``POST v1/sprites/{name}/exec`` takes REPEATED ``cmd`` query params and a
  ``application/octet-stream`` body (empty unless ``stdin=true``). The response
  is a binary, type-prefixed frame stream (0x01 stdout, 0x02 stderr, trailing
  ``0x03 <code>`` exit frame) with no length prefixes. Because the gateway
  proxies the body, chunk boundaries can be lost, so we wrap the command with a
  base64 sentinel protocol and parse that instead of trusting the framing.
* ``POST v1/sprites/{name}/checkpoint`` and ``.../checkpoints/{id}/restore``
  return newline-delimited JSON (NDJSON) progress events, but may also return a
  single JSON object. Both are parsed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import time
import uuid
from typing import Any

import httpx

from court import config
from court.gateway import gateway_call

_SPRITES = "sprites_api"

# Binary exec stream frame types (see superfly/sprites-js src/types.ts StreamID).
_FRAME_STDOUT = 0x01
_FRAME_STDERR = 0x02
_FRAME_EXIT = 0x03

# Sprite statuses that mean "answers commands" (OpenAPI SpriteResponse.status).
_READY_STATES: frozenset[str] = frozenset({"warm", "running"})

_RESTORE_POLL_INTERVAL_S = 2.0
_RESTORE_POLL_TIMEOUT_S = 90.0

_CHECKPOINT_ID_RE = re.compile(r"\bv\d+\b")


def _stunt_name() -> str:
    return config.get_settings().stunt_sprite_name


def _local_dev() -> bool:
    """True only when GOBBLE_LOCAL_DEV=1 is explicitly set.

    Deliberately does NOT use ``config.is_local_dev_or_test()`` because that is
    also true under pytest; the detonation tests exercise the real HTTP parsing
    by monkeypatching ``gateway_call`` and must not hit the mock.
    """
    return os.environ.get("GOBBLE_LOCAL_DEV") == "1"


# --------------------------------------------------------------------------- #
# Response parsing helpers (pure functions, unit-tested directly)
# --------------------------------------------------------------------------- #
def parse_ndjson_events(raw: bytes | str) -> list[dict[str, Any]]:
    """Parse an NDJSON progress stream OR a single JSON value into events.

    Tolerates: a bare JSON object, a JSON array, and newline-delimited objects
    with blank lines or trailing whitespace.
    """
    text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else raw
    text = text.strip()
    if not text:
        return []

    # Try a single JSON document first (object or array).
    try:
        doc = json.loads(text)
    except ValueError:
        pass
    else:
        if isinstance(doc, list):
            return [e for e in doc if isinstance(e, dict)]
        if isinstance(doc, dict):
            return [doc]
        return []

    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def extract_checkpoint_id(events: list[dict[str, Any]]) -> str | None:
    """Pull a ``vN`` checkpoint id out of NDJSON progress events.

    Prefers an explicit ``id``/``checkpoint_id`` field, then falls back to a
    ``v\\d+`` token inside the ``complete`` event's message text.
    """
    # Search complete events first, then any event, for an explicit id field.
    ordered = sorted(events, key=lambda e: e.get("type") != "complete")
    for event in ordered:
        for key in ("checkpoint_id", "id"):
            value = event.get(key)
            if isinstance(value, str) and value:
                return value
    for event in ordered:
        data = event.get("data")
        if isinstance(data, str):
            match = _CHECKPOINT_ID_RE.search(data)
            if match:
                return match.group(0)
    return None


def stream_error(events: list[dict[str, Any]]) -> str | None:
    """Return the first error message in the stream, if any."""
    for event in events:
        if event.get("type") == "error":
            return str(event.get("error") or event.get("data") or "unknown stream error")
    return None


def stream_completed(events: list[dict[str, Any]]) -> bool:
    return any(event.get("type") == "complete" for event in events)


def _strip_exec_frames(body: bytes) -> bytes:
    """Best-effort removal of binary exec frame markers.

    The sentinel protocol means we never rely on correct deframing, but we do
    strip the leading type byte and trailing exit frame so the sentinels (which
    are plain ASCII / base64) survive. If the body is already plain text this
    is a no-op in practice because text won't start with 0x01/0x02.
    """
    if not body:
        return body
    buf = bytearray(body)
    # Drop a trailing 2-byte exit frame (0x03 <code>).
    if len(buf) >= 2 and buf[-2] == _FRAME_EXIT:
        buf = buf[:-2]
    # Drop a leading stdout/stderr type byte.
    if buf and buf[0] in (_FRAME_STDOUT, _FRAME_STDERR):
        buf = buf[1:]
    return bytes(buf)


def _trailing_exit_code(body: bytes) -> int | None:
    if len(body) >= 2 and body[-2] == _FRAME_EXIT:
        return body[-1]
    return None


def parse_exec_response(body: bytes, nonce: str) -> dict[str, Any]:
    """Decode the sentinel-wrapped exec output into stdout/stderr/exit_code.

    Wrapper (see ``_wrap_command``) prints, to the real stdout:
        <nonce>:OUT
        <base64 of captured stdout>
        <nonce>:ERR
        <base64 of captured stderr>
        <nonce>:RC:<exit code>

    base64 can only contain ``[A-Za-z0-9+/=]`` and newlines, so the binary
    frame bytes (0x01/0x02/0x03) never collide with it.
    """
    text = _strip_exec_frames(body).decode("utf-8", "replace")

    out_marker = f"{nonce}:OUT"
    err_marker = f"{nonce}:ERR"
    rc_marker = f"{nonce}:RC:"

    exit_code: int | None = None
    stdout = ""
    stderr = ""

    if out_marker in text and err_marker in text and rc_marker in text:
        _, _, after_out = text.partition(out_marker)
        out_b64, _, after_err = after_out.partition(err_marker)
        err_b64, _, after_rc = after_err.partition(rc_marker)
        rc_line = after_rc.strip().splitlines()[0] if after_rc.strip() else ""
        rc_match = re.search(r"-?\d+", rc_line)
        if rc_match:
            exit_code = int(rc_match.group(0))
        stdout = _b64_or_empty(out_b64)
        stderr = _b64_or_empty(err_b64)
    else:
        # Sentinel missing (e.g. process killed before printing it). Fall back
        # to the raw text as stdout and the binary exit frame if present.
        stdout = text
        exit_code = _trailing_exit_code(body)

    return {"exit_code": exit_code, "stdout": stdout, "stderr": stderr}


def _b64_or_empty(chunk: str) -> str:
    cleaned = "".join(chunk.split())
    if not cleaned:
        return ""
    # Re-pad in case the stream was truncated.
    cleaned += "=" * (-len(cleaned) % 4)
    try:
        # binascii.Error (raised by b64decode) is a subclass of ValueError.
        return base64.b64decode(cleaned, validate=False).decode("utf-8", "replace")
    except ValueError:
        return ""


def _wrap_command(cmd: str, nonce: str, timeout_s: int) -> str:
    """Wrap ``cmd`` so stdout/stderr are captured and emitted as base64.

    A remote ``timeout --kill-after=5`` guarantees the process actually dies on
    the sprite rather than just abandoning the HTTP request. The captured
    streams are truncated to the last 256 KiB to bound response size.
    """
    out_file = f"/tmp/.gobble_out_{nonce}"
    err_file = f"/tmp/.gobble_err_{nonce}"
    inner = (
        f"timeout --kill-after=5 {int(timeout_s)} bash -lc {shlex.quote(cmd)} "
        f"> {out_file} 2> {err_file}; rc=$?; "
        f"printf '%s\\n' {shlex.quote(nonce + ':OUT')}; "
        f"tail -c 262144 {out_file} | base64; "
        f"printf '%s\\n' {shlex.quote(nonce + ':ERR')}; "
        f"tail -c 262144 {err_file} | base64; "
        f"printf '%s%s\\n' {shlex.quote(nonce + ':RC:')} \"$rc\"; "
        f"rm -f {out_file} {err_file}"
    )
    return inner


# --------------------------------------------------------------------------- #
# Remote operations
# --------------------------------------------------------------------------- #
async def exec_on_stunt(cmd: str, timeout_s: int = 120) -> dict[str, Any]:
    """Run ``cmd`` on ``gobble-stunt`` and return its result.

    Returns ``{"exit_code": int|None, "stdout": str, "stderr": str,
    "duration_s": float}``. A missing exit code (``None``) means the sentinel
    never arrived, i.e. the command was killed or timed out.
    """
    if _local_dev():
        return _mock_exec(cmd)

    name = _stunt_name()
    nonce = f"GOBBLE{uuid.uuid4().hex}"
    wrapped = _wrap_command(cmd, nonce, timeout_s)
    params = [("cmd", "bash"), ("cmd", "-lc"), ("cmd", wrapped)]

    started = time.perf_counter()
    response: httpx.Response = await gateway_call(
        _SPRITES,
        f"v1/sprites/{name}/exec",
        method="POST",
        params=params,
        headers={"Content-Type": "application/octet-stream"},
        content=b"",
        raw_response=True,
        timeout_s=float(timeout_s) + 30.0,
    )
    duration_s = time.perf_counter() - started
    parsed = parse_exec_response(response.content, nonce)
    parsed["duration_s"] = duration_s
    return parsed


async def create_checkpoint(comment: str) -> str:
    """Create a checkpoint on ``gobble-stunt`` and return its id.

    Uses the singular ``POST v1/sprites/{name}/checkpoint`` endpoint (the plural
    path is GET-only). Parses the NDJSON stream for the ``vN`` id and falls back
    to ``list_checkpoints()`` matched on comment if the stream omits it.
    """
    if _local_dev():
        return _mock_checkpoint_id()

    name = _stunt_name()
    response: httpx.Response = await gateway_call(
        _SPRITES,
        f"v1/sprites/{name}/checkpoint",
        method="POST",
        json={"comment": comment},
        raw_response=True,
        timeout_s=180.0,
    )
    if not response.is_success:
        raise CheckpointError(
            f"create_checkpoint failed: HTTP {response.status_code}: {response.text[:300]}"
        )

    events = parse_ndjson_events(response.content)
    err = stream_error(events)
    if err:
        raise CheckpointError(f"create_checkpoint stream error: {err}")

    checkpoint_id = extract_checkpoint_id(events)
    if checkpoint_id:
        return checkpoint_id

    # Fallback: find the newest checkpoint whose comment matches.
    for cp in await list_checkpoints():
        if cp.get("comment") == comment and isinstance(cp.get("id"), str):
            return cp["id"]
    raise CheckpointError("create_checkpoint: could not determine checkpoint id")


async def list_checkpoints() -> list[dict[str, Any]]:
    """List checkpoints on ``gobble-stunt`` (newest first, per the API)."""
    if _local_dev():
        return _mock_list_checkpoints()

    name = _stunt_name()
    result = await gateway_call(_SPRITES, f"v1/sprites/{name}/checkpoints", method="GET")
    if isinstance(result, list):
        return [cp for cp in result if isinstance(cp, dict)]
    return []


async def restore_checkpoint(checkpoint_id: str) -> dict[str, Any]:
    """Restore ``gobble-stunt`` to ``checkpoint_id`` and wait until ready.

    Returns ``{"restored": bool, "checkpoint_id": str, "status": str,
    "detail": str}``. ``restored`` is True only when the NDJSON stream completed
    without error AND the sprite came back to a ``warm``/``running`` status that
    answers a trivial exec.
    """
    if _local_dev():
        return {"restored": True, "checkpoint_id": checkpoint_id, "status": "running", "detail": "mock"}

    name = _stunt_name()
    response: httpx.Response = await gateway_call(
        _SPRITES,
        f"v1/sprites/{name}/checkpoints/{checkpoint_id}/restore",
        method="POST",
        raw_response=True,
        timeout_s=180.0,
    )
    if not response.is_success:
        return {
            "restored": False,
            "checkpoint_id": checkpoint_id,
            "status": "unknown",
            "detail": f"HTTP {response.status_code}: {response.text[:300]}",
        }

    events = parse_ndjson_events(response.content)
    err = stream_error(events)
    if err:
        return {"restored": False, "checkpoint_id": checkpoint_id, "status": "unknown", "detail": err}
    if not stream_completed(events):
        return {
            "restored": False,
            "checkpoint_id": checkpoint_id,
            "status": "unknown",
            "detail": "restore stream ended without a 'complete' event",
        }

    status = await _wait_until_ready(name)
    if status not in _READY_STATES:
        return {
            "restored": False,
            "checkpoint_id": checkpoint_id,
            "status": status,
            "detail": "sprite did not return to a ready state within timeout",
        }

    # Confirm the restored sprite actually answers a command.
    probe = await exec_on_stunt("echo gobble-ready", timeout_s=30)
    if probe.get("exit_code") != 0 or "gobble-ready" not in probe.get("stdout", ""):
        return {
            "restored": False,
            "checkpoint_id": checkpoint_id,
            "status": status,
            "detail": "post-restore exec probe failed",
        }

    return {"restored": True, "checkpoint_id": checkpoint_id, "status": status, "detail": "ok"}


async def _wait_until_ready(name: str) -> str:
    """Poll ``GET v1/sprites/{name}`` until status is ready or timeout."""
    deadline = time.monotonic() + _RESTORE_POLL_TIMEOUT_S
    status = "unknown"
    while time.monotonic() < deadline:
        try:
            info = await gateway_call(_SPRITES, f"v1/sprites/{name}", method="GET")
        except Exception:  # noqa: BLE001 - treat transient errors as "not ready yet"
            info = None
        if isinstance(info, dict):
            status = str(info.get("status") or "unknown")
            if status in _READY_STATES:
                return status
        await asyncio.sleep(_RESTORE_POLL_INTERVAL_S)
    return status


class CheckpointError(RuntimeError):
    """Raised when a checkpoint create/restore cannot be completed."""


# --------------------------------------------------------------------------- #
# Local-dev mock (only when GOBBLE_LOCAL_DEV=1)
# --------------------------------------------------------------------------- #
_MOCK_COUNTER = {"n": 0}


def _mock_checkpoint_id() -> str:
    _MOCK_COUNTER["n"] += 1
    return f"v{_MOCK_COUNTER['n']}"


def _mock_list_checkpoints() -> list[dict[str, Any]]:
    return [{"id": f"v{_MOCK_COUNTER['n']}", "comment": "mock", "create_time": "1970-01-01T00:00:00Z"}]


def _mock_exec(cmd: str) -> dict[str, Any]:
    return {
        "exit_code": 0,
        "stdout": f"[mock gobble-stunt] would run: {cmd}\n",
        "stderr": "",
        "duration_s": 0.0,
    }

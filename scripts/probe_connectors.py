"""Probe one cheap read-only endpoint on each Fly Sprites connector.

Usage:  python scripts/probe_connectors.py
Exits 1 if any connector fails. Probes do not consume budget buckets.
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from court import config, telemetry  # noqa: E402
from court.gateway import build_url  # noqa: E402

PROBE_PATHS: dict[str, str] = {
    "github": "user",
    "apify": "v2/actors?limit=1",
    "pinecone": "indexes",
    "openrouter": "v1/models",
    "sprites_api": "v1/sprites",
}

GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"


@dataclass(frozen=True, slots=True)
class ProbeResult:
    connector: str
    path: str
    status: int | None
    latency_ms: float
    error: str | None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


async def probe(client: httpx.AsyncClient, connector: str, path: str) -> ProbeResult:
    started = time.perf_counter()
    try:
        response = await client.get(build_url(connector, path))
    except (httpx.HTTPError, config.ConfigError) as exc:
        latency = (time.perf_counter() - started) * 1000.0
        result = ProbeResult(connector, path, None, latency, f"{type(exc).__name__}: {exc}")
    else:
        latency = (time.perf_counter() - started) * 1000.0
        error = None if response.is_success else response.text[:120].replace("\n", " ")
        result = ProbeResult(connector, path, response.status_code, latency, error)
    telemetry.log_tool_call(connector, "GET", path, result.status, result.latency_ms, result.ok, result.error)
    return result


def print_table(results: list[ProbeResult], use_color: bool) -> None:
    header = f"{'':2}{'CONNECTOR':<13}{'PATH':<20}{'HTTP':>6}{'LATENCY':>11}  DETAIL"
    print(header)
    print("-" * len(header))
    for r in results:
        color = (GREEN if r.ok else RED) if use_color else ""
        reset = RESET if use_color else ""
        mark = "OK" if r.ok else "XX"
        status = str(r.status) if r.status is not None else "---"
        print(
            f"{color}{mark:<2}{reset}{r.connector:<13}{r.path:<20}{status:>6}"
            f"{r.latency_ms:>9.0f}ms  {r.error or ''}"
        )


async def main() -> int:
    settings = config.get_settings()
    print(f"Config: {settings.source}\n")
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        results = await asyncio.gather(*(probe(client, c, p) for c, p in PROBE_PATHS.items()))
    print_table(list(results), sys.stdout.isatty())
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

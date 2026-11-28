"""Connector configuration and $0 budget caps.

Loads ``connectors.json`` (no secrets: only provider names and Fly Sprites
connection IDs) and resolves logical connector names to Fly gateway URLs.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping

DATA_DIR: Final[Path] = Path("data")
ARCHIVE_DIR: Final[Path] = Path("data/archive")
HUD_DB_PATH: Final[Path] = DATA_DIR / "hud.db"

GATEWAY_ROOT: Final[str] = "https://api.sprites.dev/v1/gateway"
CONNECTORS_FILE_ENV: Final[str] = "GOBBLE_CONNECTORS_FILE"
DEFAULT_CONNECTORS_FILE: Final[Path] = Path("connectors.json")

LOGICAL_CONNECTORS: Final[tuple[str, ...]] = (
    "github",
    "apify",
    "pinecone",
    "openrouter",
    "sprites_api",
)

# Hard $0 daily caps (reset at UTC midnight).
OPENROUTER_DAILY_MAX: Final[int] = 45
APIFY_RUNS_MAX: Final[int] = 12
PINECONE_RERANKS_MAX: Final[int] = 400

BUDGET_CAPS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "openrouter_daily_max": OPENROUTER_DAILY_MAX,
        "apify_runs_max": APIFY_RUNS_MAX,
        "pinecone_reranks_max": PINECONE_RERANKS_MAX,
    }
)

# Safe, secret-free fallback used for local dev and unit tests.
_FALLBACK_RAW: Final[dict[str, Any]] = {
    "stunt_sprite_name": "gobble-stunt",
    "pinecone_index_name": "gobble-court",
    "connectors": {
        "github": {"provider": "github", "connection_id": "local-dev-github"},
        "apify": {"provider": "apify", "connection_id": "local-dev-apify"},
        "pinecone": {"provider": "pinecone", "connection_id": "local-dev-pinecone"},
        "openrouter": {"provider": "openrouter", "connection_id": "local-dev-openrouter"},
        "sprites_api": {"provider": "custom_api", "connection_id": "local-dev-sprites-api"},
    },
}


class ConfigError(RuntimeError):
    """Raised when connectors.json is missing or malformed."""


@dataclass(frozen=True, slots=True)
class ConnectorConfig:
    name: str
    provider: str
    connection_id: str
    gateway_base_url: str | None = None

    @property
    def gateway_url(self) -> str:
        if self.gateway_base_url:
            return self.gateway_base_url.rstrip("/")
        return f"{GATEWAY_ROOT}/{self.provider}/{self.connection_id}"


@dataclass(frozen=True, slots=True)
class Settings:
    connectors: Mapping[str, ConnectorConfig]
    stunt_sprite_name: str
    pinecone_index_name: str
    source: str
    budget_caps: Mapping[str, int] = field(default_factory=lambda: BUDGET_CAPS)

    def connector(self, name: str) -> ConnectorConfig:
        try:
            return self.connectors[name]
        except KeyError as exc:
            known = ", ".join(sorted(self.connectors))
            raise ConfigError(f"Unknown connector {name!r}; known: {known}") from exc

    def gateway_url(self, name: str) -> str:
        return self.connector(name).gateway_url


def is_local_dev_or_test() -> bool:
    return (
        os.environ.get("GOBBLE_LOCAL_DEV") == "1"
        or "PYTEST_CURRENT_TEST" in os.environ
        or "pytest" in sys.modules
    )


def _parse(raw: Mapping[str, Any], source: str) -> Settings:
    connectors_raw = raw.get("connectors")
    if not isinstance(connectors_raw, Mapping):
        raise ConfigError(f"{source}: 'connectors' must be an object")

    connectors: dict[str, ConnectorConfig] = {}
    for name in LOGICAL_CONNECTORS:
        entry = connectors_raw.get(name)
        if not isinstance(entry, Mapping):
            raise ConfigError(f"{source}: missing connector {name!r}")
        provider = entry.get("provider")
        connection_id = entry.get("connection_id")
        base_url = entry.get("gateway_base_url")
        if not isinstance(provider, str) or not provider:
            raise ConfigError(f"{source}: connector {name!r} needs a 'provider'")
        if not isinstance(connection_id, str) or not connection_id:
            raise ConfigError(f"{source}: connector {name!r} needs a 'connection_id'")
        if base_url is not None and not isinstance(base_url, str):
            raise ConfigError(f"{source}: connector {name!r} 'gateway_base_url' must be a string")
        connectors[name] = ConnectorConfig(
            name=name,
            provider=provider,
            connection_id=connection_id,
            gateway_base_url=base_url or None,
        )

    if connectors["sprites_api"].provider != "custom_api":
        raise ConfigError(f"{source}: 'sprites_api' provider must be 'custom_api'")

    return Settings(
        connectors=MappingProxyType(connectors),
        stunt_sprite_name=str(raw.get("stunt_sprite_name") or "gobble-stunt"),
        pinecone_index_name=str(raw.get("pinecone_index_name") or "gobble-court"),
        source=source,
    )


def load_settings(path: Path | None = None) -> Settings:
    config_path = path or Path(os.environ.get(CONNECTORS_FILE_ENV, DEFAULT_CONNECTORS_FILE))
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{config_path}: invalid JSON ({exc})") from exc
        if not isinstance(raw, Mapping):
            raise ConfigError(f"{config_path}: top level must be an object")
        return _parse(raw, str(config_path))
    if is_local_dev_or_test():
        return _parse(_FALLBACK_RAW, "<local-dev-fallback>")
    raise ConfigError(
        f"{config_path} not found. Copy connectors.json.example to connectors.json "
        "and fill in the Fly Sprites connection IDs, or set GOBBLE_LOCAL_DEV=1."
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def resolve_gateway_url(connector_name: str) -> str:
    return get_settings().gateway_url(connector_name)


def ensure_data_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

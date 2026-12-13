"""Configuration. Everything comes from the environment, nothing is baked in.

There are no credentials in this package. Provider keys are read at call time by the
provider adapters, and only when a non-offline provider is selected.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    runs_dir: Path
    provider: str = "offline"
    redact: bool = True

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        settings = cls(
            data_dir=_env_path("STARTUP_OPS_DATA_DIR", REPO_ROOT / "data"),
            runs_dir=_env_path("STARTUP_OPS_RUNS_DIR", REPO_ROOT / "runs"),
            provider=os.environ.get("STARTUP_OPS_PROVIDER", "offline"),
            redact=os.environ.get("STARTUP_OPS_REDACT", "1") not in {"0", "false", "False"},
        )
        if overrides:
            from dataclasses import replace

            settings = replace(settings, **overrides)  # type: ignore[arg-type]
        return settings

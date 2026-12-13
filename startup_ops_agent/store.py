"""A tiny append-only JSONL store for tool side effects.

The tools in this repo write to local JSONL files instead of calling a CRM, a mail
provider or a payments API. The interface is the part that matters: swap `RunStore` for an
adapter around the real system and the agent, the guardrails and the evals stay the same.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunStore:
    run_dir: Path

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def append(self, name: str, record: dict[str, Any]) -> None:
        with self.path(name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    def read(self, name: str) -> list[dict[str, Any]]:
        path = self.path(name)
        if not path.exists():
            return []
        records = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def next_id(self, name: str, prefix: str, start: int = 1001) -> str:
        return f"{prefix}-{start + len(self.read(name))}"

#!/usr/bin/env python3
"""Rewrite the eval block in README.md from a fresh run.

    python scripts/update_readme.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.harness import run_all  # noqa: E402
from evals.run import MARKER_END, MARKER_START, format_markdown  # noqa: E402
from startup_ops_agent.config import Settings  # noqa: E402


def main() -> int:
    readme_path = ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    if MARKER_START not in text or MARKER_END not in text:
        print("README.md is missing the eval markers")
        return 1
    head, rest = text.split(MARKER_START, 1)
    _, tail = rest.split(MARKER_END, 1)
    block = f"{MARKER_START}\n{format_markdown(run_all(Settings.from_env())).strip()}\n{MARKER_END}"
    readme_path.write_text(head + block + tail, encoding="utf-8")
    print("README eval block updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())

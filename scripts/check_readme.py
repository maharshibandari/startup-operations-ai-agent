#!/usr/bin/env python3
"""Fail if the eval table in README.md is not what the suite produces right now.

This is what stops the README from drifting into numbers nobody can reproduce. CI runs it
on every push.

    python scripts/check_readme.py
"""
from __future__ import annotations

import difflib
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
        print(f"README.md is missing the {MARKER_START} / {MARKER_END} markers")
        return 1
    published = text.split(MARKER_START, 1)[1].split(MARKER_END, 1)[0].strip()
    generated = format_markdown(run_all(Settings.from_env())).strip()
    if published != generated:
        print("README eval block is stale. Differences (README vs a fresh run):")
        for line in difflib.unified_diff(
            published.splitlines(), generated.splitlines(), "README.md", "fresh run", lineterm="", n=2
        ):
            print(line)
        print("\nRegenerate it with: python scripts/update_readme.py")
        return 1
    print("README eval block matches a fresh run")
    return 0


if __name__ == "__main__":
    sys.exit(main())

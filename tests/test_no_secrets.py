"""Nothing in this repository should look like a credential or a personal phone number."""
from __future__ import annotations

import re
from pathlib import Path

from startup_ops_agent.config import REPO_ROOT

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "runs", "build", "dist", ".venv"}
SKIP_FILES = {"test_no_secrets.py", "package-lock.json"}

# built from pieces so this file does not itself contain the thing it forbids
PATTERNS = {
    "openai-style key": re.compile(r"sk-[A-Za-z0-9]{16,}"),
    "aws access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    "slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "private key block": re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY"),
    "hardcoded bearer": re.compile(r"Bearer [A-Za-z0-9._-]{20,}"),
    # class-based, so this file does not carry the number it forbids
    "indian mobile number": re.compile(r"\+91[\s-]?[6-9]\d{4}[\s-]?\d{5}"),
    "bare indian mobile": re.compile(r"(?<![\d-])[6-9]\d{9}(?![\d-])"),
}


def _text_files():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        # only look at parts below the repo root: a checkout that happens to live in a
        # directory called "build" must still be scanned
        relative = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in relative.parts[:-1]):
            continue
        if path.name in SKIP_FILES:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".gif", ".zip", ".ico"}:
            continue
        yield path


def test_no_credentials_or_personal_numbers_are_committed():
    findings = []
    for path in _text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                findings.append(f"{path.relative_to(REPO_ROOT)}: {label}")
    assert findings == [], findings


def test_environment_is_the_only_source_of_configuration():
    config = (REPO_ROOT / "startup_ops_agent" / "config.py").read_text(encoding="utf-8")
    assert "os.environ" in config
    for provider in ("openai.py", "anthropic.py"):
        source = (REPO_ROOT / "startup_ops_agent" / "providers" / provider).read_text(encoding="utf-8")
        assert "os.environ" in source

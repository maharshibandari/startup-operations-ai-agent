from __future__ import annotations

import re
from pathlib import Path

from startup_ops_agent.config import REPO_ROOT
from startup_ops_agent.demo import record_demo, render_page

FULL_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def test_record_demo_runs_the_three_scenarios(settings):
    runs = record_demo(settings)
    assert [scenario.run_id for scenario, _ in runs] == ["demo-refund", "demo-churn", "demo-refusal"]
    statuses = [state.status for _, state in runs]
    assert statuses == ["completed", "completed", "refused"]
    for _, state in runs:
        assert state.events


def test_the_page_labels_itself_as_a_recording(settings):
    runs = record_demo(settings)
    page = render_page(runs, command="python -m startup_ops_agent.demo --out docs/index.html")
    assert "Recorded run" in page
    assert "not a live chat" in page
    assert "python -m startup_ops_agent.demo" in page
    assert "sha256:" in page
    assert "no server behind it" in page
    for run_id in ("demo-refund", "demo-churn", "demo-refusal"):
        assert run_id in page


def test_the_page_contains_no_unredacted_email(settings):
    runs = record_demo(settings)
    page = render_page(runs, command="cmd")
    assert FULL_EMAIL.findall(page) == []


def test_the_committed_page_is_present_and_labelled():
    page = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "Recorded run" in page
    assert "startup_ops_agent.demo" in page
    assert (REPO_ROOT / "docs" / "demo-trace.json").exists()
    assert (REPO_ROOT / "docs" / ".nojekyll").exists()


def test_the_committed_trace_matches_the_page_shape():
    import json

    traces = json.loads((REPO_ROOT / "docs" / "demo-trace.json").read_text(encoding="utf-8"))
    assert len(traces) == 3
    for trace in traces:
        assert trace["status"] in {"completed", "refused"}
        assert trace["events"]

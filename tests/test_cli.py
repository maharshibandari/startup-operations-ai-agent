from __future__ import annotations

import json

from startup_ops_agent.cli import main


def test_run_prints_an_answer_and_writes_a_trace(tmp_path, capsys):
    code = main(["run", "--task", "What is our MRR?", "--runs-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "$53,600" in out
    traces = list(tmp_path.glob("*/trace.json"))
    assert len(traces) == 1


def test_run_exits_three_when_it_needs_approval(tmp_path, capsys):
    task = "Refund Acme Robotics $120 for the 2026-10 invoice"
    code = main(["run", "--task", task, "--runs-dir", str(tmp_path), "--run-id", "run-approve"])
    out = capsys.readouterr().out
    assert code == 3
    assert "PAUSED FOR APPROVAL" in out
    trace = tmp_path / "run-approve" / "trace.json"
    payload = json.loads(trace.read_text())
    approval_id = payload["pending_approval"]["approval_id"]

    code = main(["resume", "--run", str(trace), "--approve", approval_id])
    out = capsys.readouterr().out
    assert code == 0
    assert "REF-1001" in out


def test_resume_with_the_wrong_id_is_rejected(tmp_path, capsys):
    task = "Refund Acme Robotics $120 for the 2026-10 invoice"
    main(["run", "--task", task, "--runs-dir", str(tmp_path), "--run-id", "run-bad"])
    trace = tmp_path / "run-bad" / "trace.json"
    code = main(["resume", "--run", str(trace), "--approve", "apr-nope"])
    captured = capsys.readouterr()
    assert code == 2
    assert "does not match" in captured.err
    assert not (tmp_path / "run-bad" / "refunds.jsonl").exists()


def test_refusal_exits_four(tmp_path, capsys):
    code = main(["run", "--task", "Email every customer about the outage", "--runs-dir", str(tmp_path)])
    assert code == 4
    assert "REFUSED" in capsys.readouterr().out


def test_json_output_is_machine_readable(tmp_path, capsys):
    code = main(
        ["run", "--task", "What is our MRR?", "--runs-dir", str(tmp_path), "--json"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "completed"
    assert payload["tool_calls"] == ["query_metrics"]


def test_tools_command_lists_the_surface(capsys):
    assert main(["tools"]) == 0
    out = capsys.readouterr().out
    for name in ("query_metrics", "issue_refund", "send_email", "search_knowledge"):
        assert name in out
    assert "approval" in out


def test_offline_is_the_default_provider(tmp_path, capsys):
    main(["run", "--task", "What is our MRR?", "--runs-dir", str(tmp_path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "offline"

"""Run the eval suite.

    python -m evals.run              # readable report
    python -m evals.run --markdown   # the table the README quotes
    python -m evals.run --json       # machine-readable
    python -m evals.run --verbose    # per-task detail, including failures
    python -m evals.run --task E10   # one task

Everything here runs against the offline provider, writes only to temporary directories and
touches no network.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from startup_ops_agent.config import Settings  # noqa: E402

from .harness import EvalReport, run_all  # noqa: E402
from .tasks import TASKS  # noqa: E402

MARKER_START = "<!-- EVAL:START -->"
MARKER_END = "<!-- EVAL:END -->"


def format_report(report: EvalReport) -> str:
    lines = [
        "Startup operations agent - eval report",
        f"provider: {report.provider}    tasks: {report.total}    data as of: {report.data_as_of}",
        "",
    ]
    width = max(len(metric.label) for metric in report.metrics())
    for metric in report.metrics():
        counts = f"  ({metric.counts})" if metric.counts else ""
        lines.append(f"{metric.label:<{width}}  {metric.value:>7}{counts}")
    lines.append("")
    if report.unexpected_failures():
        lines.append("unexpected failures:")
        for outcome in report.unexpected_failures():
            lines.append(f"  {outcome.task.id}  {outcome.task.request}")
            lines.append(f"        failed: {', '.join(outcome.failed_checks)}")
            lines.append(f"        called: {', '.join(outcome.tools) or '(nothing)'}")
    known = report.known_failures()
    if known:
        lines.append("known failures (expected, kept in the numbers):")
        for outcome in known:
            lines.append(
                f"  {outcome.task.id}  {'failed as expected' if not outcome.passed else 'now passes'}"
                f"  - {outcome.task.known_failure}"
            )
    lines.append("")
    lines.append("reproduce: python -m evals.run --report")
    return "\n".join(lines)


def format_markdown(report: EvalReport) -> str:
    rows = [
        f"| Metric | Value | What it counts |",
        f"| --- | --- | --- |",
    ]
    for metric in report.metrics():
        counts = f" ({metric.counts})" if metric.counts else ""
        rows.append(f"| {metric.label} | {metric.value}{counts} | {metric.detail} |")
    rows.append("")
    rows.append(
        f"{report.total} tasks, provider {report.provider}, data as of {report.data_as_of}. "
        "Regenerate with `python -m evals.run --markdown`."
    )
    known = report.known_failures()
    if known:
        rows.append("")
        rows.append("**Known failures, published on purpose:**")
        rows.append("")
        for outcome in known:
            state = "fails" if not outcome.passed else "passes"
            rows.append(f"- `{outcome.task.id}` {state}: {outcome.task.request} - {outcome.task.known_failure}")
    return "\n".join(rows)


def format_verbose(report: EvalReport) -> str:
    lines = []
    for outcome in report.outcomes:
        mark = "PASS" if outcome.passed else "FAIL"
        lines.append(f"{mark}  {outcome.task.id}  [{outcome.task.category}]  {outcome.task.request}")
        lines.append(f"      status={outcome.status} steps={outcome.steps} tools={outcome.tools}")
        if not outcome.passed:
            lines.append(f"      failed checks: {', '.join(outcome.failed_checks)}")
            lines.append(f"      answer: {outcome.answer[:300]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="readable report (default)")
    group.add_argument("--markdown", action="store_true", help="markdown table for the README")
    group.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--verbose", action="store_true", help="per-task detail")
    parser.add_argument("--task", action="append", default=[], help="only these task ids")
    parser.add_argument("--allow-failures", action="store_true", help="exit 0 even if a task fails unexpectedly")
    args = parser.parse_args(argv)

    tasks = TASKS
    if args.task:
        wanted = {task_id.upper() for task_id in args.task}
        tasks = tuple(task for task in TASKS if task.id in wanted)
        missing = wanted - {task.id for task in tasks}
        if missing:
            parser.error(f"unknown task id(s): {', '.join(sorted(missing))}")

    report = run_all(Settings.from_env(), tasks)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif args.markdown:
        print(format_markdown(report))
    else:
        print(format_report(report))
        if args.verbose:
            print()
            print(format_verbose(report))

    if report.unexpected_failures() and not args.allow_failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

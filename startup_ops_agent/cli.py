"""Command line: run a task, resume it after approval, list the tools, record the demo."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .config import Settings
from .errors import AgentError
from .demo import record_demo, render_page
from .loop import Agent, AgentConfig, RunState
from .providers import PROVIDER_NAMES, get_provider, provider_from_env
from .store import RunStore
from .tools import build_registry

EXIT_COMPLETED = 0
EXIT_FAILED = 1
EXIT_AWAITING_APPROVAL = 3
EXIT_REFUSED = 4


def _build_agent(settings: Settings, run_dir: Path, provider_name: str | None) -> Agent:
    store = RunStore(run_dir)
    registry = build_registry(settings, store)
    if provider_name:
        provider = (
            get_provider("offline", data_dir=settings.data_dir)
            if provider_name == "offline"
            else get_provider(provider_name)
        )
    else:
        provider = provider_from_env(data_dir=settings.data_dir)
    return Agent(provider, registry, AgentConfig())


def render_text(state: RunState) -> str:
    lines: list[str] = []
    lines.append(f"TASK      {state.task}")
    lines.append(f"RUN       {state.run_id}   provider={state.provider}")
    lines.append("")
    for event in state.events:
        kind = event.get("type")
        step = event.get("step", 0)
        if kind == "provider_turn":
            lines.append(f"[{step}] model call")
            if event.get("text"):
                lines.append(f"     {event['text']}")
            for call in event.get("tool_calls") or []:
                args = json.dumps(call["arguments"], ensure_ascii=False)
                lines.append(f"     -> {call['name']}({args})")
        elif kind == "tool_result":
            result = event["result"]
            status = "ok" if result["ok"] else f"error:{result.get('error_code')}"
            attempts = f" after {result['attempts']} attempts" if result["attempts"] > 1 else ""
            lines.append(f"     <- {result['name']} {status}{attempts}")
            if not result["ok"]:
                lines.append(f"        {result.get('error')}")
                if result.get("hint"):
                    lines.append(f"        hint: {result['hint']}")
        elif kind == "approval_required":
            approval = event["approval"]
            lines.append("")
            lines.append("  PAUSED FOR APPROVAL")
            lines.append(f"     {approval['summary']}")
            lines.append(f"     risk={approval['risk']}  id={approval['approval_id']}")
            lines.append(
                f"     resume with: startup-ops resume --run <trace.json> --approve {approval['approval_id']}"
            )
            lines.append("")
        elif kind == "approval_granted":
            lines.append(f"  approved {event['approval']['approval_id']}")
        elif kind == "approval_denied":
            lines.append(f"  approval declined for {event['approval']['approval_id']}")
        elif kind == "refusal":
            lines.append(f"  REFUSED ({event['refusal']['rule_id']}): {event['refusal']['reason']}")
        elif kind == "failure":
            lines.append(f"  FAILED: {event['reason']}")
    lines.append("")
    if state.final_answer:
        lines.append("ANSWER")
        for line in state.final_answer.splitlines():
            lines.append(f"  {line}")
    else:
        lines.append(f"STATUS    {state.status}")
    lines.append("")
    lines.append(
        f"steps={state.steps} tool_calls={len(state.tool_calls)} "
        f"errors={state.tool_errors} status={state.status}"
    )
    return "\n".join(lines)


def _exit_code(state: RunState) -> int:
    return {
        "completed": EXIT_COMPLETED,
        "awaiting_approval": EXIT_AWAITING_APPROVAL,
        "refused": EXIT_REFUSED,
    }.get(state.status, EXIT_FAILED)


def cmd_run(args: argparse.Namespace) -> int:
    settings = Settings.from_env(runs_dir=Path(args.runs_dir)) if args.runs_dir else Settings.from_env()
    run_id = args.run_id or "run-" + hashlib.sha256(args.task.encode("utf-8")).hexdigest()[:8]
    run_dir = Path(settings.runs_dir) / run_id
    agent = _build_agent(settings, run_dir, args.provider)
    state = agent.run(args.task, run_id=run_id)
    trace_path = state.save(run_dir / "trace.json", redact=settings.redact)
    if args.json:
        print(json.dumps(state.to_dict(redact=settings.redact), indent=2, ensure_ascii=False))
    else:
        print(render_text(state))
        print(f"trace     {trace_path}")
    return _exit_code(state)


def cmd_resume(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    trace_path = Path(args.run)
    state = RunState.load(trace_path)
    agent = _build_agent(settings, trace_path.parent, state.provider)
    state = agent.resume(state, approved_ids=args.approve, deny=args.deny)
    state.save(trace_path, redact=settings.redact)
    if args.json:
        print(json.dumps(state.to_dict(redact=settings.redact), indent=2, ensure_ascii=False))
    else:
        print(render_text(state))
        print(f"trace     {trace_path}")
    return _exit_code(state)


def cmd_tools(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    import tempfile

    registry = build_registry(settings, RunStore(Path(tempfile.mkdtemp(prefix="startup-ops-"))))
    width = max(len(spec.name) for spec in registry.specs())
    for spec in registry.specs():
        gate = "approval" if spec.risk in {"external", "money"} else "-"
        print(f"{spec.name:<{width}}  {spec.risk:<14} {gate:<9} {spec.description.splitlines()[0]}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    runs = record_demo(settings)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_page(runs, command="python -m startup_ops_agent.demo --out " + str(out)), encoding="utf-8")
    traces = Path(args.traces or out.parent / "demo-trace.json")
    traces.write_text(
        json.dumps([state.to_dict(redact=settings.redact) for _, state in runs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(f"wrote {traces}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="startup-ops",
        description="A multi-step startup operations agent with an approval boundary.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run one task through the agent loop")
    run_p.add_argument("--task", required=True, help="the request, in plain language")
    run_p.add_argument("--provider", choices=PROVIDER_NAMES, default=None)
    run_p.add_argument("--run-id", default=None)
    run_p.add_argument("--runs-dir", default=None, help="where to write the trace (default: runs/)")
    run_p.add_argument("--json", action="store_true", help="print the trace as JSON")
    run_p.set_defaults(func=cmd_run)

    resume_p = sub.add_parser("resume", help="resume a run that is waiting for approval")
    resume_p.add_argument("--run", required=True, help="path to the trace.json of a paused run")
    resume_p.add_argument("--approve", action="append", default=[], help="approval id or digest")
    resume_p.add_argument("--deny", action="store_true", help="decline the pending action")
    resume_p.add_argument("--json", action="store_true")
    resume_p.set_defaults(func=cmd_resume)

    tools_p = sub.add_parser("tools", help="list the tool surface and which tools are gated")
    tools_p.set_defaults(func=cmd_tools)

    demo_p = sub.add_parser("demo", help="record the demo runs and write the static page")
    demo_p.add_argument("--out", default="docs/index.html")
    demo_p.add_argument("--traces", default=None)
    demo_p.set_defaults(func=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except AgentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

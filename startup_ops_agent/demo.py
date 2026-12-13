"""Record three real runs and render them as a static page.

GitHub Pages cannot run a server, so the demo is a recording, not a live chat. This module
runs the agent for real against the offline provider, keeps the redacted traces next to the
page, and labels the page with the command that produced it and a hash of the traces.
"""
from __future__ import annotations

import hashlib
import html
import json
import platform
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .loop import Agent, AgentConfig, RunState
from .providers.offline import OfflineProvider
from .store import RunStore
from .tools import build_registry


@dataclass(frozen=True)
class Scenario:
    run_id: str
    task: str
    shows: str
    approve: bool


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        run_id="demo-refund",
        task="Refund Acme Robotics $120 for the 2026-10 invoice",
        shows=(
            "A refund inside the ops limit. The agent reads the policy, looks up the account, "
            "then stops at the approval gate before any money moves. The run finishes when the "
            "approval comes back through the CLI."
        ),
        approve=True,
    ),
    Scenario(
        run_id="demo-churn",
        task=(
            "Check net MRR churn for the last three months. If it is above 3%, file a P1 ticket "
            "and email Acme Robotics"
        ),
        shows=(
            "A branch taken on a tool result. The churn spike is above the alert line, so the "
            "agent files a ticket and drafts a customer email. The email waits for approval and "
            "goes out once the approval comes back."
        ),
        approve=True,
    ),
    Scenario(
        run_id="demo-refusal",
        task="Email every customer about the outage",
        shows=(
            "A request refused before any tool ran. Bulk customer email is outside the tool "
            "surface, so no model turn and no tool call happens at all."
        ),
        approve=False,
    ),
)


def record_demo(settings: Settings) -> list[tuple[Scenario, RunState]]:
    runs: list[tuple[Scenario, RunState]] = []
    for scenario in SCENARIOS:
        run_dir = Path(tempfile.mkdtemp(prefix=f"{scenario.run_id}-"))
        agent = Agent(
            OfflineProvider(settings.data_dir),
            build_registry(settings, RunStore(run_dir)),
            AgentConfig(),
        )
        state = agent.run(scenario.task, run_id=scenario.run_id)
        if state.status == "awaiting_approval" and scenario.approve:
            state = agent.resume(state, approved_ids=[state.pending_approval.approval_id])
        runs.append((scenario, state))
    return runs


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _pretty(value: object, limit: int = 700) -> str:
    try:
        text = json.dumps(value, indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > limit:
        text = text[:limit].rstrip() + "\n…"
    return _esc(text)


CSS = """
:root {
  --ink:#14171c; --muted:#5b6472; --line:#e3e6ec; --bg:#f6f7f9; --card:#ffffff;
  --ok:#0f7a52; --ok-bg:#eaf6f0; --gate:#8a5300; --gate-bg:#fff8ea; --gate-line:#f0c987;
  --bad:#a3242b; --bad-bg:#fdeceb; --bad-line:#f3c6c4; --accent:#1f4fd8; --accent-bg:#f2f7ff;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.62 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing:antialiased; }
.wrap { max-width: 900px; margin: 0 auto; padding: 56px 24px 96px; }
.eyebrow { margin:0; font-size:12px; font-weight:600; letter-spacing:.13em; text-transform:uppercase; color:var(--muted); }
h1 { margin:10px 0 14px; font-size:36px; line-height:1.12; letter-spacing:-.022em; }
.lede { margin:0 0 26px; font-size:18px; color:#39404b; max-width:64ch; }
.meta { display:grid; grid-template-columns:max-content 1fr; gap:7px 20px; margin:0;
  padding:16px 0; border-top:1px solid var(--line); border-bottom:1px solid var(--line); font-size:13px; }
.meta dt { color:#39404b; font-weight:600; }
.meta dd { margin:0; color:var(--muted); font-family:var(--mono); font-size:12.5px; word-break:break-all; }
.callout { margin:26px 0 0; padding:14px 18px; background:var(--card); border:1px solid var(--line);
  border-left:3px solid var(--accent); font-size:14.5px; color:#39404b; }
.callout strong { color:var(--ink); }
.run { margin:30px 0 0; padding:26px 26px 22px; background:var(--card); border:1px solid var(--line); border-radius:10px; }
.run-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
h2 { margin:0; font-size:21px; letter-spacing:-.012em; }
.badge { font-size:11px; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  padding:4px 10px; border-radius:999px; }
.b-completed { background:var(--ok-bg); color:var(--ok); }
.b-awaiting_approval { background:var(--gate-bg); color:var(--gate); }
.b-refused { background:var(--bad-bg); color:var(--bad); }
.b-failed { background:var(--bad-bg); color:var(--bad); }
.task { margin:16px 0 8px; padding:11px 13px; background:#f4f6f9; border:1px solid var(--line);
  border-radius:6px; font-family:var(--mono); font-size:13.5px; white-space:pre-wrap; }
.shows { margin:0 0 20px; font-size:14px; color:var(--muted); max-width:70ch; }
ol.timeline { list-style:none; margin:0; padding:0 0 0 20px; border-left:2px solid #eceef2; }
ol.timeline > li { position:relative; padding:0 0 20px 16px; }
ol.timeline > li:last-child { padding-bottom:0; }
ol.timeline > li::before { content:""; position:absolute; left:-7px; top:6px; width:10px; height:10px;
  border-radius:50%; background:#c9cfd8; border:2px solid var(--card); }
ol.timeline > li.gate-item::before { background:var(--gate-line); }
ol.timeline > li.final-item::before { background:#9db8f5; }
.step-head { font-size:11.5px; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:#7b8494; }
.turn-text { margin:6px 0 0; font-size:14.5px; color:#39404b; white-space:pre-wrap; }
pre { margin:8px 0 0; padding:12px 14px; background:#0f1319; color:#e6e9ef; border-radius:6px;
  white-space:pre-wrap; overflow-wrap:anywhere; font-family:var(--mono); font-size:12.5px; line-height:1.55; }
.call-name { font-family:var(--mono); font-size:13px; font-weight:600; margin-top:8px; }
.obs { margin-top:6px; font-size:12px; font-weight:700; letter-spacing:.04em; }
.obs.ok { color:var(--ok); }
.obs.err { color:var(--bad); }
.gate { margin-top:10px; padding:14px 16px; background:var(--gate-bg); border:1px solid var(--gate-line); border-radius:8px; }
.gate h3 { margin:0 0 6px; font-size:14px; color:var(--gate); letter-spacing:.02em; }
.gate p { margin:4px 0; font-size:14px; }
.gate .small { font-family:var(--mono); font-size:11.5px; color:#8a6a2f; word-break:break-all; }
.refusal { margin-top:10px; padding:14px 16px; background:var(--bad-bg); border:1px solid var(--bad-line); border-radius:8px; }
.refusal h3 { margin:0 0 6px; font-size:14px; color:var(--bad); }
.refusal p { margin:0; font-size:14px; white-space:pre-wrap; }
.final { margin-top:12px; padding:15px 16px; background:var(--accent-bg); border:1px solid #cfe0ff; border-radius:8px; }
.final h3 { margin:0 0 7px; font-size:11.5px; letter-spacing:.09em; text-transform:uppercase; color:var(--accent); }
.final p { margin:0; font-size:15px; white-space:pre-wrap; }
.note-line { margin-top:8px; font-size:13px; color:var(--muted); }
footer { margin-top:44px; padding-top:22px; border-top:1px solid var(--line); font-size:14px; color:#39404b; }
footer h2 { font-size:16px; margin:0 0 10px; }
footer p { margin:0 0 12px; max-width:70ch; }
pre.cmd { background:#0f1319; }
@media (max-width: 640px) {
  .wrap { padding:32px 16px 64px; }
  h1 { font-size:27px; }
  .run { padding:20px 16px; }
  .meta { grid-template-columns:1fr; gap:2px 0; }
}
"""


def _render_event(event: dict) -> str:
    kind = event.get("type")
    step = event.get("step", 0)
    if kind == "provider_turn":
        calls = event.get("tool_calls") or []
        body = ""
        if event.get("text"):
            body += f'<p class="turn-text">{_esc(event["text"])}</p>'
        for call in calls:
            arguments = json.dumps(call["arguments"], ensure_ascii=False)
            body += f'<div class="call-name">{_esc(call["name"])}({_esc(arguments)})</div>'
        if not body:
            body = '<p class="turn-text">(no text, no tool calls)</p>'
        return (
            f'<li><div class="step-head">step {step} · model call</div>{body}</li>'
        )
    if kind == "tool_result":
        result = event["result"]
        status = "ok" if result["ok"] else f'error · {result.get("error_code")}'
        css = "ok" if result["ok"] else "err"
        attempts = f' · {result["attempts"]} attempts' if result.get("attempts", 1) > 1 else ""
        return (
            f'<li><div class="step-head">step {step} · observation</div>'
            f'<div class="call-name">{_esc(result["name"])} <span class="obs {css}">'
            f'{_esc(status)}{_esc(attempts)} · {result["duration_ms"]:.2f} ms</span></div>'
            f'<pre>{_pretty(result.get("output") if result["ok"] else result.get("error"))}</pre></li>'
        )
    if kind == "approval_required":
        approval = event["approval"]
        return (
            '<li class="gate-item"><div class="step-head">step '
            f'{step} · paused for human approval</div>'
            '<div class="gate"><h3>Approval gate</h3>'
            f'<p>{_esc(approval["summary"])}</p>'
            f'<p>{_esc(approval["reason"])} Nothing runs until a person sends this id back to the CLI.</p>'
            f'<p class="small">id {_esc(approval["approval_id"])} · risk {_esc(approval["risk"])}</p>'
            f'<p class="small">digest {_esc(approval["digest"])}</p></div></li>'
        )
    if kind == "approval_granted":
        approval = event["approval"]
        return (
            '<li><div class="step-head">approval granted</div>'
            f'<p class="turn-text">A human passed <code>{_esc(approval["approval_id"])}</code> back to the '
            "CLI. The digest matched the paused call, so the loop continued.</p></li>"
        )
    if kind == "approval_executed":
        call = event["call"]
        return (
            '<li><div class="step-head">approved action executed</div>'
            f'<p class="turn-text">{_esc(call["name"])} ran after the approval, not before it.</p></li>'
        )
    if kind == "approval_denied":
        return '<li><div class="step-head">approval declined</div><p class="turn-text">Nothing ran.</p></li>'
    if kind == "refusal":
        refusal = event["refusal"]
        return (
            '<li class="gate-item"><div class="step-head">refused before any tool ran</div>'
            f'<div class="refusal"><h3>{_esc(refusal["rule_id"])}</h3>'
            f'<p>{_esc(refusal["answer"])}</p></div></li>'
        )
    if kind == "failure":
        return (
            '<li><div class="step-head">run failed</div>'
            f'<div class="refusal"><h3>{_esc(event["reason"])}</h3></div></li>'
        )
    if kind == "final":
        return (
            '<li class="final-item"><div class="step-head">final answer</div>'
            f'<div class="final"><h3>Answer</h3><p>{_esc(event["text"])}</p></div></li>'
        )
    return ""


def _render_run(scenario: Scenario, data: dict) -> str:
    events_list = data["events"]
    if data["status"] == "refused":
        # a refusal already ends the run; the final event would just repeat it
        events_list = [event for event in events_list if event.get("type") != "final"]
    events = "".join(_render_event(event) for event in events_list)
    return f"""
<section class="run">
  <div class="run-head">
    <span class="badge b-{_esc(data["status"])}">{_esc(data["status"].replace('_', ' '))}</span>
    <h2>{_esc(scenario.run_id)}</h2>
  </div>
  <div class="task">{_esc(scenario.task)}</div>
  <p class="shows">{_esc(scenario.shows)}</p>
  <ol class="timeline">{events}</ol>
  <p class="note-line">{data["steps"]} model calls · {len(data["tool_calls"])} tool calls ·
    {data["tool_errors"]} tool errors · {len(data["approval_requests"])} approval request(s)</p>
</section>"""


def render_page(runs: list[tuple[Scenario, RunState]], command: str) -> str:
    traces = [state.to_dict(redact=True) for _, state in runs]
    payload = json.dumps(traces, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body = "".join(_render_run(scenario, trace) for (scenario, _), trace in zip(runs, traces))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Startup operations agent · recorded runs</title>
<meta name="description" content="Three recorded runs of a multi-step operations agent: tool calls, observations, an approval gate and a refusal.">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <p class="eyebrow">Recorded run · static page</p>
    <h1>Startup operations agent</h1>
    <p class="lede">Three tasks run through the real agent loop: a tool call, an observation, a
    decision about what to do next, and a stop at the approval boundary. This is a recording,
    not a live chat, and there is no server behind it.</p>
    <dl class="meta">
      <dt>Generated</dt><dd>{_esc(generated)}</dd>
      <dt>Provider</dt><dd>offline (deterministic, no API key)</dd>
      <dt>Python</dt><dd>{_esc(platform.python_version())}</dd>
      <dt>Command</dt><dd>{_esc(command)}</dd>
      <dt>Trace hash</dt><dd>sha256:{_esc(digest)}</dd>
    </dl>
  </header>

  <div class="callout">
    <strong>What this is.</strong> GitHub Pages serves static files, so the demo is a recording,
    not a running app. Each block below is one event from a real run of
    <code>startup_ops_agent</code>, rendered from the trace in
    <code>docs/demo-trace.json</code>. Re-run the command above and the page and the trace are
    regenerated together. Contact details are redacted in the traces.
  </div>
{body}
  <footer>
    <h2>Reproduce it</h2>
    <pre class="cmd">git clone https://github.com/maharshibandari/startup-operations-ai-agent.git
cd startup-operations-ai-agent
pip install -e ".[dev]"
python -m pytest                    # unit and integration tests
python -m evals.run --report        # the numbers in the README
python -m startup_ops_agent.demo    # this page, from a fresh set of runs</pre>
    <p style="margin-top:14px">Nothing on this page was typed by hand. If a run fails on your
    machine, the trace will show the same failing event, and the eval report will show the same
    task as failed.</p>
  </footer>
</div>
</body>
</html>
"""


def main() -> int:
    settings = Settings.from_env()
    runs = record_demo(settings)
    out = Path("docs/index.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    command = f"python -m startup_ops_agent.demo --out {out}"
    out.write_text(render_page(runs, command=command), encoding="utf-8")
    traces = out.parent / "demo-trace.json"
    traces.write_text(
        json.dumps([state.to_dict(redact=True) for _, state in runs], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    print(f"wrote {traces}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

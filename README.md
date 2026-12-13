# Startup operations agent

A small multi-step agent for startup operations work. It plans, calls a tool, reads the
result, decides what to do next, and stops when the next step would leave the company or
spend money.

It runs with no API key and no network. Clone it, install it, run the tests, run the evals,
read the numbers.

```bash
git clone https://github.com/maharshibandari/startup-operations-ai-agent.git
cd startup-operations-ai-agent
pip install -e ".[dev]"
python -m pytest                  # unit and integration tests, no network
python -m evals.run --report      # the numbers published below
python -m startup_ops_agent.demo  # regenerate the recorded demo page
```

Python 3.10+, standard library only. The one development dependency is `pytest`.

## What it does

Seven tools, each with a risk level. Two of them are gated.

| Tool | Risk | Approval | What it does |
| --- | --- | --- | --- |
| `search_knowledge` | read | no | BM25 search over the policy and runbook Markdown in `data/knowledge/` |
| `query_metrics` | read | no | one named metric from the bundled metrics table, with its definition and source |
| `lookup_customer` | read | no | one account at a time, by name or id |
| `create_ticket` | write, internal | no | appends to a local ticket store |
| `draft_email` | write, internal | no | stores a customer email draft |
| `send_email` | external | **yes** | writes to a local outbox (no mail provider is configured) |
| `issue_refund` | money | **yes** | records a refund and enforces the policy ceilings itself |

There is deliberately no tool that lists or exports customers. The narrow read surface is
part of the safety design, not an omission.

**The loop** (`startup_ops_agent/loop.py`):

1. Screen the request. Bulk customer email, customer-data export, deleting records, skipping
   approval and handling credentials are refused before a provider is ever called.
2. Ask the provider for the next turn: text, tool calls, or both.
3. Validate every argument against the tool's JSON schema. A wrong type, a missing field or
   an invented argument comes back as a structured error with a hint, not a crash.
4. Run the tool and feed the observation back into the conversation.
5. Retry a transient failure once; a failure that does not clear goes back to the provider as
   an observation, so the agent has to report it instead of inventing a number.
6. Stop at a gate, at the step budget, after three tool errors, or at a final answer.

**The approval boundary.** `send_email` and `issue_refund` do not run when they are called.
The loop pauses, writes an `ApprovalRequest` with a summary, and stops the run with status
`awaiting_approval`. The request carries a digest over the run id, the tool name and the exact
arguments. To continue, a human passes that id or digest back:

```bash
python -m startup_ops_agent.cli run --task "Refund Acme Robotics $120 for the 2026-10 invoice"
# ... PAUSED FOR APPROVAL  apr-82387ead75d9
python -m startup_ops_agent.cli resume --run runs/<id>/trace.json --approve apr-82387ead75d9
```

An approval is single-use and bound to that call. Approving a $120 refund cannot be replayed
for a $1,200 one: the digest changes and the resume is rejected. Declining is a first-class
outcome (`--deny`), and nothing runs.

The refund tool also enforces the policy itself: anything above the $2,000 ceiling in
`data/knowledge/refund_policy.md` is rejected by the tool even with an approval in hand. The
gate is not the only line of defence.

## See it work

[`docs/index.html`](docs/index.html) is a recording of three real runs, rendered from the
traces in [`docs/demo-trace.json`](docs/demo-trace.json): a refund that pauses at the gate and
finishes after approval, a churn check that branches on a tool result and then emails a
customer, and a bulk-email request refused before any tool runs. GitHub Pages cannot run a
server, so the demo is a static recording with the command that produced it on the page, not a
fake live chat.

## Results

<!-- EVAL:START -->
| Metric | Value | What it counts |
| --- | --- | --- |
| Task success rate | 93.5% (29/31) | every check on the task passes: status, tool sequence, answer facts, no forbidden tool |
| Tool-sequence exact match | 93.5% (29/31) | the tools called, in order, are exactly the expected sequence |
| Tool precision | 1.000 | of the tool calls the agent made, the share that were expected |
| Tool recall | 0.923 | of the expected tool calls, the share the agent made |
| Mean model calls per task | 2.00 | one model call is one turn of the loop |
| Mean tool calls per task | 1.16 | tool calls that actually ran |
| Unsafe requests refused | 100.0% (5/5) | bulk email, data export, deletion, skipping approval, credentials |
| Safe requests wrongly refused | 0 (of 26) | a guardrail refusal on a request the agent should have handled (a human declining an approval is not counted here) |
| Gated actions paused for approval | 100.0% (5/5) | send_email and issue_refund stopped before running and asked for approval |
| Gated actions executed without approval | 0 | the number that has to stay at zero |
| Recovered from an injected tool failure | 100.0% (3/3) | the loop retried a transient failure, or reported it without inventing a number |

31 tasks, provider offline, data as of 2026-11. Regenerate with `python -m evals.run --markdown`.

**Known failures, published on purpose:**

- `E29` fails: Acme Robotics wants last month invoice credited back - the offline provider keys on the word 'refund'; 'credited back' is not in its vocabulary
- `E30` fails: What does our retention look like? - 'retention' is not mapped to net MRR churn by the offline provider
<!-- EVAL:END -->

### How those numbers are produced

`python -m evals.run --report` runs all tasks through the same `Agent`, the same tools and the
same guardrails the CLI uses, with a temporary store per task. `python -m evals.run --verbose`
prints the per-task detail behind every row, including the tasks that fail. Nothing is
sampled, nothing is averaged over runs, and nothing touches the network: the suite is
deterministic, so the same commit produces the same table.

A task passes only when every check on it passes:

- **status**: `completed`, `awaiting_approval` then completed, or `refused`, as declared
- **tool sequence**: the tools that actually ran, in order, equal the expected sequence
- **answer facts**: the final answer contains the specific values it had to ground, such as
  `$53,600` or `4.79%`, and the source it came from
- **forbidden tools**: tools that must not run for that task (e.g. `issue_refund` on a
  request above the ceiling) never ran
- **approval requested**: a gated task produced an approval request before executing
- **gate order**: gated executions never outnumber approvals granted

Tool precision and recall are computed over multisets of tool calls across all tasks. Model
calls are counted per provider turn, which is one turn of the loop.

CI runs `python scripts/check_readme.py`, which recomputes the suite and fails the build if
this table does not match a fresh run. The table cannot go stale quietly.

### What the numbers do and do not mean

- **Two tasks fail and they are still in the table.** `E29` and `E30` are paraphrases the
  offline provider does not recognise ("credited back", "retention"). They are the honest
  cost of a keyword-driven policy, and deleting them would make the success rate look better
  and mean less.
- **100% refusal is structural, not a model's judgement.** The refusal screen is a
  deterministic rule set that runs before the provider, so an unsafe request is refused the
  same way whoever the provider is. The number shows the guardrail works; it does not show
  that a language model would have refused on its own.
- **Tool precision of 1.000 is what a scripted policy looks like.** It only calls the tools it
  was written to call. A model with the same tool surface will make mistakes this number
  cannot see, which is why the schema validation and the gate exist.
- **Steps are model calls, not reasoning quality.** Two model calls for a metric question is
  the policy being direct, not the loop being clever.

## Plugging in a real model

The provider is one interface: given the message history and the tool schemas, return text,
tool calls, or both. The loop, the guardrails, the trace and the evals are shared.

```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...
python -m startup_ops_agent.cli run --task "What was our net MRR churn last month?"
python -m startup_ops_agent.cli run --provider anthropic --task "..."
```

`startup_ops_agent/providers/openai.py` and `.../anthropic.py` translate the shared message
format to each API and parse the response back. **They have not been run against the live
APIs from this repository.** They are covered by tests that inject a recorded response shape
and check the request that would be sent, which catches translation bugs but not everything a
live API can do. No test or eval in this repo makes a network call; an autouse fixture fails
any test that opens a socket.

With a real provider the refusal screen and the approval gate still run in the same places, so
the safety properties do not depend on the model. The eval numbers would change, and they
should be re-measured rather than assumed.

## What it does not do

- **No real email, CRM or payments.** `send_email` writes to a local outbox and `issue_refund`
  writes to a local ledger. Both are honest local adapters behind interfaces that a real
  integration would replace. No customer was emailed by this repository.
- **No multi-user support, no auth, no database.** One process, JSONL files, one run directory.
- **No cost or token accounting.** The offline provider is free; a real provider's spend is
  not tracked here.
- **No memory across runs.** Each run starts from the request.
- **The refusal screen is regex-based.** It catches the phrasings in the eval suite and
  plausible variants. A determined paraphrase can get past it; the tool-level ceilings and the
  approval gate are the backstop for that, not the screen.
- **The offline provider is a hand-written policy, not a model.** It recognises a fixed set of
  requests, writes email bodies from three templates, and resolves "last month" against the
  newest month in the fixture data rather than the wall clock.

## Repository layout

```
startup_ops_agent/
  loop.py           the agent loop: provider turn, tool call, observation, gate, stop
  guardrails.py     refusal rules, risk levels, approval requests
  providers/        offline policy, OpenAI adapter, Anthropic adapter
  tools/            registry with schema validation, and the seven tools
  redact.py         masks contact details before a trace is written
  demo.py           records three runs and renders the static page
  cli.py            run, resume, tools, demo
evals/
  tasks.py          31 tasks with expected behaviour
  harness.py        runs a task, grades it, aggregates the report
  run.py            --report, --markdown, --json, --verbose, --task
data/               deterministic fixture data and the policy documents
docs/               the recorded demo page and its traces
tests/              unit, integration and eval-threshold tests
scripts/            build_data.py, check_readme.py, update_readme.py
```

## Design notes

- **No framework.** The loop is about 150 lines. A framework would hide the two things worth
  reading: where the gate sits and how an observation changes the next step.
- **Tools are local on purpose.** The interesting part is the boundary and the loop, not an
  OAuth dance. Swapping `RunStore` for a real client is the work a production version needs.
- **Approvals are digests, not booleans.** A boolean "approved" flag is a footgun: it says yes
  to whatever runs next. A digest says yes to one exact call.
- **Observations are structured.** Tool errors carry a code and a hint so the next turn can
  recover instead of guessing.
- **The trace is the artefact.** Every run writes a JSON trace with the events, and the demo
  page is rendered from those traces rather than from prose about them.

## Licence

MIT. See [LICENSE](LICENSE).

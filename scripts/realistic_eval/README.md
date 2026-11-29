# Realistic diagnostic eval (`scripts/realistic_eval/`)

Tools for a diagnostic eval of MIST's turn requests: hand-authored situations rendered through
the real conversation handler, replayed on local llama-server arms and a Claude Code arm under
oracle and null conditions, graded, judged and attributed to model, code, architecture or eval.

The code and synthetic fixtures live here. The authored content (groups, cases, approved life
facts, the persona spec), the captures, runs and reports live in a data home outside the
repository and are never committed. Every group and case carries `set: diagnostic` and
`trainable: false`, and `provenance.refuse_diagnostic` refuses them anywhere training data is
assembled.

## Layout

Status column: **built** exists now; **planned** is a later task of the same goal; **deferred**
is dispatched only if an API key is provided.

| Path | Task | Status | Role |
| --- | --- | --- | --- |
| `schema.py` | T1 | built | The 12 record kinds (`rec-group/1`, `rec-case/1`, `rec-life/1`, `persona-spec/1`, `rec-capture/1`, `rec-run/1`, `rec-grade/1`, `rec-judge/1`, `rec-attr/1`, `rec-manifest/1`, `cc-run/1`, `cc-probe/1`), the F1-F14 taxonomy, D4's mixes and floors, canonical JSON and hashing, JSON-lines I/O, and `validate(kind, record)` |
| `check.py` | T1 | built | Standard-library checker the lead runs on staged content with host Python: schema, duplicate ids, the 8-word overlap guard (`--against`), D4's floors (`--floors`, `--families`) and persona sample-line checks |
| `life.py` | T1 | built | `life import`: approves the facts the user marked keep or fix, stamps the approval date, refuses an unmarked or unknown mark |
| `provenance.py` | T1 | built | `refuse_diagnostic` / `refuse_all`: raise, naming the id, on any record marked diagnostic or not trainable |
| `splits.py` | T1 | built | Dev/test split by group, stratified per family (5 dev, 20 test), and the seeded 120-group test subset |
| `manifest.py` | T1 | built | `manifest build --root`: per-case sha256, group situation hashes, counts per split, family, register, tag and author |
| `render.py`, `fixture_world.py`, `fixture_graph.py`, `dispatch.py`, `capture.py` | T2 | built | Build the handler with fakes, render each case's requests, dispatch tools on a fixture world and graph, and freeze captures |
| `oracles.py` | T3 | built | Oracle conditions C1-C5 and their null variants as pure request transforms |
| `arms/__init__.py`, `arms/llama_arm.py`, `loop.py`, `run.py`, `arms.example.json` | T4 | built | Replay captures on llama-server arms, the pass-1/pass-2 loop and latency |
| `cc/__init__.py`, `cc/__main__.py`, `cc/prepare.py`, `cc/parse.py`, `cc/names.py`, `mcp_stub.py`, `usage.py` | T5 | built | Claude Code arm: run preparation, tool-name mapping, the stub MCP server, stream parser and usage ledger |
| `cc_run.py`, `cc_probe.py` | T6 | built | Host runner and fidelity probes for Claude Code (standard library only) |
| `e2e.py` | T7 | built | End-to-end driver through the real handler for local arms |
| `grade.py`, `contract.py`, `markers.py` | T8 | built | Deterministic graders, contract checks and drift markers |
| `judge.py`, `rubric.py` | T9 | built | The Opus judge through Claude Code and its calibration |
| `attribute.py`, `report.py` | T10 | built | Attribution and the counts-only report |
| `home_template.jinja`, `home.py`, `export_tools.py`, `gold.py`, `expand.py` | T11 | built | Home inventory import, tool export, code-computed gold calls and group-to-case expansion |
| `arms/claude_api.py`, `arms/translate.py`, `requirements-host.txt` | T17 | deferred, not built | Optional exact-replay arm through the API |

Tests are in `tests/unit/realistic_eval/`; its `fixtures/` hold synthetic groups, cases and a
persona spec covering all 14 families in both registers, with invented names only.

## Standard library only

`schema`, `check`, `life`, `provenance`, `splits` and `manifest` import nothing outside the
standard library (`test_schema.py` parses their imports), so the lead can run them with host
Python on staged files that never enter the container. `cc_run` and `cc_probe` import the
standard library and `schema` only, and `cc_probe` also `cc_run` (`test_cc_run.py` parses
their imports), so they run with host Python outside the container.

## Commands

```bash
python -m scripts.realistic_eval.check group staged/groups.jsonl --floors --families F1,F2 \
    --against staged/situations.txt --against staged/phrasing-profile.txt
python -m scripts.realistic_eval.check {group,case,life,persona} <path> [--against <file> ...] \
    [--floors] [--families F1,F2]
python -m scripts.realistic_eval.life import staged/life-facts.jsonl --out <home>/facts/life-facts.jsonl \
    [--date YYYY-MM-DD] [--approved-by <name>]
python -m scripts.realistic_eval.splits assign --groups <groups.jsonl> --seed <n> [--out <path>] [--partial]
python -m scripts.realistic_eval.manifest build --root <home> [--created <iso time>]
python -m scripts.realistic_eval.home import <export.json> --out <home.json>
python -m scripts.realistic_eval.export_tools --out <tools.json> [--home <home.json>]
python -m scripts.realistic_eval.expand --groups <groups.jsonl> --home <home.json> --tools <tools.json> \
    --out <dir> --seed <n> [--persona-version <version>] [--partial]
python -m scripts.realistic_eval.capture --cases <cases.jsonl> --out <dir> --inputs <home>/inputs \
    --render-commit <sha> [--context-profile {live,clean}] [--embedder {real,fake}]
python -m scripts.realistic_eval.run --captures <dir> --arm <arms.json> [--arm-name <name>] \
    --condition <condition> --samples <n> --out <runs.jsonl> [--temperature {greedy,production}] \
    [--life-facts <facts.jsonl>] [--embedder {real,fake}]
python -m scripts.realistic_eval.e2e --cases <cases.jsonl> --arm <arms.json> --arm-name <name> \
    --inputs <home>/inputs --out <runs.jsonl> [--captures <dir>] [--context-profile {live,clean}] \
    [--embedder {real,fake}] [--temperature {greedy,production}]
python -m scripts.realistic_eval.cc prepare --captures <dir> --root <home> --model {sonnet,opus} \
    --effort {low,medium,high,xhigh,max} --condition <condition> --out <plan dir> \
    [--life-facts <facts.jsonl>] [--history-mode {embedded,native}] [--mcp-base <url>] \
    [--case-ids <file>]
python -m scripts.realistic_eval.cc parse --raw <dir> --out <runs.jsonl> --root <home> [--stub-log <file>]
python -m scripts.realistic_eval.mcp_stub --captures <dir> --root <home> [--life-facts <facts.jsonl>] \
    [--host <host>] [--port <n>] [--embedder {real,fake}] [--log <path under --root>]
python -m scripts.realistic_eval.usage record --ledger <ledger.json> --phase <phase> --runs <runs.jsonl> \
    [--kind {arm,judge}]
python -m scripts.realistic_eval.usage project --ledger <ledger.json> --phase <phase> --envelope <usd> \
    [--cut-line <usd>]
python -m scripts.realistic_eval.cc_probe --root <home> --out <probe.json> --claude <claude> \
    [--plan <dir>] [--repeat-cases <n>] [--repeats <n>] [--telemetry]
python -m scripts.realistic_eval.cc_run --root <home> --plan <dir> --probe <probe.json> \
    --claude <claude> --stop-usd <usd> [--concurrency <n>] [--threshold <share>]
python -m scripts.realistic_eval.grade --cases <cases.jsonl> --runs <runs.jsonl> --out <grades.jsonl> \
    [--captures <dir>] [--life-facts <facts.jsonl>] [--lexicon <json>]
python -m scripts.realistic_eval.judge build --persona <spec.json> --cases <cases.jsonl> \
    --runs <runs.jsonl> [...] [--grades <grades.jsonl> ...] [--judged <judged.jsonl> ...] \
    --root <home> --out <plan dir> --set {test,calibration} \
    [--effort {low,medium,high,xhigh,max}] [--seed <n>] [--cuts <n> ...]
python -m scripts.realistic_eval.judge collect [--persona <spec.json>] --root <home> --plan <dir> \
    --raw <dir> --out <judged.jsonl> --runs-out <runs.jsonl>
python -m scripts.realistic_eval.judge calibrate [--persona <spec.json>] --judged <judged.jsonl> [...] \
    [--labels <labels>] [--plan <dir>] [--out <report.json>]
python -m scripts.realistic_eval.attribute --graded <glob> [...] --judged <glob> [...] \
    --audit <verdicts.jsonl> --out <attr.json> --cases <cases.jsonl> \
    [--graded-production <glob> ...] [--runs <glob> ...] [--captures <dir>] \
    [--calibration <json>] [--ledger <json>] [--probe <json>] [--cuts <n> ...] \
    [--seed <n>] [--resamples <n>]
python -m scripts.realistic_eval.report --attr <attr.json> --out <report.md>
```

Output names record ids, field paths and counts only, never staged text: an overlap prints the
record id and the run length.

Exit codes: 0 success; 2 bad argument or input (unreadable file, schema error, refused import
or build); 3 refused by a policy guard (overlap, floors, persona sample line); 5 partial (a
batch where some records failed, used by later tasks).

## Record conventions

- Canonical JSON: sorted keys, compact separators, UTF-8, no NaN. `sha256_hex` hashes it;
  `seal` stores a record's own hash in its `sha256` field.
- Authored kinds (group, life, persona) refuse unknown fields; machine-written kinds accept
  extra fields so later tasks can add measurements.
- A group's `cell_id` is its first rendering's `family.register.shape`. `situation_sha256` is
  optional in an authored group; when present it must match, and the manifest computes it.
- A rendering's `state_override` merges over the group state: objects key by key, lists and
  scalars replaced (`merge_state`).
- Spoken text is written as STT writes it: lower case, no punctuation but apostrophes and
  hyphens.

## `rec-capture/1`

A capture holds a case's rendered turn: `stages` (`fast_path`, `routed`, `policy`), the
`requests` at each site (`decoder`, `pass1`, `pass2_gold`, each with its pre-wrapper
`llm_request` and the wire `kwargs`), the `tool_surface`, and a `sha256` seal over the rest.

- `requests` may be empty only when `stages.fast_path` is non-null: a turn the fast path
  answers never reaches a model. A turn the fast path did not take records `fast_path: null`
  and at least one request.
- `bypass_pass1` (optional): `{llm_request, kwargs}`, both required and nothing else. It holds
  the pass-1 request production builds when the router routes nothing, rendered a second
  time with an empty route. Only C2 and C5 read it: they bypass the router and decoder, and a
  turn the decoder resolves alone never reaches pass 1, so its capture has no main-pass
  request of its own. It is allowed only when `stages.routed` is non-null and
  `stages.routed.capabilities` is non-empty. The schema does not require it on a routed
  capture; the oracles refuse C2 and C5 on a routed capture that lacks it.

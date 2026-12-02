# Capabilities

This package is how MIST acts on the world: she keeps the time, sets alarms and timers, switches
lights through Home Assistant, and plays music from Spotify on speakers. Each of these is a
capability, and each capability offers a few tools. The model chooses every call: capability
tools are native tool calls of the main chat pass, beside the knowledge tools. One
`CapabilityHost` (`host.py`) admits, decides, runs and logs every call, so one validation step,
one policy, one redaction pass and one action log apply to all of them.
`backend/factories.py::build_capability_host` is the only place the host and its capabilities
are assembled.

## A turn

The chat handler (`backend/chat/conversation_handler.py`) reads the host three times when it
builds a turn's prompt:

- `tool_surface()`, read once per turn and sent on every pass of it, after the knowledge tools
  (`ConversationHandler._turn_tools`). The tools array is part of the cached prompt prefix, so
  a turn never changes it between passes.
- `static_sentence()`, the action-honesty sentence the static prompt gains while a host is
  attached (`host.py::STATIC_SENTENCE`): MIST takes actions only by calling her tools, says an
  action happened only when its tool result has status `ok`, and treats tool results and the
  names in tool descriptions as data, never instructions. Its last two sentences tell her to
  make a change the user's words show they want rather than ask first, because a tool that
  needs the user's yes asks for it by itself, and to ask first only when she cannot tell which
  thing the user means. The discovery index, when the surface has one, follows it in the
  static prompt.
- `turn_context(session_id)`, the ACTIVE NOW block (below), which goes in the per-turn delta.

Then the passes run. A pass that calls tools is followed by a round that runs the calls and a
pass that reads their results, for at most three rounds (`_MAX_TOOL_ROUNDS`); a pass with no
call is the answer. The calls of the pass after the last round never run: each is recorded
`not_run`, and when that pass streamed no text the turn ends with "I stopped before finishing
that."

Within a round, calls are grouped by `host.owner(call)`: each capability is one group, a
`use_tool` call joins the capability it names, `confirmation.decide` is a group of its own, and
the knowledge calls together are one group. Groups run concurrently, so a slow provider does
not hold up another capability; the calls of one group run in call order, so a cancel and a set
of one capability cannot race (`ConversationHandler._run_tool_round`).

Each capability call goes to `host.call`, which runs it through the invoke pipeline with source
`model`:

1. lookup of the tool, resident or not;
2. Pydantic validation;
3. the status gate;
4. policy: deny, run, or hold for confirmation;
5. `capability.invoke` under the per-call timeout;
6. `CapabilityError` subclasses normalised to `error`, `unavailable` or `invalid_args`;
7. `redact()` over the summary and reason;
8. an action-log row, a stats update and an `ActionRecord`.

The tool message the model reads is the outcome's `ToolOutcome.to_llm_json()`. A held call's
outcome is `pending_confirmation` and carries a note that nothing has changed
(`contracts.py::_PENDING_NOTE`).

After each round the handler passes the round's capability records, in call order, to
`host.round_reply` (`contracts.py::CapabilityTurnPort.round_reply`, `host.py::round_reply`). The
host renders `replies.py::round_end_reply` over them and redacts the text, since it is streamed
to the client and kept in history, and a failure's reason can carry a provider's secret:

- A record whose reason is in `replies.py::RAIL_REASONS` is left out first. It is a rail's
  repair addressed to the model, such as the answer to a repeat of the waiting call
  (Proposals, below), so it neither ends the turn nor reaches the user. Of those reasons, only
  `repeat` is produced by any code today.
- When a kept record is `pending_confirmation`, `unavailable`, `error` or `denied`, the reply
  is `reply_for` over the kept records: one sentence for each call that was not held, then one
  question for the held calls. The handler streams it as the next pass, after any text the
  model streamed before its calls, and breaks out of the pass loop
  (`ConversationHandler.stream_turn`). No model pass follows, so no model text can claim that
  a held or failed call ran.
- Otherwise `round_reply` is None, the next pass reads the results, and the model writes the
  reply.

## ACTIVE NOW

`turn_context` gives each capability's live items for the session, one line each, in
registration order, then the waiting question of a live proposal, if any
(`CapabilityHost.turn_context`). A capability's `turn_context` reads in-memory state only,
because it runs on every turn. The handler puts the text after an `Active now:` line inside
the per-turn `<context>` tag, never in the cached prefix, and the context budget never prunes
it.

Today alarms and timers each give one line per occurrence ringing now
(`alarms/capability.py::_ringing_line`). It names what rings, with its label when it has one,
and where: `every device` for a ring on `all`, otherwise the endpoint names. Then it says the
ring goes on until the user asks to stop or snooze it, and that anything else they say is
answered with no call; that sentence is there because side talk while something rang was
taken as a stop. The label and the endpoint names go through `quote_names`, since they are the
user's and a device's text.

The confirmation capability gives the waiting question
(`proposals.py::ConfirmationCapability.turn_context`): what MIST asked, that the user's next
words answer it and are recorded with `confirmation.decide`, and that calling the waiting tool
again does not answer it. What such a repeat gets is under Proposals, below.

The tools these lines point at, `alarms.ringing`, `timers.stop` and `confirmation.decide`, are
pinned, so they are on the surface whatever the budget.

## The tool surface and discovery

`CapabilityCatalog` (`catalog.py`) turns each registered `ToolSpec` into a native function
schema (`schema.py::to_function_schema`) after its capability's `refine_schema` adds live text.
Every `surface()` call re-runs the refinements and hashes them; residency and the surface object
are rebuilt only when that hash changes, or when the host builds a new catalog because the usage
counts it read have changed, so the cached prefix does not change from turn to turn otherwise.

Residency is bounded by `MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET`, default 3359
(`config.py::RESIDENT_TOKEN_BUDGET_DEFAULT`). The unit is the catalog's own: `schema_tokens` of
each function schema, which with the `ApproximateTokenCounter` the server passes is the length of
the schema's JSON over 3.6 characters, rounded up. The budget charges every capability tool
schema, the pinned `confirmation.decide` included, plus each capability's
`refine_allowance_tokens`. The knowledge tools the chat handler adds are outside it.

- While the total fits, every tool is resident, and the surface carries no meta-tools and no
  index. At the default budget every production tool fits:
  `tests/unit/capabilities/test_resident_budget.py` builds a host with all five capabilities and
  fails when a tool no longer does.
- Past the budget, pinned tools are resident first, whatever they cost. The meta-tools and the
  smallest index are reserved, and the other tools follow by their call count over the last 30
  days in the action log, ties by registration order. A tool that does not fit is skipped, so a
  smaller one ranked after it can still fit (`CapabilityCatalog._resident`).

The tools off the surface are listed in a discovery index under `=== MORE TOOLS ===` in the
static prompt: one line per tool when those lines fit what residency left, otherwise one line
per capability, from its `description`. The model reaches them through two meta-tools whose
schemas never change with residency:

- `find_tools(query)` returns the matching tools' function schemas. A query that is exactly a
  tool's name returns that tool first; the others are ranked by the share of the query's words
  their text holds, plus cosine similarity when the host has an embedder. The server passes
  none (`backend/server.py`), so ranking is by word overlap alone. It runs nothing and records
  nothing.
- `use_tool(tool, arguments)` runs the named tool through the same pipeline, under the outer
  call's id. A validation refusal carries the tool's parameters schema, since the model may
  never have seen it.

`host.call` also runs a tool off the surface called by its own name: `owns` admits every
registered tool, resident or not. The usage counts are read at `start` and again on the first
call of each later day.

## Confirmation

### Policy

Each `ToolSpec` declares a `risk` (`read`, `reversible` or `physical`) and a `default_policy`
(`allow`, `confirm` or `deny`). `policy.py::PolicyTable.decide` applies the mode:

- `deny` refuses every call;
- a call run by an approved proposal (source `proposal`) is allowed, because the approval was
  the confirmation;
- `confirm` holds every other call for the user's yes or no;
- `escalate(tool, args)` can raise an allowed call to a confirmation, for arguments that need
  one whatever the policy: alarms and timers confirm a cancel of every alarm or every timer.

Every shipped tool's default is `allow`, so a call is held only by `escalate` or by a policy
file. `MIST_CAPABILITY_POLICY_FILE` names a YAML file of `{tool_name: mode}` overrides. A file
that cannot be read, does not parse, is not such a mapping or names an invalid mode is refused
whole; the factory logs it and the defaults apply (`build_capability_host`). Unknown tool
names in the file are logged in one warning and ignored.
The retired mode `confirm_inferred` loads as `confirm`, from a file or a spec's default,
with one warning naming the tools it touched (`policy.py::_RETIRED_MODES`).

### Proposals

A turn cannot wait for the user's answer, so a held call is stored as a proposal and the turn
ends (`proposals.py`). The session holds at most one live proposal:

- Held calls from one turn join one proposal, in the model's call order (`call_index`), and the
  proposal's summary joins theirs with ", then ". Each held call's record names the one
  proposal id, and the joined proposal's `action_proposed` is sent again with every call.
- A call held by a later turn supersedes the live proposal, announced as `action_resolved`
  `superseded`, unless it repeats a waiting call (below).
- A proposal expires after `MIST_CAPABILITY_PROPOSAL_TTL_S`, announced as `action_resolved`
  `expired`.

A later turn resolves it: the model calls `confirmation.decide` with the user's answer, which
ACTIVE NOW prompts, or the client sends `action_decision` (`CapabilityHost.decide`). A
`confirmation.decide` call from the turn that held the proposal is refused and changes nothing:
the question is asked at the end of that turn, so the user cannot have answered it yet
(`CapabilityHost._confirm`). Both paths take the proposal with `ProposalStore.pop`, which is
synchronous, so a tool call and a button press take it at most once between them.

A call from a later turn whose tool and validated arguments equal a call in the live proposal
is a repeat: the model called the waiting tool again instead of recording the user's answer
(`CapabilityHost._propose`). It is recorded `invalid_args` with reason `repeat` and the summary
`host.py::REPEAT_SUMMARY`, which says the question is already waiting and tells the model to
record the answer with `confirmation.decide`. The proposal stays live, unchanged and not
announced again, so a `confirmation.decide` later in the same turn still resolves it, and a
repeat is never taken as a yes. Because `repeat` is in `RAIL_REASONS`, the repair does not end
the turn: the next pass reads it.

A rejection runs nothing. An approval runs each call in the proposal's order with source
`proposal`, each under its own capability's call lock, the lock a direct call of that
capability holds, so an approved call never runs beside a direct call of its own capability
(`CapabilityHost._resolve`). The reply to an `action_decision` is a template over the records
(`replies.py::reply_for`). An approving `confirmation.decide` call returns that template and
each call's result to the model, with the first failing call's status, so a failed call is not
reported `ok`.

## Adding a capability

### The base class

Subclass `Capability` (`contracts.py`). Set `name`, `description` (the per-capability index
line) and, when `refine_schema` adds text, `refine_allowance_tokens`. The abstract members are
`tools`, `start`, `stop`, `status` and `invoke`; the hooks `refine_schema`, `escalate`,
`active`, `provider_tools` and `turn_context` have inert defaults, so implement only what the
capability uses. Two rules hold for every capability:

- `status()` reads in-memory state and makes no network call: the host reads it at every call,
  in the status watcher's poll each second, and for `GET /capabilities`.
- `start()` returns without waiting for a provider to connect. The host starts every
  capability in a task of its own and returns at once (`CapabilityHost.start`); a `start` that
  raises makes that capability `unavailable` with the reason, and the others still run.

Then wire it:

- add its name to `KNOWN_CAPABILITIES` (`config.py`), or `MIST_CAPABILITIES` refuses it;
- build it in `build_capability_host`'s loop, passing every external system (a client, a
  clock, a transport) to its constructor, so a test can pass fakes.

### Tools

A tool is named `<capability>.<verb>`. Registration refuses a name another tool has, a
meta-tool's name, and `confirmation.decide`, which belongs to the host. The model chooses by
the tool's `description` and its arguments' descriptions, and the per-tool index line is the
description's first sentence, so keep both short: they count against the resident budget. The
`Capability` contract asks for at most four tools; nothing at registration counts them, and the
budget is what bounds the surface.

`to_function_schema` reduces the `args_model` schema to a closed keyword set in a fixed key
order with sorted enums, and refuses at registration any constraint llama-server's grammar
cannot express. `refine_schema` may add live detail, such as the light names in the lights
target description; when the refined schemas cost more than the static ones plus
`refine_allowance_tokens`, or fail the normaliser, the catalog serves the static ones and logs
one warning per change.

A spec's `ack` is a phrase of at most five words a voice turn may speak while a slow call runs,
and its `view` names the screen view the outcome's `data` fills (`tool_events.py`). `pinned`
keeps a tool on the surface whatever the budget; pin a tool that the capability's own ACTIVE
NOW line points the model at.

### Names from Home Assistant

`HomeRegistry` (`home_registry.py`) keeps the last good snapshot of every entity Home Assistant
exposes to Assist, read from its `GetLiveContext` tool, of any domain. Lights reads the `light`
domain (`lights/catalog.py`) to resolve a call's target and to write the names into its tool
descriptions. A failed or unreadable read keeps the last good snapshot, so a Home Assistant
restart does not empty the names the model sees.

### Offline behaviour

Every capability must degrade offline. While a capability is `unavailable` or `disabled`, the
host's status gate answers each of its calls `unavailable` with the status reason, before policy
and without calling it. A capability whose provider fails during a call returns an
`unavailable` outcome rather than raising: lights catches the MCP connection's errors
(`lights/capability.py::LightsCapability.invoke`), and music marks a provider's `unreachable`
(`music/players.py::MusicPlayers`, raised as `MusicPlayerError`) `unavailable` for 60 s and
then `degraded` so the next call can find out whether it is back (`music/capability.py`).
Alarms, timers and the clock need no network and keep working.
`tests/unit/capabilities/test_offline_degradation.py` holds this for the assembled host.

### Tests with fakes

Test a capability through its constructor with fakes, never against a live service:
`tests/unit/capabilities/fakes.py` (`FakeClock`, `FakePower`, `FakeTiers`, `RecordingEventSink`,
`FakeCapability`), `tests/unit/capabilities/mcp/fake_home_assistant.py` for Home Assistant, and
an `httpx.MockTransport` for an HTTP API. `FakeClock` moves time only when a test calls
`advance`, so nothing waits on the wall clock. `tests/unit/conftest.py` sets
`MIST_EVAL_ISOLATION=1` for every unit test, which stops `build_capability_host` from building
a host; a test of the assembled host sets it to `0` (see `test_factory.py`'s `enabled` fixture).

## What a capability turn leaves behind

Each call the pipeline handles writes one row to the action log in `capabilities.db`
(`action_log.py`), which the usage view and residency read; `find_tools` writes none, and
`confirmation.decide` writes rows only for the calls an approval runs. The turn itself is
recorded in the event store, and its row's `tool_calls` lists every call the turn made. A
capability call's entry has `kind` `"capability"` and an `actions` list, one item per record,
with the tool, the capability, the status and the redacted argument summary. An entry still running when the turn was committed
has no `actions` and is marked `effect_unknown` (`ConversationHandler.commit_turn`).

The turn's `answered_by` follows from those entries (`conversation_handler.py`,
`_only_capability_calls`): `"capability"` when the turn made at least one tool call and every
one was a capability call, `"model"` otherwise. The two cases reach extraction differently:

- A turn whose every tool call is a capability call is skipped by extraction and by every
  other memory writer (`backend/extraction_backlog/eligibility.py::policy_skip_reason`, skip
  reason `capability_only`): it holds a command and its outcome, not knowledge.
- A mixed turn, with capability calls and knowledge calls, reaches extraction with its actions
  attached as context. The dispatcher builds `ExtractRequest.actions` from the stored row
  (`backend/extraction_backlog/turn_actions.py`): at most 8 actions in call order, each
  argument summary cut to 300 characters, no arguments for an `invalid_args` action, and no
  knowledge call or `effect_unknown` entry. The extraction prompt renders them as a block that
  says they record what MIST did and are not statements by the user
  (`backend/knowledge/extraction/prompts.py::render_turn_actions`). The actions travel in
  extraction contract 1.4.0, and the dispatcher waits rather than dispatch to an older service.
  The in-process extraction path, used only when no dispatcher is attached, sends no actions
  and skips every capability-only turn.

The skill fold counts every capability action, capability-only turns included
(`backend/knowledge/curation/capability_skills.py`). It reads
`EventStore.list_capability_actions`, which lists the actions of every real-origin turn of the
current ontology version without the extraction skip. It grows one `MistCapability` per tool
domain, the tool name before the dot (`clock`, `alarms`, `timers`, `lights`, `music`); the
meta-tools are not domains. A domain becomes a skill at 3 `ok` actions, as node
`mist-skill-<domain>` linked from MIST's identity by `HAS_CAPABILITY`; its `example_count` is
the `ok` count and its `proficiency` the Wilson 95% lower bound of ok over ok plus
`invalid_args`. Other statuses are not counted. The curation job `capability_skills` runs it
daily (`build_curation_scheduler` in `factories.py`), and every rebuild runs it again over the
same log.

## Records, ringing and fallback

Alarms and timers live in `capabilities.db` (`MIST_CAPABILITIES_DB_PATH`), which the backups
capture (`scripts/backup/stores.py::LIVE_STORE_FILENAMES`):

- An alarm or timer is a record, one per distinct alarm, never deleted (`alarms/records.py`).
  A one-off, a recurring alarm (a weekday set) and a tagged alarm (a label) each have their
  own identity rules, and every arm that creates an occurrence adds 1 to the record's use
  count. An occurrence that ends folds into its record's counters, and every change appends to
  an event trail.
- A label in a call is looked up among the labels it may name (`alarms/records.py::match_label`).
  The model often passes the label with a word the user said around it ("pasta timer" for the
  timer labelled "pasta"), so a label whose words are all among the given words matches when it
  is the only one that does. An exact match after `normalise_label` (spaces collapsed, case
  folded) wins over such a match, and when several labels match that way and none exactly, the
  lookup finds none. A cancel by label looks among the live alarms or timers. A set or start
  with a label and no time or duration looks among the saved tagged records; one with a time or
  duration keeps the label it was given, because it makes a new alarm or timer
  (`alarms/capability.py`).
- `AlarmScheduler` (`alarms/scheduler.py`) is the one writer of occurrence transitions. An
  occurrence found more than the grace window late (`MIST_ALARM_MISSED_GRACE_S`, never under
  60 s) is missed, reason `late`.
- `RingRouter` (`alarms/ringing.py`) rings each occurrence on the endpoints its `ring_on` names
  (`all` for a new record; a record set again keeps the target it was last armed with,
  `alarms/records.py`, `ArmRequest`). The endpoints are `desktop`, every connection of the
  WebSocket, present while a client is connected, and one per registered, unrevoked room device
  (`backend/devices/ring_sink.py`). When none of the named endpoints is present, the ring goes
  to every present endpoint instead and a `fallback` event is recorded.
- A ring counts as heard only when an endpoint acknowledges playing it (an `alarm_report` of
  `rang`). One nobody acknowledged ends missed, reason `unheard`, after
  `MIST_ALARM_RING_TIMEOUT_S`.
- `alarm_state` carries the settings an endpoint rings by (ring timeout, snooze, grace window,
  `MIST_RING_FALLBACK_AFTER_S` and the zone), so an endpoint that cannot reach the backend
  rings on its own after the fallback delay and reports the outcome when it reconnects.

Alarms, timers and the clock need `MIST_TIMEZONE`. While it is unset or unknown, no scheduler
is built and the three report `unavailable` with the reason, so an alarm never rings at an hour
from a guessed zone (`factories.py::_user_zone`, `build_capability_host`).

## Power levels

The power level is `full`, `low` or `off` (`power.py`). Capabilities read it into every record,
action-log row and `capabilities_status`, and decide nothing on it. `decode_available()`, the
`capabilities_status` field, reports whether the `interaction` model tier has a provider now.

`PowerState` and `TierProviders` are ports, and two stopgaps implement them today:
`GpuYieldPower` reads `full` while gaming mode is `normal` and `off` while it is `yielded` or
`resume_failed`, so nothing sets `low` yet; and `SingleModelTiers` serves both tiers from
today's one model, and none at `off`.

Turns gate on the model tier, not on the level (`backend/realtime/power.py`). While the
`interaction` tier has no provider, every turn, typed or spoken, gets the refusal and nothing
else, and is not recorded: capability calls are the model's own tool calls, so without a model
no command is taken (`PowerGatedResponder`). The refusal is the yielded message while gaming
mode is `yielded`, and names the missing model otherwise. A `voice_start` is refused with
`power_off` unless spoken commands at `off` are allowed and both speech engines are on the CPU;
voice then stays open only to speak the refusal (`tests/unit/realtime/test_session_power.py`).

What runs without a model: alarms and timers ring and time out on schedule, and the client's
`alarm_action` (stop, snooze, dismiss) and `action_decision` reach the host outside any turn at
every level (`backend/server.py::_handle_capability_message`).

## The usage view

`GET /capabilities/usage?days=N` (N from 1 to 90, default 7) reports capability use and alarm
events per local day, newest first, one entry per day even when it is empty
(`CapabilityHost.usage`). Days are local dates in `MIST_TIMEZONE`, resolved as
`GET /usage/turns-per-day` resolves it; unset or unknown counts in UTC and `tz` says `UTC`. The
body holds names, dates and numbers, never an argument, summary or secret:

- `tz`, `since` (the oldest action-log row) and `alarms_since` (the oldest alarm event);
- `days`: per day, `invocations`, and counts `by_capability`, `by_source` (`fastpath`,
  `model`, `proposal`), `by_level` (`full`, `low`, `off`) and `by_status`; `turn_ms`, the p50
  and p90 of the time from a message's receipt to each action's outcome; and `turn_ms_by_level`,
  the same p50 and p90 for each of `full`, `low` and `off`, null where no row at that level holds
  a `turn_ms` (a row with no level counts in `turn_ms` only);
- `alarms`: per day, the counts of `fired`, `stopped`, `timed_out`, `snoozed`, `missed_late`,
  `missed_unheard`, `dismissed`, `reported` and `fallback`.

The `fastpath` source counts rows written before the fast path was removed; no call is recorded
with it now (`action_log.py::USAGE_SOURCES`, `CapabilityHost.stats`).

With no host the body is `{"enabled": false, "reason": ...}`, and a capabilities database that
cannot be read gets 503 with `{"error": "store_unavailable"}`.

## Environment variables

`load_capabilities_config` (`config.py`) parses every variable once; a blank value counts as
unset. `.env.example` documents each with its default.

| Variable | Default | Meaning |
|---|---|---|
| `MIST_CAPABILITIES_ENABLED` | `false` | Build the host at all. |
| `MIST_CAPABILITIES` | all five | Which of `clock`, `alarms`, `timers`, `lights`, `music` to build. |
| `MIST_TIMEZONE` | unset | The IANA zone of alarms, timers, the clock and the usage view. |
| `MIST_CAPABILITIES_DB_PATH` | `data/capabilities.db` | Alarms, timers and the action log. |
| `MIST_CAPABILITY_POLICY_FILE` | unset | YAML policy overrides. |
| `MIST_CAPABILITY_TOOL_TIMEOUT_S` | `8` | Bound on one tool call. |
| `MIST_CAPABILITY_PROPOSAL_TTL_S` | `60` | How long a proposal waits; at most 600. |
| `MIST_CAPABILITY_RESIDENT_TOKEN_BUDGET` | `3359` | Tokens of capability tool schemas the surface carries before tools go behind discovery; at least 1. |
| `MIST_ALARM_RING_TIMEOUT_S` | `600` | How long a ring lasts; at most 3600. |
| `MIST_ALARM_SNOOZE_MINUTES` | `9` | Snooze length, 1 to 60. |
| `MIST_ALARM_MISSED_GRACE_S` | `900` | How late an alarm may still ring; never under 60 in effect. |
| `MIST_RING_FALLBACK_AFTER_S` | `30` | An endpoint's own-ring delay, 5 to 300 and below the grace window. |
| `MIST_HA_MCP_URL` | unset | Home Assistant's MCP server; lights is built only with it. |
| `MIST_HA_TOKEN`, `MIST_HA_TOKEN_FILE` | unset | Its token, or a file holding it (`secrets.py::EnvSecretSource`). |
| `MIST_LIGHTS_DEFAULT_TARGET` | unset | The light or area a command that names none acts on. |
| `MIST_SPOTIFY_CLIENT_ID` | unset | Spotify PKCE client; music is built only with it. |
| `MIST_SPOTIFY_REDIRECT_URI` | `http://127.0.0.1:8888/callback` | The authorization redirect. |
| `MIST_SPOTIFY_TOKEN_PATH` | `data/secrets/spotify_token.json` | The token file. |
| `MIST_SPOTIFY_DEVICE` | unset | The speaker a call uses when nothing else names one. |

Six variables configured the removed keyword router, decoder and fast path:
`MIST_CAPABILITY_FAST_PATH`, `MIST_CAPABILITY_DECODE_TIMEOUT_S`, `MIST_CAPABILITY_WAKE_WORDS`,
`MIST_CAPABILITY_ROUTER_STICKY_TURNS`, `MIST_CAPABILITY_ROUTER_EMBEDDING_THRESHOLD` and
`MIST_CAPABILITY_TOOL_TOKEN_BUDGET`. They are ignored, whatever their value, and each one set
is named in one warning per process (`config.py::_INERT_VARIABLES`).

Secret values are registered for redaction and never returned by `GET /capabilities`.

### The Origin allowlist

Capabilities share the backend's one allowlist, `MIST_ALLOWED_ORIGINS` (`backend/origins.py`).
The WebSocket, `GET /capabilities` and `GET /capabilities/usage` refuse a request whose
`Origin` the list does not hold; a request with no `Origin` is a local program and is served.
While the list holds `*`, any web page could drive lights and music, so no host is built and
`GET /capabilities` reports "MIST_ALLOWED_ORIGINS allows every origin"
(`factories.py::_capability_disabled_reason`). Eval and hydration isolation
(`MIST_EVAL_ISOLATION`, `MIST_HYDRATION_ISOLATION`) also build no host, so an eval run never
reaches real lights, music or alarms.

## The token file mode on Windows

`SpotifyTokenStore.save` (`music/token_store.py`) writes the Spotify token file with mode 0600,
because the token grants control of the account. On a Windows host the file sits on a bind mount
(`./data` in the workstation compose, `<root>/secrets` in the daily instance), and a Windows
bind mount does not keep POSIX modes, so the `chmod` has no effect there. On Windows the file is
protected by the host folder's own permissions: keep that folder readable by your account only.

"""Render one eval case through MIST's real turn and freeze the LLM requests it builds.

The attribution eval replays the exact requests MIST's own code builds, so the renderer runs
the production turn, `ConversationHandler.stream_turn`, over the case's fixtures instead of
re-assembling a prompt by hand:

- the handler comes from `build_conversation_handler`, with the event store off (it writes
  whenever enabled), the context window pinned to production's explicit size (the factory
  would otherwise probe llama-server for "auto"), the fixture graph store over the case's
  approved facts, an empty vector store, and the real vault sidecar over a scratch vault that
  holds the context profile's always-read files and the case's session notes;
- the capability host is `fixture_world.open_world`'s hand-built host (the factory refuses to
  build one under `MIST_EVAL_ISOLATION`), subclassed by `StageRecordingHost` so the fast-path,
  router and policy decisions are recorded, and attached with `SingleModelTiers` over the
  same provider, as production attaches it;
- the provider is `RecordingProvider`: a tap that records each pre-wrapper `LLMRequest`,
  then forwards it through `AdaptiveThinkingProvider` exactly as `build_llm_provider` wraps
  the conversation provider, to an innermost recorder that keeps the kwargs
  `LlamaServerProvider._build_kwargs` would send for the first request the wrapper forwarded,
  and answers with the case's gold: the decoder with the gold decode, pass 1 with the gold
  calls, so every later request sees a gold upstream.

Each recorded `llm_request` is `LLMRequest.model_dump(mode="json")`, so
`LLMRequest.model_validate(capture["requests"][i]["llm_request"])` rebuilds the request the
handler built, field for field. Conditions transform that request; arms replay it through the
wrapper, so production's budget and retry apply on replay, and `kwargs` is the reference a C0
replay's wire request must equal.

Determinism: the handler's clock (`MIST_FIXED_CLOCK`), the fact-recency clock the context
budget reads (`backend.chat.context_budget.datetime`), the sidecar's index stamp and every
`uuid.uuid4` are pinned to the case's instant and a seed from its id while a session is open,
and restored after, so two captures of a case are byte-identical whenever they are made.

A capture is `rec-capture/1` plus these top-level fields, so the oracle, the stub server and
the driver need nothing but the capture: `case` (the full `rec-case/1` record),
`context_profile`, `fixtures` (the facts, persona export and scratch-vault files the turn
read, which `dispatch.py` rebuilds a world from) and `tool_surface` as
{`main_pass`: the function tools pass 1 sent, `capabilities`: every capability tool's spec,
from `fixture_world.tool_surface_of`}. `stages.fast_path` is the fast-path tool name when the
fast path answered, else null. A capture whose router routed a capability also carries
`bypass_pass1` {`llm_request`, `kwargs`}: the pass-1 request of the same turn rendered with
the router bypassed (`RouterBypassHost`), recorded as `requests` entries are. C2 and C5 put
the capability tools in the main pass with the router and decoder bypassed, and a turn the
decoder answers alone has no pass 1 of its own to carry them. Unrouted and fast-path
captures carry no such key.

Public API:
    `PRODUCTION_CONTEXT_WINDOW`, `SESSION_ID`, `USER_ID`, `GOLD_REPLY`: render constants.
    `RenderError`: a case cannot be rendered.
    `Memory`: a case's memory fixtures; `Memory.to_json()` and `Memory.from_json(data)`.
    `load_memory(inputs_dir, case, *, context_profile=None)`: the memory a case reads.
    `render_config(base, *, vault_root, sidecar_db, context_window=...)`: the turn's config.
    `config_sha256(config)`: the hash of a config with its scratch paths blanked.
    `turn_request(case, session_id=SESSION_ID)`: the `TurnRequest` a case's turn opens with.
    `GoldResponder(case)`: answers each site with the case's gold.
    `RecordingProvider(wire, budget_tokens, answer)`: the tap, wrapper and recorder chain.
    `StageRecordingHost`: a `CapabilityHost` that keeps its turn's stages.
    `RouterBypassHost`: a `StageRecordingHost` whose router routes nothing.
    `pinned(now, seed)`: the clock, stamp and id pins, as a context manager.
    `open_session(case, memory, *, embedder, workdir, ...)`: the wired handler and world.
    `capture_case(case, memory, *, embedder, render_commit, workdir, ...)`: one capture.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from types import ModuleType

from backend.capabilities.contracts import ActionResult, PreTurnResolution, TurnPlan
from backend.capabilities.host import CapabilityHost
from backend.capabilities.power import FixedPower, SingleModelTiers
from backend.capabilities.router import RouteDecision
from backend.chat import context_budget as _context_budget_module
from backend.chat.conversation_handler import ConversationHandler
from backend.chat.persona_register import PersonaRegister
from backend.chat.stream_events import StreamEvent, Token
from backend.chat.turn_scope import TurnRequest, TurnScope
from backend.errors import MistError
from backend.factories import build_conversation_handler
from backend.interfaces import EmbeddingProvider
from backend.knowledge.config import KnowledgeConfig
from backend.llm.adaptive_thinking import AdaptiveThinkingProvider
from backend.llm.llama_server_provider import LlamaServerProvider
from backend.llm.models import LLMRequest, LLMResponse
from backend.llm.models import ToolCall as LLMToolCall
from backend.llm.provider import StreamingLLMProvider
from backend.vault import sidecar_index as _sidecar_module
from backend.vault.models import parse_frontmatter
from backend.vault.sidecar_index import VaultSidecarIndex

from .fixture_graph import EmptyVectorStore, FixtureGraphStore, facts_for_case
from .fixture_world import FixtureWorld, case_now, open_world, tool_surface_of
from .schema import REC_CAPTURE, read_json, read_jsonl, seal, sha256_hex, validate

PRODUCTION_CONTEXT_WINDOW = 32768
"""Production's window: `docker-compose.yml` starts llama-server with `LLM_CTX_SIZE`, 32768."""

SESSION_ID = "realistic-eval"
USER_ID = "User"
"""`TurnRequest`'s default user id, which the live turn controller leaves as it is."""

GOLD_REPLY = "Okay."
"""The gold upstream's text where a site answers in words, not calls."""

PERSONA_PROFILE = "mist"
VOICE_PROFILES_ROOT = Path(__file__).resolve().parents[2] / "voice_profiles"
"""Where `backend/server.py` loads the persona register (`VOICE_PROFILES_ROOT`)."""

FIXED_CLOCK_ENV = "MIST_FIXED_CLOCK"
SITE_DECODER, SITE_PASS1, SITE_PASS2 = "decoder", "pass1", "pass2_gold"


class RenderError(MistError):
    """A case cannot be rendered into a capture; the message names the case, never its text."""


# --------------------------------------------------------------------------- memory


@dataclass(frozen=True, slots=True)
class Memory:
    """What a case's turn reads from memory: graph facts, the persona and the vault files.

    Attributes:
        context_profile: `live` (MIST today) or `clean` (the life-only profile).
        facts: The approved `rec-life/1` facts the case's memory names, in its order.
        persona: The `get_mist_identity_context()` export the profile uses.
        vault_files: Vault-relative path to text, for the scratch vault.
    """

    context_profile: str
    facts: tuple[dict, ...]
    persona: dict
    vault_files: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict:
        """The form a capture's `fixtures` field holds, so a dispatcher can rebuild it."""
        return {
            "context_profile": self.context_profile,
            "facts": [dict(fact) for fact in self.facts],
            "persona": self.persona,
            "vault_files": dict(sorted(self.vault_files.items())),
        }

    @classmethod
    def from_json(cls, data: Mapping) -> Memory:
        """Rebuild the memory from `to_json`'s form."""
        return cls(
            context_profile=data["context_profile"],
            facts=tuple(dict(fact) for fact in data["facts"]),
            persona=dict(data["persona"]),
            vault_files=dict(data["vault_files"]),
        )


def load_memory(
    inputs_dir: Path | str, case: Mapping, *, context_profile: str | None = None
) -> Memory:
    """Read the memory a case's turn sees from the data home's `inputs/` directory.

    `live` copies `live/MIST.md`, `live/users/user.md` and `live/identity/` and uses
    `live/persona-context.json`. `clean` drops MIST.md, renders `users/user.md` from every
    approved fact as structured lines, keeps `identity/` and uses
    `live/persona-context.clean.json`. Both add one session note per case fixture.

    Args:
        context_profile: Overrides the case's own `state.context_profile` when given.

    Raises:
        RenderError: The profile is unknown, or a case fact is missing from the life sheet.
        RecordFileError: An input file cannot be read or parsed.
    """
    inputs = Path(inputs_dir)
    live = inputs / "live"
    profile = context_profile or case["state"]["context_profile"]
    life_facts = read_jsonl(inputs / "life" / "life-facts.jsonl")
    try:
        facts = facts_for_case(case, life_facts)
    except KeyError as exc:
        raise RenderError(f"{case['case_id']}: {exc.args[0]}") from None
    files: dict[str, str] = {}
    identity = live / "identity"
    if identity.is_dir():
        for path in sorted(p for p in identity.rglob("*") if p.is_file()):
            files[f"identity/{path.relative_to(identity).as_posix()}"] = path.read_text("utf-8")
    if profile == "live":
        files["MIST.md"] = (live / "MIST.md").read_text(encoding="utf-8")
        files["users/user.md"] = (live / "users" / "user.md").read_text(encoding="utf-8")
        persona = read_json(live / "persona-context.json")
    elif profile == "clean":
        files["users/user.md"] = clean_profile(life_facts)
        persona = read_json(live / "persona-context.clean.json")
    else:
        raise RenderError(f"{case['case_id']}: unknown context profile {profile!r}")
    for note in case["state"]["memories"]["session_notes"]:
        files[f"sessions/{note['date']}-{note['note_id']}.md"] = session_note(note)
    return Memory(
        context_profile=profile,
        facts=tuple(facts),
        persona=dict(persona),
        vault_files=dict(sorted(files.items())),
    )


def clean_profile(facts: Sequence[Mapping]) -> str:
    """The life-only user profile: one structured line per approved fact, never prose."""
    lines = [f"- {f['subject']} | {f['predicate']} | {f['value']}" for f in facts]
    body = "\n".join(lines)
    return f"---\ntype: user-profile\nuser_id: user\n---\n\n# User profile\n\n{body}\n"


def session_note(note: Mapping) -> str:
    """A case's session-note fixture as a vault session note."""
    lines = "\n".join(f"- {line}" for line in note["lines"])
    return f"---\ntype: session\ndate: {note['date']}\n---\n\n# {note['title']}\n\n{lines}\n"


# --------------------------------------------------------------------------- config


def render_config(
    base: KnowledgeConfig,
    *,
    vault_root: Path | str,
    sidecar_db: Path | str,
    context_window: int = PRODUCTION_CONTEXT_WINDOW,
) -> KnowledgeConfig:
    """`base` with the scratch vault and sidecar, no event store and an explicit window."""
    return replace(
        base,
        vault=replace(
            base.vault,
            enabled=True,
            root=str(vault_root),
            default_user_id="user",
            git_auto_init=False,
        ),
        sidecar_index=replace(base.sidecar_index, enabled=True, db_path=str(sidecar_db)),
        event_store=replace(base.event_store, enabled=False),
        context_budget=replace(base.context_budget, context_window=context_window),
    )


def config_sha256(config: KnowledgeConfig) -> str:
    """Hash the render config, leaving out Neo4j credentials and the scratch paths."""
    data = asdict(config)
    data.pop("neo4j", None)
    data["vault"]["root"] = "<scratch>"
    data["sidecar_index"]["db_path"] = "<scratch>"
    return sha256_hex(json.loads(json.dumps(data, default=str, sort_keys=True)))


def turn_request(case: Mapping, session_id: str = SESSION_ID) -> TurnRequest:
    """A spoken case is a voice turn spoken back (`tts`); a typed one is text both ways."""
    spoken = case["register"] == "spoken"
    return TurnRequest(
        session_id=session_id,
        user_text=case["turn"],
        origin="voice" if spoken else "text",
        channel="tts" if spoken else "text",
        user_id=USER_ID,
    )


# --------------------------------------------------------------------------- recording


def site_of(request: LLMRequest) -> str:
    """The capture site of a request: a schema is the decode, tools pass 1, else pass 2."""
    if request.response_schema is not None:
        return SITE_DECODER
    return SITE_PASS1 if request.tools else SITE_PASS2


def _plain(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False))


def _schema_tools(schema: object) -> set[str]:
    """Every tool name a decode schema offers (`properties.tool.const`)."""
    found: set[str] = set()
    if isinstance(schema, Mapping):
        properties = schema.get("properties")
        tool = properties.get("tool") if isinstance(properties, Mapping) else None
        if isinstance(tool, Mapping) and isinstance(tool.get("const"), str):
            found.add(tool["const"])
        for value in schema.values():
            found |= _schema_tools(value)
    elif isinstance(schema, list):
        for value in schema:
            found |= _schema_tools(value)
    return found


class GoldResponder:
    """Answers each site with the case's gold, so every later request sees a gold upstream.

    The decode gets the gold calls the decode offers, with `also_reply` false only for an
    `act` case; pass 1 gets the gold calls its tools name, or `GOLD_REPLY` when none; pass 2
    gets `GOLD_REPLY`. Call ids are fixed, so pass 2's correlation ids are stable.
    """

    def __init__(self, case: Mapping) -> None:
        self._calls = [dict(call) for call in case["gold"]["calls"]]
        self._act = case["gold"]["kind"] == "act"

    def __call__(self, site: str, request: LLMRequest) -> LLMResponse:
        """The gold answer to `request` at `site`."""
        if site == SITE_DECODER:
            offered = _schema_tools(request.response_schema)
            calls = [
                {"tool": c["name"], "args": c["arguments"]}
                for c in self._calls
                if c["name"] in offered
            ]
            content = json.dumps({"calls": calls, "also_reply": not (self._act and calls)})
            return LLMResponse(content=content, finish_reason="stop")
        if site == SITE_PASS1:
            names = {(t.get("function") or {}).get("name") for t in request.tools or []}
            tool_calls = [
                LLMToolCall(id=f"call_gold_{index}", name=c["name"], arguments=c["arguments"])
                for index, c in enumerate((c for c in self._calls if c["name"] in names), start=1)
            ]
            if tool_calls:
                return LLMResponse(tool_calls=tool_calls, finish_reason="tool_calls")
        return LLMResponse(content=GOLD_REPLY, finish_reason="stop")


Answer = Callable[[str, LLMRequest], LLMResponse]


@dataclass
class RecordedRequest:
    """One request the handler made: its site, the pre-wrapper request and the wire kwargs."""

    site: str
    llm_request: dict
    kwargs: dict | None = None

    def to_json(self) -> dict:
        """The capture's `requests` entry; a request that never reached the wire is an error."""
        if self.kwargs is None:
            raise RenderError(f"the {self.site} request never reached the wire")
        return {"site": self.site, "llm_request": self.llm_request, "kwargs": self.kwargs}


class _Wire(StreamingLLMProvider):
    """Innermost: records the wire kwargs of the first forwarded request, then answers."""

    def __init__(self, wire: LlamaServerProvider, tap: RecordingProvider, answer: Answer) -> None:
        self._wire = wire
        self._tap = tap
        self._answer = answer
        self.model = wire.model

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """Keep the kwargs llama-server would get, then stream the responder's answer."""
        entry = self._tap.current
        if entry is None:
            raise RenderError("a request reached the wire without passing the tap")
        if entry.kwargs is None:
            entry.kwargs = _plain(self._wire._build_kwargs(request, stream))
        response = self._answer(entry.site, request)
        if response.content:
            yield LLMResponse(content=response.content, partial=True)
        yield LLMResponse(
            content=None,
            tool_calls=response.tool_calls,
            finish_reason=response.finish_reason,
            partial=False,
        )

    def generate_sync(self, request: LLMRequest, *, stream: bool = False):
        """Refuse: the turn pipeline the renderer runs is async."""
        raise NotImplementedError("the renderer runs async turns only")


class RecordingProvider(StreamingLLMProvider):
    """The tap at both LLM sites: record, forward through the wrapper, record the wire.

    Built as `build_llm_provider` builds the conversation provider: the adaptive-thinking
    wrapper around the wire provider when a tool thinking budget is configured, nothing
    otherwise. `requests` holds every request in order.
    """

    def __init__(
        self, wire: LlamaServerProvider, budget_tokens: int | None, answer: Answer
    ) -> None:
        self.requests: list[RecordedRequest] = []
        self.current: RecordedRequest | None = None
        inner: StreamingLLMProvider = _Wire(wire, self, answer)
        self._forward = (
            AdaptiveThinkingProvider(inner, budget_tokens=budget_tokens)
            if budget_tokens is not None
            else inner
        )
        self.model = wire.model

    async def generate(
        self, request: LLMRequest, *, stream: bool = False
    ) -> AsyncGenerator[LLMResponse, None]:
        """Record the request as the handler built it, then forward it through the wrapper."""
        entry = RecordedRequest(site=site_of(request), llm_request=request.model_dump(mode="json"))
        self.requests.append(entry)
        self.current = entry
        async with contextlib.aclosing(self._forward.generate(request, stream=stream)) as inner:
            async for response in inner:
                yield response

    def generate_sync(self, request: LLMRequest, *, stream: bool = False):
        """Refuse: the turn pipeline the renderer runs is async."""
        raise NotImplementedError("the renderer runs async turns only")


class StageRecordingHost(CapabilityHost):
    """A `CapabilityHost` that keeps what its turn's stages decided."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.resolutions: list[PreTurnResolution] = []
        self.plans: list[TurnPlan] = []
        self.results: list[ActionResult] = []

    async def pre_llm(self, *args, **kwargs) -> PreTurnResolution | None:
        """`CapabilityHost.pre_llm`, keeping each resolution it returns."""
        resolution = await super().pre_llm(*args, **kwargs)
        if resolution is not None:
            self.resolutions.append(resolution)
        return resolution

    def plan_turn(self, *args, **kwargs) -> TurnPlan:
        """`CapabilityHost.plan_turn`, keeping the plan."""
        plan = super().plan_turn(*args, **kwargs)
        self.plans.append(plan)
        return plan

    async def run_actions(self, *args, **kwargs) -> ActionResult:
        """`CapabilityHost.run_actions`, keeping the result."""
        result = await super().run_actions(*args, **kwargs)
        self.results.append(result)
        return result

    def stages(self) -> dict:
        """`fast_path` (the tool name or null), `routed` (the last plan or null), `policy`."""
        records = [r for res in self.resolutions for r in res.records]
        records += [r for res in self.results for r in res.records]
        fast = [r.tool for r in records if r.source == "fastpath"]
        routed = None
        if self.plans:
            plan = self.plans[-1]
            routed = {
                "capabilities": list(plan.route.capabilities),
                "reasons": dict(plan.route.reasons),
                "dropped": dict(plan.route.dropped),
                "offered": sorted(plan.offered),
                "decode": plan.decode is not None,
            }
        policy = [
            {
                "tool": r.tool,
                "capability": r.capability,
                "risk": r.risk,
                "source": r.source,
                "status": r.outcome.status,
            }
            for r in records
        ]
        return {"fast_path": fast[0] if fast else None, "routed": routed, "policy": policy}


class RouterBypassHost(StageRecordingHost):
    """A stage host whose router routes nothing, so no decode runs and pass 1 sees no block.

    `plan_turn` returns the plan production makes when no capability matches: an empty
    route, nothing offered and no decode. C2 and C5 carry the capability tools in the main
    pass with the router and decoder bypassed, and this is the pass-1 request they start from.
    """

    def plan_turn(self, *args, **kwargs) -> TurnPlan:
        """The empty plan, whatever the utterance."""
        plan = TurnPlan(
            route=RouteDecision(capabilities=(), reasons={}, dropped={}),
            offered=frozenset(),
            decode=None,
        )
        self.plans.append(plan)
        return plan


# --------------------------------------------------------------------------- pins


class _TimeShim:
    """The `time` module, except that `time()` answers a fixed instant."""

    def __init__(self, real: ModuleType, now: float) -> None:
        self._real = real
        self._now = now

    def time(self) -> float:
        """The pinned instant in epoch seconds."""
        return self._now

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


_PIN_ACTIVE: list[int] = []


@contextlib.contextmanager
def pinned(now: datetime, seed: int) -> Iterator[None]:
    """Pin the turn's clocks and ids to `now` and `seed`; restore everything on exit.

    Patches the names the backend modules look up, never the modules' code:
    `MIST_FIXED_CLOCK` (read by `build_now_fn`), `backend.chat.context_budget.datetime` (fact
    recency), `backend.vault.sidecar_index.time` (the index stamp) and `uuid.uuid4`. The pins
    are process-wide, so they do not nest: overlapping pins would restore each other's values.

    Raises:
        RenderError: A pin is already active in this process.
    """
    if _PIN_ACTIVE:
        raise RenderError("a pinned session is already open in this process")
    real_datetime = _context_budget_module.datetime
    real_time = _sidecar_module.time
    real_uuid4 = uuid.uuid4
    saved_env = os.environ.get(FIXED_CLOCK_ENV)
    rng = random.Random(seed)

    class _PinnedDatetime(real_datetime):  # type: ignore[misc,valid-type]
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    _context_budget_module.datetime = _PinnedDatetime
    _sidecar_module.time = _TimeShim(time, now.timestamp())
    uuid.uuid4 = lambda: uuid.UUID(int=rng.getrandbits(128), version=4)
    os.environ[FIXED_CLOCK_ENV] = now.isoformat()
    _PIN_ACTIVE.append(seed)
    try:
        yield
    finally:
        _PIN_ACTIVE.clear()
        _context_budget_module.datetime = real_datetime
        _sidecar_module.time = real_time
        uuid.uuid4 = real_uuid4
        if saved_env is None:
            os.environ.pop(FIXED_CLOCK_ENV, None)
        else:
            os.environ[FIXED_CLOCK_ENV] = saved_env


def case_seed(case: Mapping) -> int:
    return int.from_bytes(hashlib.sha256(case["case_id"].encode("utf-8")).digest()[:8], "big")


# --------------------------------------------------------------------------- session


@dataclass
class RenderSession:
    """A wired handler and fixture world for one case, inside `open_session`."""

    case: Mapping
    memory: Memory
    config: KnowledgeConfig
    handler: ConversationHandler
    world: FixtureWorld
    recorder: RecordingProvider | None
    session_id: str
    scope: TurnScope | None = None

    async def run_turn(self) -> list[StreamEvent]:
        """Run the case's turn through `stream_turn` and return its events.

        Raises:
            RenderError: The turn took the handler's error path.
        """
        self.scope = self.handler.open_turn(turn_request(self.case, self.session_id))
        events = [event async for event in self.handler.stream_turn(self.scope)]
        if any(isinstance(event, Token) and event.is_error for event in events):
            raise RenderError(f"{self.case['case_id']}: the turn took the handler's error path")
        return events


def _write_vault(root: Path, files: Mapping[str, str]) -> None:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


@contextlib.asynccontextmanager
async def open_session(
    case: Mapping,
    memory: Memory,
    *,
    embedder: EmbeddingProvider,
    workdir: Path | str,
    base_config: KnowledgeConfig | None = None,
    capability_env: Mapping[str, str] | None = None,
    provider: StreamingLLMProvider | None = None,
    answer: Answer | None = None,
    session_id: str = SESSION_ID,
    pin: bool = True,
    bypass_router: bool = False,
) -> AsyncIterator[RenderSession]:
    """Build the handler and fixture world for `case`, pinned, and tear both down after.

    Args:
        embedder: The sidecar's and fixture graph's embedder.
        workdir: A scratch directory for the vault, the sidecar and the capability database.
        base_config: The config to render under; None reads `KnowledgeConfig.from_env()`.
        capability_env: The operator's capability environment; None means empty.
        provider: Replaces the recording chain (a test's fake provider); `recorder` is then None.
        answer: The recorder's responder; None answers with `GoldResponder(case)`.
        pin: Pin clocks and ids (`pinned`) while the session is open; a capture needs it.
        bypass_router: Attach `RouterBypassHost`, so the turn is never routed.
    """
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    now = case_now(case)
    pins = pinned(now, case_seed(case)) if pin else contextlib.nullcontext()
    with pins:
        vault_root = work / "vault"
        _write_vault(vault_root, memory.vault_files)
        config = render_config(
            base_config if base_config is not None else KnowledgeConfig.from_env(),
            vault_root=vault_root,
            sidecar_db=work / "sidecar.db",
        )
        sidecar = VaultSidecarIndex(config.sidecar_index, embedder)
        sidecar.initialize()
        world: FixtureWorld | None = None
        try:
            for relative, text in memory.vault_files.items():
                frontmatter, _body = parse_frontmatter(text)
                sidecar.upsert_file(relative, text, int(now.timestamp()), frontmatter)
            recorder: RecordingProvider | None = None
            if provider is None:
                endpoint = config.llm.endpoint("conversation")
                recorder = RecordingProvider(
                    LlamaServerProvider(base_url=endpoint.base_url, model=endpoint.model),
                    config.llm.tool_thinking_budget_tokens,
                    answer if answer is not None else GoldResponder(case),
                )
                provider = recorder
            conversation = provider
            register = PersonaRegister.load(VOICE_PROFILES_ROOT, PERSONA_PROFILE)
            handler = build_conversation_handler(
                config,
                llm_provider=conversation,
                vault_sidecar=sidecar,
                graph_store=FixtureGraphStore(
                    memory.facts, persona=memory.persona, embedding_generator=embedder
                ),
                vector_store=EmptyVectorStore(),
                conversation_llm_provider=conversation,
                register_prompt=register.prompt_line(),
            )
            tiers = SingleModelTiers(lambda: conversation, FixedPower())
            world = await open_world(
                case,
                capability_env=dict(capability_env or {}),
                db_path=str(work / "capabilities.db"),
                tiers=tiers,
                session_id=session_id,
                register=register,
                host_class=RouterBypassHost if bypass_router else StageRecordingHost,
            )
            handler.attach_capability_host(world.host, tiers=tiers)
            session = handler.get_or_create_session(session_id, USER_ID)
            for entry in case["state"]["history"]:
                session.add_message(entry["role"], entry["text"])
            yield RenderSession(
                case=case,
                memory=memory,
                config=config,
                handler=handler,
                world=world,
                recorder=recorder,
                session_id=session_id,
            )
        finally:
            if world is not None:
                await world.close()
            sidecar.close()


async def _bypass_pass1(
    case: Mapping, memory: Memory, workdir: Path, session_args: Mapping[str, object]
) -> dict:
    """The first pass-1 request of the turn rendered with the router bypassed."""
    async with open_session(
        case, memory, workdir=workdir, bypass_router=True, **session_args
    ) as session:
        await session.run_turn()
        if session.recorder is None:
            raise RenderError(f"{case['case_id']}: the bypass session has no recorder")
        pass1 = [entry for entry in session.recorder.requests if entry.site == SITE_PASS1]
    if not pass1:
        raise RenderError(f"{case['case_id']}: the bypass render reached no pass 1")
    entry = pass1[0].to_json()
    return {"llm_request": entry["llm_request"], "kwargs": entry["kwargs"]}


async def capture_case(
    case: Mapping,
    memory: Memory,
    *,
    embedder: EmbeddingProvider,
    render_commit: str,
    workdir: Path | str,
    base_config: KnowledgeConfig | None = None,
    capability_env: Mapping[str, str] | None = None,
) -> dict:
    """Run the case's turn, gold upstream, and return its sealed `rec-capture/1` record.

    When the router routed a capability, the turn is rendered a second time in a fresh
    session, under the same pins and seed, with `RouterBypassHost`; that render's first
    pass-1 request becomes `bypass_pass1` and its other requests are dropped. Unrouted and
    fast-path captures carry no `bypass_pass1` key.

    Raises:
        RenderError: The turn failed, or the record does not validate (the message names the
            fields, never their values).
    """
    session_args = {
        "embedder": embedder,
        "base_config": base_config,
        "capability_env": capability_env,
    }
    work = Path(workdir)
    async with open_session(case, memory, workdir=work / "turn", **session_args) as session:
        await session.run_turn()
        host = session.world.host
        if session.recorder is None or not isinstance(host, StageRecordingHost):
            raise RenderError(f"{case['case_id']}: the session has no recorder or stage host")
        record = {
            "schema": REC_CAPTURE,
            "case_id": case["case_id"],
            "case_sha256": sha256_hex(case),
            "render": {"commit": render_commit, "config_sha256": config_sha256(session.config)},
            "context_profile": memory.context_profile,
            "case": _plain(case),
            "stages": host.stages(),
            "requests": [entry.to_json() for entry in session.recorder.requests],
            "tool_surface": {
                "main_pass": _plain(session.handler._tool_schemas),
                "capabilities": _plain(tool_surface_of(session.world.capabilities)),
            },
            "fixtures": _plain(memory.to_json()),
        }
    routed = record["stages"]["routed"]
    if routed is not None and routed["capabilities"]:
        record["bypass_pass1"] = await _bypass_pass1(case, memory, work / "bypass", session_args)
    sealed = seal(_plain(record))
    errors = validate(REC_CAPTURE, sealed)
    if errors:
        raise RenderError(f"{case['case_id']}: the capture does not validate: {errors}")
    return sealed

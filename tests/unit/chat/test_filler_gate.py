"""The filler backstop at the stream gate (plan v2 D10, T8).

A spoken reply should start with the answer. The model still opens some replies with a stock
opener ("Great question!") and closes some with a generic offer ("Let me know if you need
anything else."), so `_PassEmitter` drops a whole sentence of either kind when the rest of the
turn carries the answer, and keeps it when it is the turn's only text. These tests drive the
emitter directly with raw sentence segments, as `_stream_llm_pass` feeds it; the streaming
cases that need a provider, a tool call or the handler's session id are in
`test_handle_message_streaming.py`.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest

from backend.chat.conversation_handler import ConversationHandler, _PassEmitter
from backend.chat.filler_gate import CLOSING_PATTERN, OPENER_PATTERN, FillerGate
from backend.chat.stream_events import Token
from backend.chat.turn_scope import StreamTurnState
from backend.knowledge.config import KnowledgeConfig
from backend.knowledge.retrieval.knowledge_retriever import KnowledgeRetriever
from backend.knowledge.storage.graph_store import GraphStore
from backend.sentence_detector import SentenceBoundaryDetector
from tests.mocks.config import build_test_config
from tests.mocks.embeddings import FakeEmbeddingGenerator
from tests.mocks.neo4j import FakeNeo4jConnection
from tests.mocks.streaming_llm import FakeStreamingLLMProvider
from tests.unit.conftest import make_test_conventions_loader

CONVERSATIONS = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "eval_harness"
    / "naturalness"
    / "conversations.json"
)
HANDLER_LOGGER = "backend.chat.conversation_handler"

SETTLED_OPENER = (
    r"^\W*(?:(?:great|good|excellent) question|certainly|absolutely|sure thing"
    r"|i'?d be (?:happy|glad) to help|i'?m (?:happy|glad) to help|here'?s what i found)\W*$"
)
SETTLED_CLOSING = (
    r"^\W*(?:let me know if (?:you need|there'?s|there is|you have) anything (?:else|more)\b.*"
    r"|is there anything else\b.*|anything else i can (?:help|do)\b.*"
    r"|feel free to (?:ask|reach out|let me know)\b.*|(?:i )?hope (?:that|this) helps\b.*"
    r"|happy to help\b.*|if you (?:need|have) anything else\b.*)$"
)


def _emitter(
    state: StreamTurnState,
    *,
    filler: FillerGate | None = None,
    pass_num: int = 1,
    session_id: str = "s-filler",
) -> _PassEmitter:
    return _PassEmitter(lambda sentence: sentence, state, pass_num, filler, session_id)


def _run_pass(
    text: str,
    state: StreamTurnState,
    *,
    filler: FillerGate | None = None,
    pass_num: int = 1,
    session_id: str = "s-filler",
) -> list[Token]:
    """Feed one pass's text through the sentence gate and the emitter, as `_stream_llm_pass` does."""
    emitter = _emitter(state, filler=filler, pass_num=pass_num, session_id=session_id)
    detector = SentenceBoundaryDetector()
    segments = [*detector.feed_segments(text), *detector.flush_segments()]
    tokens = [token for segment in segments if (token := emitter.emit(segment)) is not None]
    if filler is not None:
        last = emitter.finish()
        if last is not None:
            tokens.append(last)
    return tokens


def _texts(tokens: list[Token]) -> list[str]:
    return [token.text for token in tokens]


def _reference_replies() -> list[str]:
    data = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
    return [
        turn["reference"]
        for conversation in data["conversations"]
        for turn in conversation["turns"]
        if "reference" in turn
    ]


class TestFillerGatePatterns:
    def test_patterns_are_the_ones_settled_at_h1_compiled_case_insensitive(self):
        assert OPENER_PATTERN.pattern == SETTLED_OPENER
        assert CLOSING_PATTERN.pattern == SETTLED_CLOSING
        assert OPENER_PATTERN.flags & re.IGNORECASE
        assert CLOSING_PATTERN.flags & re.IGNORECASE

    def test_default_builds_from_the_module_patterns(self):
        gate = FillerGate.default()
        assert gate.opener is OPENER_PATTERN
        assert gate.closing is CLOSING_PATTERN

    @pytest.mark.parametrize(
        "sentence",
        [
            "Great question!",
            "absolutely.",
            "  Sure thing!  ",
            "I'd be happy to help.",
            "Certainly.",
        ],
    )
    def test_stock_openers_match(self, sentence):
        assert FillerGate.default().is_opener(sentence)

    @pytest.mark.parametrize(
        "sentence",
        [
            "Let me know if you need anything else.",
            "Hope that helps!",
            "Is there anything else I can do for you?",
            "FEEL FREE TO ASK.",
        ],
    )
    def test_generic_closing_offers_match(self, sentence):
        assert FillerGate.default().is_closing_offer(sentence)

    @pytest.mark.parametrize(
        "sentence",
        [
            "Want me to set a reminder?",
            "Let me know when you're back.",
            "Absolutely, it's Paris.",
            "Paris is the capital of France.",
        ],
    )
    def test_specific_sentences_match_neither(self, sentence):
        gate = FillerGate.default()
        assert not gate.is_opener(sentence)
        assert not gate.is_closing_offer(sentence)


class TestReferenceRepliesUntouched:
    def test_no_authored_reference_reply_is_altered(self, caplog):
        replies = _reference_replies()
        assert len(replies) > 100
        caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
        for reply in replies:
            off = _run_pass(reply, StreamTurnState())
            on = _run_pass(reply, StreamTurnState(), filler=FillerGate.default())
            assert _texts(on) == _texts(off)
            assert "".join(_texts(on)) == reply.strip()
        assert not [r for r in caplog.records if r.getMessage().startswith("[FILLER]")]


class TestOpener:
    def test_opener_dropped_when_text_follows_in_its_pass(self):
        state = StreamTurnState()
        tokens = _run_pass(
            "Great question! Paris is the capital of France.",
            state,
            filler=FillerGate.default(),
        )
        assert _texts(tokens) == ["Paris is the capital of France."]
        assert state.emitted == "Paris is the capital of France."

    def test_opener_split_off_the_first_clause_segment(self):
        state = StreamTurnState()
        emitter = _emitter(state, filler=FillerGate.default())
        first = emitter.emit("Great question! The capital of France, ")
        rest = emitter.emit("as it happens, is Paris.")
        assert emitter.finish() is None
        assert first is not None and first.text == "The capital of France,"
        assert rest is not None and rest.text == " as it happens, is Paris."
        assert state.emitted == "The capital of France, as it happens, is Paris."

    def test_a_clause_that_only_starts_a_sentence_is_never_dropped(self):
        # "Sure thing," is a clause of a longer sentence, not a sentence: removal never splits one.
        state = StreamTurnState()
        emitter = _emitter(state, filler=FillerGate.default())
        first = emitter.emit("Sure thing, ")
        assert first is not None and first.text == "Sure thing,"

    def test_opener_kept_when_it_is_the_turns_only_text(self):
        state = StreamTurnState()
        tokens = _run_pass("Absolutely.", state, filler=FillerGate.default())
        assert _texts(tokens) == ["Absolutely."]
        assert state.emitted == "Absolutely."

    def test_only_the_turns_first_sentence_is_an_opener_candidate(self):
        state = StreamTurnState()
        text = "Paris is the capital. Absolutely. It has been for centuries."
        tokens = _run_pass(text, state, filler=FillerGate.default())
        assert "".join(_texts(tokens)) == text

    def test_a_later_pass_never_drops_an_opener(self):
        state = StreamTurnState()
        _run_pass("Let me check that.", state, filler=FillerGate.default())
        tokens = _run_pass(
            "Absolutely. It is Paris.", state, filler=FillerGate.default(), pass_num=2
        )
        assert _texts(tokens) == [" Absolutely.", " It is Paris."]


class TestClosingOffer:
    def test_closing_offer_dropped_as_the_pass_last_sentence(self):
        state = StreamTurnState()
        tokens = _run_pass(
            "Paris is the capital of France. Let me know if you need anything else.",
            state,
            filler=FillerGate.default(),
        )
        assert _texts(tokens) == ["Paris is the capital of France."]
        assert state.emitted == "Paris is the capital of France."

    def test_closing_offer_kept_in_place_when_more_text_follows(self):
        state = StreamTurnState()
        text = "Paris is the capital. Hope that helps. The Louvre is worth a visit."
        tokens = _run_pass(text, state, filler=FillerGate.default())
        assert "".join(_texts(tokens)) == text
        assert state.emitted == text

    def test_closing_offer_kept_when_it_is_the_turns_only_text(self):
        state = StreamTurnState()
        tokens = _run_pass("Hope that helps.", state, filler=FillerGate.default())
        assert _texts(tokens) == ["Hope that helps."]

    @pytest.mark.parametrize(
        "closing", ["Want me to set a reminder?", "Let me know when you're back."]
    )
    def test_specific_offers_are_kept(self, closing):
        state = StreamTurnState()
        text = f"Your alarm is set for seven. {closing}"
        tokens = _run_pass(text, state, filler=FillerGate.default())
        assert "".join(_texts(tokens)) == text


class TestSeparators:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "Great question!\n\nParis is the capital.\n\nHope that helps.",
                "Paris is the capital.",
            ),
            (
                "Absolutely.  Paris is the capital.\nThe Seine runs through it.\nHope that helps.",
                "Paris is the capital.\nThe Seine runs through it.",
            ),
            (
                "Sure thing! Paris. It is the capital. Hope this helps.\n",
                "Paris. It is the capital.",
            ),
        ],
    )
    def test_removal_leaves_single_separators(self, text, expected):
        state = StreamTurnState()
        tokens = _run_pass(text, state, filler=FillerGate.default())
        assert "".join(_texts(tokens)) == expected
        assert state.emitted == expected

    def test_pass_joint_stays_a_single_space_after_a_dropped_closing(self):
        state = StreamTurnState()
        _run_pass("Paris is the capital. Hope that helps.", state, filler=FillerGate.default())
        tokens = _run_pass("It sits on the Seine.", state, filler=FillerGate.default(), pass_num=2)
        assert _texts(tokens) == [" It sits on the Seine."]
        assert state.emitted == "Paris is the capital. It sits on the Seine."


class TestFillerLog:
    def test_one_info_line_per_removal_with_no_text(self, caplog):
        caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
        state = StreamTurnState()
        _run_pass(
            "Great question! Paris is the capital. Let me know if you need anything else.",
            state,
            filler=FillerGate.default(),
            pass_num=2,
            session_id="s-log",
        )
        lines = [
            r for r in caplog.records if r.name == HANDLER_LOGGER and "[FILLER]" in r.getMessage()
        ]
        assert [(r.levelno, r.getMessage()) for r in lines] == [
            (logging.INFO, "[FILLER] dropped=opener session=s-log pass=2"),
            (logging.INFO, "[FILLER] dropped=closing session=s-log pass=2"),
        ]

    def test_kept_filler_logs_nothing(self, caplog):
        caplog.set_level(logging.INFO, logger=HANDLER_LOGGER)
        _run_pass("Absolutely.", StreamTurnState(), filler=FillerGate.default())
        assert not [r for r in caplog.records if "[FILLER]" in r.getMessage()]


class TestFillerOff:
    def test_emitter_without_filler_finishes_with_nothing(self):
        state = StreamTurnState()
        emitter = _emitter(state)
        token = emitter.emit("Great question! ")
        assert token is not None and token.text == "Great question!"
        assert emitter.finish() is None

    @pytest.mark.parametrize(
        ("value", "expected"), [("false", False), ("FALSE", False), ("true", True)]
    )
    def test_env_switch_parses_like_the_other_flags(self, monkeypatch, value, expected):
        monkeypatch.setenv("MIST_FILLER_BACKSTOP", value)
        assert KnowledgeConfig.from_env().filler_backstop is expected

    def test_env_switch_defaults_on(self, monkeypatch):
        monkeypatch.delenv("MIST_FILLER_BACKSTOP", raising=False)
        assert KnowledgeConfig.from_env().filler_backstop is True
        assert build_test_config().filler_backstop is True


class _NoopExtractionPipeline:
    async def extract_from_utterance(self, **kwargs):
        from backend.knowledge.extraction.validator import ValidationResult

        return ValidationResult(valid=True, entities=[], relationships=[])


def _handler(*, filler_backstop: bool = True, filler_gate: FillerGate | None = None):
    config = build_test_config()
    config.filler_backstop = filler_backstop
    graph_store = GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator())
    return ConversationHandler(
        config=config,
        graph_store=graph_store,
        extraction_pipeline=_NoopExtractionPipeline(),
        retriever=KnowledgeRetriever(config=config, graph_store=graph_store),
        llm_provider=FakeStreamingLLMProvider([]),
        conventions_loader=make_test_conventions_loader(),
        filler_gate=filler_gate,
    )


class TestHandlerWiring:
    def test_handler_builds_the_default_gate_when_the_backstop_is_on(self):
        gate = _handler()._filler_gate
        assert isinstance(gate, FillerGate)
        assert gate == FillerGate.default()

    def test_handler_has_no_gate_when_the_backstop_is_off(self):
        assert _handler(filler_backstop=False)._filler_gate is None

    def test_an_injected_gate_is_used(self):
        gate = FillerGate(opener=re.compile("^x$"), closing=re.compile("^y$"))
        assert _handler(filler_gate=gate)._filler_gate is gate

    @pytest.mark.parametrize("backstop", [True, False])
    def test_factory_builds_the_gate_from_config(self, backstop):
        from backend.factories import build_conversation_handler
        from tests.mocks.ollama import FakeLLM
        from tests.unit.knowledge.conftest import FakeVectorStore

        config = build_test_config()
        config.filler_backstop = backstop
        handler = build_conversation_handler(
            config,
            llm_provider=FakeLLM(),
            graph_store=GraphStore(FakeNeo4jConnection(), FakeEmbeddingGenerator()),
            vector_store=FakeVectorStore(),
        )
        assert (handler._filler_gate == FillerGate.default()) is backstop
        assert (handler._filler_gate is None) is not backstop


class TestTemplateTokensUnchanged:
    def test_templated_reply_keeps_every_sentence(self):
        handler = _handler()
        text = "Absolutely. Your alarm is set for seven. Let me know if you need anything else."
        tokens = handler._template_tokens(text, session_id="s-template", state=StreamTurnState())
        assert _texts(tokens) == [
            "Absolutely.",
            " Your alarm is set for seven.",
            " Let me know if you need anything else.",
        ]

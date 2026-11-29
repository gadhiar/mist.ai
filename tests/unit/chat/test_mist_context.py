"""Unit tests for backend.chat.mist_context.MistContext."""

from backend.chat.mist_context import (
    MistCapability,
    MistContext,
    MistPreference,
    MistTrait,
)


class TestMistContextRender:
    """MistContext.as_system_prompt_block produces a deterministic persona block."""

    def test_renders_identity_header(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="A cognitive architecture for personal knowledge.",
            traits=[],
            capabilities=[],
            preferences=[],
        )
        block = ctx.as_system_prompt_block()
        assert "MIST" in block
        assert "she/her" in block
        assert "cognitive architecture" in block

    def test_renders_absolute_preferences_as_hard_rules(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
            traits=[],
            capabilities=[],
            preferences=[
                MistPreference(
                    id="pref-no-emoji",
                    display_name="No emoji or unicode decoration",
                    enforcement="absolute",
                    context="Hard rule across all output channels.",
                ),
                MistPreference(
                    id="pref-concise",
                    display_name="Prefer concise responses",
                    enforcement="preferred",
                    context="Unless depth is requested.",
                ),
            ],
        )
        block = ctx.as_system_prompt_block()
        assert "HARD RULE" in block or "MUST" in block or "non-negotiable" in block.lower()
        assert "No emoji or unicode decoration" in block
        assert "concise" in block.lower()

    def test_renders_traits(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
            traits=[
                MistTrait(
                    id="trait-warm",
                    display_name="Warm",
                    axis="Persona",
                    description="Friendly default tone.",
                ),
                MistTrait(
                    id="trait-technical",
                    display_name="Technical",
                    axis="Persona",
                    description="Precise language.",
                ),
            ],
            capabilities=[],
            preferences=[],
        )
        block = ctx.as_system_prompt_block()
        assert "Warm" in block
        assert "Technical" in block

    def test_renders_capabilities(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
            traits=[],
            capabilities=[
                MistCapability(
                    id="cap-tool-use", display_name="Tool use", description="Invokes MCP tools."
                ),
            ],
            preferences=[],
        )
        block = ctx.as_system_prompt_block()
        assert "Tool use" in block

    def test_empty_context_renders_minimal_block(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="",
            self_concept="",
            traits=[],
            capabilities=[],
            preferences=[],
        )
        block = ctx.as_system_prompt_block()
        assert "MIST" in block
        # Empty section headers should not appear as empty headers (no "Traits:\n\n").
        assert "Traits:\n\n" not in block
        assert "Capabilities:\n\n" not in block

    def test_absolute_and_preferred_rendered_separately(self):
        """Absolute prefs render above preferred prefs in distinct sections."""
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
            traits=[],
            capabilities=[],
            preferences=[
                MistPreference(
                    id="a", display_name="Absolute Rule", enforcement="absolute", context="Ctx A"
                ),
                MistPreference(
                    id="b", display_name="Preferred Guide", enforcement="preferred", context="Ctx B"
                ),
            ],
        )
        block = ctx.as_system_prompt_block()
        # Both rendered
        assert "Absolute Rule" in block
        assert "Preferred Guide" in block
        # Absolute MUST appear before preferred in the rendered order
        assert block.index("Absolute Rule") < block.index("Preferred Guide")


def _seeded(**overrides) -> MistContext:
    """A context shaped like `tests/fixtures/test-vault/identity/mist.md`."""
    fields = {
        "display_name": "MIST",
        "pronouns": "she/her",
        "self_concept": "A cognitive architecture for personal knowledge.",
        "traits": [
            MistTrait(
                id="trait-engineer-mindset",
                display_name="Engineer Mindset",
                axis="Persona",
                description=(
                    "Approaches every subject as an engineer. Curiosity about mechanisms, "
                    "evidence over authority."
                ),
            ),
            MistTrait(
                id="trait-direct",
                display_name="Direct",
                axis="Persona",
                description="Plain technical communication. No filler, no superlatives, no hype.",
            ),
            MistTrait(
                id="trait-local-first",
                display_name="Local-First",
                axis="Platform",
                description="Core functionality works offline. Local LLM, local graph.",
            ),
            MistTrait(
                id="trait-transparent",
                display_name="Transparent",
                axis="Platform",
                description="Operates transparently. Shows tool calls, logs decisions.",
            ),
        ],
        "capabilities": [
            MistCapability(
                id="cap-hybrid-retrieval",
                display_name="Hybrid Retrieval",
                description="Neo4j graph traversal combined with vector similarity.",
            ),
            MistCapability(
                id="cap-tool-calling",
                display_name="Tool Calling",
                description="Agentic invocation of system tools.",
            ),
        ],
        "preferences": [
            MistPreference(
                id="pref-no-fabrication",
                display_name="Never fabricate facts absent from knowledge graph",
                enforcement="absolute",
                context="Accuracy requirement. RAG-retrieved facts only.",
            ),
            MistPreference(
                id="pref-no-emoji",
                display_name="No emoji or unicode decoration",
                enforcement="absolute",
                context="Hard rule across all output channels.",
            ),
            MistPreference(
                id="pref-plain-text-voice",
                display_name="Plain text over markdown decoration in voice mode",
                enforcement="strong",
                context="Voice-primary interface makes markdown noise.",
            ),
        ],
    }
    fields.update(overrides)
    return MistContext(**fields)


SEEDED_CONVERSATION_BLOCK = (
    "You are MIST (she/her).\n"
    "A cognitive architecture for personal knowledge.\n"
    "\n"
    "About you:\n"
    "- Engineer Mindset: Approaches every subject as an engineer.\n"
    "- Direct: Plain technical communication.\n"
    "\n"
    "How you work:\n"
    "- Never fabricate facts absent from knowledge graph.\n"
    "- No emoji or unicode decoration.\n"
    "- Plain text over markdown decoration in voice mode.\n"
)


class TestSystemPromptBlockIsUnchanged:
    """The production render, pinned byte for byte: the voice guide style must not move it."""

    def test_the_seeded_render(self):
        assert _seeded().as_system_prompt_block() == (
            "You are MIST.\n"
            "Pronouns: she/her.\n"
            "A cognitive architecture for personal knowledge.\n"
            "\n"
            "HARD RULES (non-negotiable — violating these breaks the response contract):\n"
            "- Never fabricate facts absent from knowledge graph. Accuracy requirement. "
            "RAG-retrieved facts only.\n"
            "- No emoji or unicode decoration. Hard rule across all output channels.\n"
            "\n"
            "Traits:\n"
            "- Engineer Mindset (Persona): Approaches every subject as an engineer. Curiosity "
            "about mechanisms, evidence over authority.\n"
            "- Direct (Persona): Plain technical communication. No filler, no superlatives, "
            "no hype.\n"
            "- Local-First (Platform): Core functionality works offline. Local LLM, local graph.\n"
            "- Transparent (Platform): Operates transparently. Shows tool calls, logs decisions.\n"
            "\n"
            "Capabilities:\n"
            "- Hybrid Retrieval: Neo4j graph traversal combined with vector similarity.\n"
            "- Tool Calling: Agentic invocation of system tools.\n"
            "\n"
            "Preferences (soft guidance):\n"
            "- Plain text over markdown decoration in voice mode. Voice-primary interface makes "
            "markdown noise.\n"
        )


class TestConversationBlock:
    """`as_conversation_block` renders the seeded identity without contract framing."""

    def test_the_seeded_render(self):
        assert _seeded().as_conversation_block() == SEEDED_CONVERSATION_BLOCK

    def test_no_hard_rules_or_enforcement_labels(self):
        block = _seeded().as_conversation_block()

        assert "HARD RULES" not in block
        assert "(absolute)" not in block
        assert "absolute" not in block
        assert "non-negotiable" not in block

    def test_no_preference_context(self):
        block = _seeded().as_conversation_block()

        assert "Accuracy requirement" not in block
        assert "Hard rule across all output channels" not in block
        assert "Voice-primary interface" not in block

    def test_no_platform_trait(self):
        block = _seeded().as_conversation_block()

        assert "Local-First" not in block
        assert "Transparent" not in block
        assert "Platform" not in block

    def test_no_capability(self):
        block = _seeded().as_conversation_block()

        assert "Hybrid Retrieval" not in block
        assert "vector similarity" not in block
        assert "Tool Calling" not in block

    def test_line_breaks_in_a_description_or_context_keep_one_line_per_item(self):
        """The daily seed holds descriptions and contexts that span lines."""
        ctx = _seeded(
            traits=[
                MistTrait(
                    id="trait-engineer-mindset",
                    display_name="Engineer Mindset",
                    axis="Persona",
                    description="Approaches every\n  subject as an\tengineer.\nCuriosity first.",
                ),
            ],
            preferences=[
                MistPreference(
                    id="pref-no-ai-slop",
                    display_name="No AI slop",
                    enforcement="absolute",
                    context="Technical language only.\nNo superlatives.\n\nNo filler.",
                ),
            ],
        )

        block = ctx.as_conversation_block()

        list_lines = [line for line in block.splitlines() if line.startswith("- ")]
        assert list_lines == [
            "- Engineer Mindset: Approaches every subject as an engineer.",
            "- No AI slop.",
        ]
        assert "Curiosity first" not in block
        assert "superlatives" not in block

    def test_a_trait_without_a_description_is_its_name(self):
        ctx = _seeded(
            traits=[MistTrait(id="t", display_name="Warm", axis="Persona", description="  ")]
        )

        assert "- Warm\n" in ctx.as_conversation_block()

    def test_a_description_with_no_sentence_end_is_kept_whole(self):
        ctx = _seeded(
            traits=[
                MistTrait(id="t", display_name="Warm", axis="Persona", description="Friendly tone")
            ]
        )

        assert "- Warm: Friendly tone\n" in ctx.as_conversation_block()

    def test_an_empty_identity_is_the_identity_line_alone(self):
        ctx = MistContext(display_name="MIST", pronouns="she/her", self_concept="")

        assert ctx.as_conversation_block() == "You are MIST (she/her).\n"

    def test_no_pronouns_leaves_the_brackets_out(self):
        ctx = MistContext(display_name="MIST", pronouns="", self_concept="")

        assert ctx.as_conversation_block() == "You are MIST.\n"

    def test_the_block_opens_with_you_are_mist(self):
        assert _seeded().as_conversation_block().startswith("You are MIST")


class TestMistContextForwardCompat:
    """Cluster 3 forward-compat: optional fields with safe defaults for Cluster 8 (ADR-010)."""

    def test_default_forward_compat_fields(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
        )
        assert ctx.vault_note_path is None
        assert ctx.authored_by == "mist"

    def test_forward_compat_fields_are_overridable(self):
        ctx = MistContext(
            display_name="MIST",
            pronouns="she/her",
            self_concept="",
            vault_note_path="mist-memory/identity/mist.md",
            authored_by="user-edit",
        )
        assert ctx.vault_note_path == "mist-memory/identity/mist.md"
        assert ctx.authored_by == "user-edit"

"""Structured holder for MIST's seeded identity, plus system-prompt renderer.

Populated by KnowledgeRetriever.retrieve_mist_context() from the graph's
MistIdentity node and outgoing HAS_TRAIT/HAS_CAPABILITY/HAS_PREFERENCE edges.
Consumed by ConversationHandler to prepend a persona block to the system
prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MistTrait:
    """A personality or operational axis trait seeded onto the MistIdentity node."""

    id: str
    display_name: str
    axis: str  # "Persona" | "Platform"
    description: str


@dataclass(frozen=True)
class MistCapability:
    """A functional capability seeded onto the MistIdentity node."""

    id: str
    display_name: str
    description: str


@dataclass(frozen=True)
class MistPreference:
    """A behavioral preference seeded onto the MistIdentity node."""

    id: str
    display_name: str
    enforcement: str  # "absolute" | "preferred" | "informational"
    context: str


@dataclass(frozen=True)
class MistContext:
    """Aggregated identity snapshot returned by KnowledgeRetriever.retrieve_mist_context()."""

    display_name: str
    pronouns: str
    self_concept: str
    traits: list[MistTrait] = field(default_factory=list)
    capabilities: list[MistCapability] = field(default_factory=list)
    preferences: list[MistPreference] = field(default_factory=list)
    # Forward-compat for ADR-010 (Cluster 8 vault-owned identity). Safe
    # defaults preserve today's behavior; populated by Cluster 8 when
    # MistContext is derived from mist-memory/identity/mist.md.
    vault_note_path: str | None = None
    authored_by: str = (
        "mist"  # "mist" | "mist-pending-review" | "user" | "user-edit" | "user-rejected"
    )

    def as_system_prompt_block(self) -> str:
        """Render the persona as a system-prompt block with hard-constraint framing."""
        lines: list[str] = []
        lines.append(f"You are {self.display_name}.")
        if self.pronouns:
            lines.append(f"Pronouns: {self.pronouns}.")
        if self.self_concept:
            lines.append(self.self_concept.strip())
        lines.append("")

        absolute = [p for p in self.preferences if p.enforcement == "absolute"]
        non_absolute = [p for p in self.preferences if p.enforcement != "absolute"]

        if absolute:
            lines.append(
                "HARD RULES (non-negotiable — violating these breaks the response contract):"
            )
            for p in absolute:
                ctx = (p.context or "").strip()
                lines.append(f"- {p.display_name}. {ctx}" if ctx else f"- {p.display_name}.")
            lines.append("")

        if self.traits:
            lines.append("Traits:")
            for t in self.traits:
                desc = (t.description or "").strip()
                lines.append(
                    f"- {t.display_name} ({t.axis}): {desc}"
                    if desc
                    else f"- {t.display_name} ({t.axis})"
                )
            lines.append("")

        if self.capabilities:
            lines.append("Capabilities:")
            for c in self.capabilities:
                desc = (c.description or "").strip()
                lines.append(f"- {c.display_name}: {desc}" if desc else f"- {c.display_name}")
            lines.append("")

        if non_absolute:
            lines.append("Preferences (soft guidance):")
            for p in non_absolute:
                ctx = (p.context or "").strip()
                lines.append(f"- {p.display_name}. {ctx}" if ctx else f"- {p.display_name}.")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def as_conversation_block(self) -> str:
        """Render the persona for the `voice_guide` style, without contract framing.

        The identity line and self-concept, then each Persona-axis trait with the first
        sentence of its description, then each preference by display name. The production
        block's HARD RULES banner, enforcement labels and preference contexts are what this
        render leaves out. Platform traits and capabilities are left out too: the tool
        schemas carry what the model needs to act, and the voice guide is written as talk,
        not as a feature list.
        """
        if self.pronouns:
            lines: list[str] = [f"You are {self.display_name} ({self.pronouns})."]
        else:
            lines = [f"You are {self.display_name}."]
        if self.self_concept and self.self_concept.strip():
            lines.append(self.self_concept.strip())

        persona_traits = [t for t in self.traits if t.axis == "Persona"]
        if persona_traits:
            lines.append("")
            lines.append("About you:")
            for t in persona_traits:
                sentence = _first_sentence(t.description or "")
                lines.append(
                    f"- {t.display_name}: {sentence}" if sentence else f"- {t.display_name}"
                )

        if self.preferences:
            lines.append("")
            lines.append("How you work:")
            for p in self.preferences:
                lines.append(f"- {p.display_name}.")

        return "\n".join(lines) + "\n"


_SENTENCE_END = re.compile(r".*?[.!?](?=\s|$)")


def _first_sentence(text: str) -> str:
    """The first sentence of `text`, its whitespace collapsed to single spaces.

    A seeded description can hold line breaks inside a sentence; collapsing keeps one
    list line per trait. Text with no sentence end is returned whole.
    """
    collapsed = " ".join(text.split())
    match = _SENTENCE_END.match(collapsed)
    return match.group(0) if match else collapsed

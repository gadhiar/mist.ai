"""Whole-sentence patterns for the filler backstop at the stream gate.

A spoken reply should start with the answer, and a stock opener ("Great question!") or a
generic closing offer ("Let me know if you need anything else.") delays it or trails it with
nothing the user asked for. `_PassEmitter` in `conversation_handler` holds a sentence that
matches one of these patterns and drops it when the rest of the turn carries the answer.

The patterns are the ones H1 measured against the naturalness eval. They are narrower than the
eval's `filler` markers, which stay broader because they measure the behaviour, and they match
no authored reference reply in `scripts/eval_harness/naturalness/conversations.json`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

OPENER_PATTERN = re.compile(
    r"^\W*(?:(?:great|good|excellent) question|certainly|absolutely|sure thing"
    r"|i'?d be (?:happy|glad) to help|i'?m (?:happy|glad) to help|here'?s what i found)\W*$",
    re.IGNORECASE,
)

CLOSING_PATTERN = re.compile(
    r"^\W*(?:let me know if (?:you need|there'?s|there is|you have) anything (?:else|more)\b.*"
    r"|is there anything else\b.*|anything else i can (?:help|do)\b.*"
    r"|feel free to (?:ask|reach out|let me know)\b.*|(?:i )?hope (?:that|this) helps\b.*"
    r"|happy to help\b.*|if you (?:need|have) anything else\b.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class FillerGate:
    """Matches one sentence against the opener and closing-offer patterns.

    A value, not a service: the handler builds the default one when `filler_backstop` is on,
    and a test can pass its own patterns.

    Attributes:
        opener: Matches a sentence that is only a stock opener.
        closing: Matches a sentence that is only a generic closing offer.
    """

    opener: re.Pattern[str]
    closing: re.Pattern[str]

    @classmethod
    def default(cls) -> FillerGate:
        """The gate built from the patterns settled at H1."""
        return cls(opener=OPENER_PATTERN, closing=CLOSING_PATTERN)

    def is_opener(self, sentence: str) -> bool:
        """True when `sentence`, whitespace trimmed, is only a stock opener."""
        return self.opener.match(sentence.strip()) is not None

    def is_closing_offer(self, sentence: str) -> bool:
        """True when `sentence`, whitespace trimmed, is only a generic closing offer."""
        return self.closing.match(sentence.strip()) is not None

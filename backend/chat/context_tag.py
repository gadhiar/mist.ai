"""The one tag that marks injected turn context in a prompt.

Everything the handler adds to a turn that the user did not say (the date line, the
interruption note, retrieval, the memory block, the active state, the spoken register) reaches
the model inside one `<context>` block, which the static template explains once; a decision made
on screen enters history as a note in a block of its own. A block is only a boundary if
nothing inside it can close it or open another, so every text wrapped here is escaped first.

The escape copies the shape `backend/memory/block.py` uses for memory tags rather than importing
it: `block` loads memory's config, fact index, ranking and temporal modules, and this module
needs only `re`.
"""

from __future__ import annotations

import re

CONTEXT_OPEN = "<context>"
CONTEXT_CLOSE = "</context>"

# A context tag in any spelling a reader could take for the block's own markers: any case,
# whitespace or zero-width characters between the parts, a missing `>` or attributes, and the
# fullwidth and small forms of `<`. Only the opening bracket matters, so it is the part replaced.
# The invisible and lookalike characters are named by code point so none sits in the source.
_ZERO_WIDTH = "".join(chr(point) for point in (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF))
_OPEN_BRACKETS = "<" + chr(0xFF1C) + chr(0xFE64)
_GAP = rf"[\s{_ZERO_WIDTH}]*"
_CONTEXT_TAG_RE = re.compile(rf"[{_OPEN_BRACKETS}]{_GAP}/?{_GAP}context", re.IGNORECASE)
_ESCAPED_BRACKET = "&lt;"


def escape_context_tags(text: str) -> str:
    """Replace the bracket of every context tag with `&lt;`, so no text can open or close a block.

    Any other `<` is left as it is: the text is read by a model, not parsed as markup.
    """
    return _CONTEXT_TAG_RE.sub(lambda match: _ESCAPED_BRACKET + match.group(0)[1:], text)


def wrap_context(text: str) -> str:
    """Return `text`, escaped, between `CONTEXT_OPEN` and `CONTEXT_CLOSE` on their own lines."""
    return f"{CONTEXT_OPEN}\n{escape_context_tags(text)}\n{CONTEXT_CLOSE}"

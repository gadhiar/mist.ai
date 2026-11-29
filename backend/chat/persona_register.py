"""The persona's register: how MIST addresses the user, read from the persona's YAML.

Capabilities' templated replies and the conversation prompt both address the user. Both take the
form from one `PersonaRegister`, loaded from `<profiles_root>/<profile>/personality.yaml`, so the
spoken action replies and the model's own replies cannot name the user differently. Changing the
register means changing that YAML, not code.

The register line in the prompt has two styles (`PersonaStyle`). `production` is the casual
register sentence plus the address sentence. `voice_guide` is the profile's `character` and its
`voice_guide` lines. The YAML keys are read and type-checked in both styles, so a malformed file
fails at startup whichever style is running.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from backend.errors import CapabilityConfigError
from backend.knowledge.config import PERSONA_STYLES, PersonaStyle

logger = logging.getLogger(__name__)

PERSONALITY_FILE = "personality.yaml"

CASUAL_REGISTER = "Keep a casual but respectful register."
"""The register sentence every production prompt carries, with or without an address form."""

_ADDRESS_SENTENCE = "Address the user as {form} now and then, never in every reply."

VOICE_GUIDE_HEADING = "How you talk:"
"""The line that opens the guide's `- ` lines in the `voice_guide` render."""

ADDRESS_PLACEHOLDER = "{address_form}"
"""Where a guide line names the address form; a line holding it is dropped without one."""


@dataclass(frozen=True, slots=True)
class PersonaRegister:
    """The address form and register line of one persona; a capabilities `ReplyRegister`.

    Attributes:
        form: The address form ("boss"), or None when the persona uses none.
        character: The profile's `character` paragraph, or None when it has none.
        voice_guide: The profile's `voice_guide` lines, in file order.
        style: Which register line `prompt_line` renders.
    """

    form: str | None
    character: str | None = None
    voice_guide: tuple[str, ...] = ()
    style: PersonaStyle = "production"

    def __post_init__(self) -> None:
        """Refuse a style outside `PERSONA_STYLES`, which would render a line nobody chose.

        Raises:
            ValueError: `style` is not one of `PERSONA_STYLES`.
        """
        if self.style not in PERSONA_STYLES:
            raise ValueError(
                f"Unknown persona style {self.style!r}; known styles: {', '.join(PERSONA_STYLES)}"
            )

    @classmethod
    def load(
        cls, profiles_root: Path, profile: str, style: PersonaStyle = "production"
    ) -> PersonaRegister:
        """Read `<profiles_root>/<profile>/personality.yaml`.

        A missing file is not fatal: the persona then has no address form and no guide, and
        one warning names the path, so a deployment without the file still answers, unaddressed.

        Raises:
            ValueError: `style` is not one of `PERSONA_STYLES`.
            CapabilityConfigError: The file is not valid YAML, is not a mapping, its
                `address_form` or `character` is neither text nor null, or its `voice_guide`
                is neither a list of text nor null. The message names the file.
        """
        if style not in PERSONA_STYLES:
            raise ValueError(
                f"Unknown persona style {style!r}; known styles: {', '.join(PERSONA_STYLES)}"
            )
        path = profiles_root / profile / PERSONALITY_FILE
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            logger.warning("No personality file at %s; the persona has no address form", path)
            return cls(form=None, style=style)
        try:
            config = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise CapabilityConfigError(f"{path} is not valid YAML: {exc}") from exc
        if config is None:
            return cls(form=None, style=style)
        if not isinstance(config, dict):
            raise CapabilityConfigError(f"{path} must be a mapping, not {type(config).__name__}")
        # A blank form would put an empty name in the prompt line; treat it as none.
        form = _optional_text(config, "address_form", path)
        return cls(
            form=form,
            character=_optional_text(config, "character", path),
            voice_guide=_guide_lines(config, path),
            style=style,
        )

    def address_form(self) -> str | None:
        """Return the address form, or None when the persona uses none."""
        return self.form

    def prompt_line(self) -> str:
        """Return the register line for the prompt's stable prefix.

        It depends only on the loaded file and the style, so it is the same on every turn and
        never moves the cached prefix. In the `voice_guide` style a profile with neither
        `character` nor `voice_guide` keeps the production line.
        """
        if self.style == "voice_guide":
            guide = self._voice_guide_render()
            if guide:
                return guide
        if self.form is None:
            return CASUAL_REGISTER
        return f"{CASUAL_REGISTER} {_ADDRESS_SENTENCE.format(form=self.form)}"

    def _voice_guide_render(self) -> str:
        """`{character}`, a blank line, the heading, then one `- ` line per guide entry."""
        lines = [
            line if self.form is None else line.replace(ADDRESS_PLACEHOLDER, self.form)
            for line in self.voice_guide
            if self.form is not None or ADDRESS_PLACEHOLDER not in line
        ]
        sections: list[str] = []
        if self.character:
            sections.append(self.character)
        if lines:
            sections.append("\n".join([VOICE_GUIDE_HEADING, *(f"- {line}" for line in lines)]))
        return "\n\n".join(sections)


def _optional_text(config: dict, key: str, path: Path) -> str | None:
    """Return `config[key]` stripped, or None when it is absent, null or blank.

    Raises:
        CapabilityConfigError: The value is neither text nor null.
    """
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CapabilityConfigError(
            f"{path}: {key} must be text or null, not {type(value).__name__}"
        )
    return value.strip() or None


def _guide_lines(config: dict, path: Path) -> tuple[str, ...]:
    """Return the `voice_guide` lines stripped, blank ones left out.

    Raises:
        CapabilityConfigError: The value is not a list of text, nor null.
    """
    value = config.get("voice_guide")
    if value is None:
        return ()
    if not isinstance(value, list):
        raise CapabilityConfigError(
            f"{path}: voice_guide must be a list of text or null, not {type(value).__name__}"
        )
    for line in value:
        if not isinstance(line, str):
            raise CapabilityConfigError(
                f"{path}: voice_guide entries must be text, not {type(line).__name__}"
            )
    return tuple(line.strip() for line in value if line.strip())

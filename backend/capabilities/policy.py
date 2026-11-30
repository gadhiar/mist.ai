"""Confirmation policy: whether a validated call runs, waits for a yes, or is refused.

The mode is per tool: `ToolSpec.default_policy`, optionally overridden by a YAML file
(`MIST_CAPABILITY_POLICY_FILE`, `{tool_name: mode}`). `confirm` proposes every call it governs,
whatever its source. A call run by an approved proposal skips policy, because the approval was
the confirmation; only `deny` still refuses it. The file is the precursor of ADR-020's proposed
`permissions` block.

A retired mode (`_RETIRED_MODES`) ran a grammar match and confirmed a model call. With the
grammars gone every call is a model call, so it would ask for a yes on every call: a file or a
spec that still names it loads as `confirm`, with a warning, rather than refusing a file written
before.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Literal

import yaml
from pydantic import BaseModel

from backend.errors import CapabilityConfigError

from .contracts import Capability, ConfirmPolicy, InvocationContext, ToolSpec

logger = logging.getLogger(__name__)

_MODES: frozenset[str] = frozenset({"allow", "confirm", "deny"})

_RETIRED_MODES: Mapping[str, ConfirmPolicy] = {"confirm_inferred": "confirm"}
"""Each retired mode and the mode it loads as."""

Decision = Literal["allow", "confirm", "deny"]


class PolicyTable:
    """The effective confirmation mode of each tool."""

    def __init__(self, modes: Mapping[str, ConfirmPolicy]) -> None:
        self._modes = dict(modes)

    @classmethod
    def from_specs(cls, specs: Iterable[ToolSpec], overrides_path: str | None) -> PolicyTable:
        """Build the table from each tool's default, then apply the overrides file.

        An unknown tool name in the file is logged once (all names in one warning) and ignored,
        so a file written for a capability that is not built still loads. Any invalid mode
        refuses the whole file, so a typo never leaves one tool on a weaker mode than intended.
        A retired mode, in the file or as a spec's default, loads as its successor; one
        warning names the tools it touched.

        Args:
            specs: Every registered tool.
            overrides_path: The YAML file, or None for defaults only.

        Raises:
            CapabilityConfigError: The file cannot be read or parsed, is not a mapping of tool
                names to modes, or names an invalid mode. The message is meant to be reported
                to the user while the defaults stay in force.
        """
        retired: dict[str, str] = {}
        modes: dict[str, ConfirmPolicy] = {}
        for spec in specs:
            modes[spec.name] = _current(spec.name, spec.default_policy, retired)
        if overrides_path is not None:
            _apply_overrides(modes, overrides_path, retired)
        for old, new in sorted(_RETIRED_MODES.items()):
            names = sorted(name for name, mode in retired.items() if mode == old)
            if names:
                logger.warning(
                    "Policy mode %r is retired and loads as %r for: %s",
                    old,
                    new,
                    ", ".join(names),
                )
        return cls(modes)

    def decide(
        self, spec: ToolSpec, args: BaseModel, ctx: InvocationContext, capability: Capability
    ) -> Decision:
        """Decide a validated call by its tool's mode.

        `capability.escalate` can only raise an allowed `model` or `fastpath` call to confirm. It
        is not consulted for source `proposal`: that call was already confirmed once, and a fresh
        proposal would stop it from ever running.
        """
        mode = self._modes.get(spec.name, spec.default_policy)
        if mode == "deny":
            return "deny"
        if ctx.source == "proposal":
            return "allow"
        if mode == "confirm":
            return "confirm"
        if capability.escalate(spec.name, args):
            return "confirm"
        return "allow"


def _current(name: str, mode: str, retired: dict[str, str]) -> ConfirmPolicy:
    """Return `mode`, or its successor when it is retired, noting `name` in `retired`."""
    successor = _RETIRED_MODES.get(mode)
    if successor is None:
        return mode  # type: ignore[return-value]  # a current mode, checked by the caller
    retired[name] = mode
    return successor


def _apply_overrides(
    modes: dict[str, ConfirmPolicy], overrides_path: str, retired: dict[str, str]
) -> None:
    """Apply the file's modes to the tools in `modes`; see `PolicyTable.from_specs`."""
    overrides = _read_overrides(overrides_path)
    invalid = sorted(
        f"{name}: {mode!r}"
        for name, mode in overrides.items()
        if not (isinstance(mode, str) and (mode in _MODES or mode in _RETIRED_MODES))
    )
    if invalid:
        raise CapabilityConfigError(
            f"policy file {overrides_path} has invalid modes ({'; '.join(invalid)}); "
            f"valid modes: {', '.join(sorted(_MODES))}"
        )
    unknown = sorted(name for name in overrides if name not in modes)
    if unknown:
        logger.warning(
            "Policy file %s names unknown tools, ignored: %s",
            overrides_path,
            ", ".join(unknown),
        )
    for name, mode in overrides.items():
        if name in modes:
            # The file's mode replaces the spec's, so only a retired one in the file is noted.
            retired.pop(name, None)
            modes[name] = _current(name, str(mode), retired)


def _read_overrides(path: str) -> dict[str, object]:
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except OSError as exc:
        raise CapabilityConfigError(f"policy file {path} cannot be read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise CapabilityConfigError(f"policy file {path} is not valid YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict) or not all(isinstance(key, str) for key in loaded):
        raise CapabilityConfigError(f"policy file {path} must map tool names to modes")
    return loaded

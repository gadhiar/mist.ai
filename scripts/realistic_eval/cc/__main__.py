"""`python -m scripts.realistic_eval.cc {prepare,parse} ...`: the Claude Code arm's commands.

`prepare` imports MIST's backend (it applies the oracle transforms), so it runs in the backend
image; `parse` is standard library only. Each subcommand is imported only when chosen, so
`parse` runs without the backend's packages.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

EXIT_BAD_INPUT = 2
_USAGE = "usage: python -m scripts.realistic_eval.cc {prepare,parse} [options]"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else None
    if command == "prepare":
        from .prepare import main as prepare_main

        return prepare_main(args[1:])
    if command == "parse":
        from .parse import main as parse_main

        return parse_main(args[1:])
    print(_USAGE, file=sys.stderr)
    return EXIT_BAD_INPUT


if __name__ == "__main__":
    sys.exit(main())

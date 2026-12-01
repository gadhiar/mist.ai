"""Entry point for `python -m scripts.model_bench.capability_tools`: see `harness.main`.

The call is guarded so that importing the module (the repository's import-walk tests import
every module under `scripts/`) parses no argv and exits nothing.
"""

from .harness import main

if __name__ == "__main__":
    raise SystemExit(main())

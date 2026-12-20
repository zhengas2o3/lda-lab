"""Allow ``python3 -m lda_lab ...`` as an alias for the ``lda-lab`` CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

"""Module entrypoint enabling `python -m evomatter <command>`."""

from __future__ import annotations

from evomatter.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

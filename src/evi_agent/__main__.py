"""Module entrypoint for `python -m evi_agent`."""

from __future__ import annotations

import sys

from evi_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

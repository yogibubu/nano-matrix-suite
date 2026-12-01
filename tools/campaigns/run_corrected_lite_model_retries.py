#!/usr/bin/env python3
"""Compatibility entrypoint for the saved corrected-lite retry preset."""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.campaigns.run_model_retries import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(["--preset", "corrected-lite", "--apply", *sys.argv[1:]]))

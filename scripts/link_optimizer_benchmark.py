#!/usr/bin/env python3
"""Compatibility entry point for the canonical benchmark tool."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/benchmarks/link_optimizer_benchmark.py"), run_name="__main__")

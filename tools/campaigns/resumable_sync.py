#!/usr/bin/env python3
"""Resumable, checksum-verified remote synchronization wrapper."""
from __future__ import annotations
import argparse, subprocess

def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("source"); p.add_argument("destination"); args = p.parse_args()
    command = ["rsync", "-a", "--partial", "--append-verify", "--checksum", args.source, args.destination]
    return subprocess.run(command, check=False).returncode
if __name__ == "__main__": raise SystemExit(main())

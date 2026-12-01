"""Controlled remote QM smoke runner for Oracle and Mac Studio.

Dry-run is the default.  ``--run`` is required to submit a real calculation;
the input must already be a validated, fixed-geometry smoke input.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_core import configured_remote_machine
from matrix_engines import remote_qm_submit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--engine", default="gdv32")
    parser.add_argument(
        "--machine", "--host", dest="machine", default="", help="configured logical machine name"
    )
    parser.add_argument("--remote-root", default="", help="override the configured QM root")
    parser.add_argument("--run", action="store_true", help="submit the real smoke calculation")
    args = parser.parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"input does not exist: {input_path}")
    machine = configured_remote_machine(args.machine, engine=args.engine)
    remote_root = args.remote_root or machine.qm_root
    if not args.run:
        print(f"DRY-RUN: {args.engine} on {machine.name} ({machine.host}) using {input_path}")
        print("Use --run only with a validated smoke input and explicit authorization.")
        return 0
    result = remote_qm_submit(
        input_path,
        engine=args.engine,
        host=machine.host,
        remote_root=remote_root,
    )
    print(f"submitted {result.job} on {result.host}: {result.workdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

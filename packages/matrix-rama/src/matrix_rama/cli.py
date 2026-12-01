"""Minimal RAMA contract validator and handoff writer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import ReactionPathCandidate, ReactionPathEnsemble
from .orchestration import build_sentinel_request
from .plotting import write_connection_network_bundle


def _load(path: Path) -> ReactionPathEnsemble:
    payload = json.loads(path.read_text(encoding="utf-8"))
    paths = tuple(ReactionPathCandidate(**item) for item in payload.get("paths", ()))
    return ReactionPathEnsemble(
        run_id=payload["run_id"],
        paths=paths,
        coordinate_contract=payload.get("coordinate_contract", {}),
        metadata=payload.get("metadata", {}),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="matrix-rama")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("input", type=Path)
    validate.add_argument("--output", type=Path)
    request = subparsers.add_parser("sentinel-request")
    request.add_argument("input", type=Path); request.add_argument("points", type=Path); request.add_argument("output", type=Path)
    handoff = subparsers.add_parser("cypher-handoff")
    handoff.add_argument("input", type=Path); handoff.add_argument("output", type=Path)
    finalize = subparsers.add_parser(
        "finalize-search",
        help="write the standard publication figure bundle at the end of a search",
    )
    finalize.add_argument("input", type=Path)
    finalize.add_argument("output_directory", type=Path)
    finalize.add_argument("--stem", default="connection-network")
    args = parser.parse_args(argv)
    if args.command == "validate":
        ensemble = _load(args.input)
        output = ensemble.to_dict()
        if args.output is None:
            print(json.dumps(output, indent=2, sort_keys=True))
        else:
            args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    if args.command == "sentinel-request":
        ensemble = _load(args.input); points = json.loads(args.points.read_text(encoding="utf-8")); payload = build_sentinel_request(ensemble, points)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); return 0
    if args.command == "cypher-handoff":
        ensemble = _load(args.input); args.output.write_text(json.dumps(ensemble.cypher_handoff(), indent=2, sort_keys=True) + "\n", encoding="utf-8"); return 0
    if args.command == "finalize-search":
        ensemble = _load(args.input)
        outputs = write_connection_network_bundle(
            ensemble, args.output_directory, stem=args.stem
        )
        print(json.dumps({"run_id": ensemble.run_id, "figures": [str(path) for path in outputs]}, indent=2))
        return 0
    return 2


__all__ = ["main"]

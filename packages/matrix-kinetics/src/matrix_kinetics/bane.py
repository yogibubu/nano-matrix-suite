"""Public BANE entry point; scientific operations retain their existing owners."""
from __future__ import annotations

import argparse
from pathlib import Path


def run(branch: str, request: Path | str, output: Path | str) -> int:
    """Dispatch an explicit activated, barrierless or network request.

    A and B consume the established JSON formats. N accepts JSON or the
    shared MASTER_EQUATION XYZIN section. No format or energy origin is
    inferred, and this router never acquires electronic data.
    """
    branch = str(branch).upper()
    if branch not in {"A", "B", "N"}:
        raise ValueError("BANE branch must be A, B or N")
    request, output = Path(request), Path(output)
    if request.resolve() == output.resolve():
        raise ValueError("BANE requires a separate output; input is preserved")
    if branch == "B":
        import json
        try:
            payload=json.loads(request.read_text())
        except json.JSONDecodeError:
            payload={}
        if isinstance(payload,dict) and payload.get("schema")=="matrix.bane.qualified_capture_request.v1":
            from .qualified_capture import run_qualified_capture
            result=run_qualified_capture(request)
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(json.dumps(result,indent=2)+"\n")
            return 0
        if isinstance(payload, dict) and payload.get("schema") == "matrix.bane.keck_analysis_request.v1":
            from .vrc_first_passage import run_keck_analysis
            result = run_keck_analysis(request)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            return 0
        from .vrc_cli import main

        return main([str(request), str(output)])
    if branch == "N":
        from .master_equation import run_file

        output.parent.mkdir(parents=True, exist_ok=True)
        run_file(request, output)
        return 0
    from matrix_core.exchange_contracts import write_exchange_json
    from .tunneling_workflow import run_advanced_tunneling_request

    result = run_advanced_tunneling_request(request)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_exchange_json(output, result)
    return 0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    branches = parser.add_subparsers(dest="branch", required=True)
    for key, description in (
        ("A", "Activated reactions: SCT--SCTST and path tunnelling"),
        ("B", "Barrierless reactions: variational capture"),
        ("N", "Reaction networks: chemical master equations"),
    ):
        child = branches.add_parser(key, aliases=[key.lower()], help=description)
        child.add_argument("request", type=Path)
        child.add_argument("output", type=Path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="matrix-bane",
        description="BANE: Barrierless and Activated Network Evaluation",
    )
    add_arguments(parser)
    args = parser.parse_args(argv)
    return run(args.branch, args.request, args.output)


if __name__ == "__main__":
    raise SystemExit(main())

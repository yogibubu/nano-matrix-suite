"""Command-line access to NIOBE inspection and projection reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analysis import inspect_array, pca_report, write_json_report
from .validation import validate_report_file
from .catalog import catalog_artifacts
from .compare import compare_arrays
from .reports import write_html_report, write_pdf_report
from .dashboard import write_dashboard
from .io import load_array, load_report
from .visualization import plot_pca


def _array(path: Path) -> np.ndarray:
    return load_array(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="niobe")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("output", type=Path)
    pca = subparsers.add_parser("pca")
    pca.add_argument("input", type=Path)
    pca.add_argument("output", type=Path)
    pca.add_argument("--components", type=int, default=3)
    pca.add_argument("--standardize", action="store_true")
    plot = subparsers.add_parser("plot-pca")
    plot.add_argument("input", type=Path); plot.add_argument("output", type=Path)
    plot.add_argument("--x-component", type=int, default=0); plot.add_argument("--y-component", type=int, default=1)
    validate = subparsers.add_parser("validate")
    validate.add_argument("input", type=Path)
    validate.add_argument("output", type=Path)
    validate.add_argument("--expected-schema")
    catalog = subparsers.add_parser("catalog")
    catalog.add_argument("input", type=Path)
    catalog.add_argument("output", type=Path)
    compare = subparsers.add_parser("compare")
    compare.add_argument("left", type=Path); compare.add_argument("right", type=Path); compare.add_argument("output", type=Path)
    compare.add_argument("--atol", type=float, default=0.0); compare.add_argument("--rtol", type=float, default=0.0)
    report = subparsers.add_parser("report")
    report.add_argument("output", type=Path); report.add_argument("inputs", nargs="+", type=Path)
    dashboard = subparsers.add_parser("dashboard")
    dashboard.add_argument("output", type=Path); dashboard.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        write_dashboard([load_report(path) for path in args.inputs], args.output)
        return 0
    if args.command == "report":
        reports = [load_report(path) for path in args.inputs]
        if args.output.suffix.lower() == ".pdf": write_pdf_report(reports, args.output)
        else: write_html_report(reports, args.output)
        return 0
    if args.command == "compare":
        write_json_report(compare_arrays(args.left, args.right, atol=args.atol, rtol=args.rtol), args.output)
        return 0
    if args.command == "catalog":
        write_json_report(catalog_artifacts(args.input), args.output)
        return 0
    if args.command == "validate":
        report = validate_report_file(args.input, expected_schema=args.expected_schema)
        write_json_report(report, args.output)
        return 0 if report["valid"] else 1
    if args.command == "plot-pca":
        plot_pca(load_report(args.input), args.output, x_component=args.x_component, y_component=args.y_component)
        return 0
    values = _array(args.input)
    report = (
        inspect_array(values)
        if args.command == "inspect"
        else pca_report(values, components=args.components, standardize=args.standardize)
    )
    write_json_report(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

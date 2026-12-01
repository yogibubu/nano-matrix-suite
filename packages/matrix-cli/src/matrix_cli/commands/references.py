"""References command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_helpers import (
    UNHANDLED,
)

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "multistructure-reference-search":
        from matrix_morpheus import search_reference_library

        result = search_reference_library(
            args.query_xyz,
            library_root=args.library_root,
            top_k=args.top_k,
            include_ring_comparison=not args.no_ring_comparison,
            ring_weight=args.ring_weight,
            outdir=args.outdir,
        )
        print(f"reference_library: {result.library_root}")
        print(f"matches: {len(result.matches)}")
        print(f"skipped: {len(result.skipped)}")
        if result.matches:
            top = result.matches[0]
            print(f"top_match: {top.slug} similarity={top.similarity_combined:.8g}")
        print(f"outputs: {args.outdir}")
        return 0
    if args.command == "multistructure-build-reference-geometry":
        from matrix_morpheus import build_reference_assisted_geometry

        apply_kinds = tuple(args.apply_kind) if args.apply_kind else None
        kwargs = {}
        if apply_kinds is not None:
            kwargs["apply_kinds"] = apply_kinds
        result = build_reference_assisted_geometry(
            args.query_xyz,
            library_root=args.library_root,
            top_library_matches=args.top_library_matches,
            max_fragment_matches=args.max_fragment_matches,
            min_fragment_support=args.min_fragment_support,
            zeff_threshold=args.zeff_threshold,
            include_ring_comparison=not args.no_ring_comparison,
            ring_weight=args.ring_weight,
            outdir=args.outdir,
            **kwargs,
        )
        print(f"reference_library: {result.library_root}")
        print(f"targets: {len(result.targets)}")
        print(f"unmatched: {len(result.unmatched)}")
        print(f"iterations: {result.iterations}")
        print(f"rms_target_residual_final: {result.rms_target_residual_final:.8g}")
        print(f"outputs: {args.outdir}")
        return 0
    return UNHANDLED

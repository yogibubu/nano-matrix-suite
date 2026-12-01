"""Fragments command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_helpers import (
    UNHANDLED,
)

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "fragments" and args.fragments_command == "plan":
        from matrix_fragments import write_fragment_plan_section

        write_fragment_plan_section(args.xyzin)
        print(f"Planned MATRIX fragment workflow: {args.xyzin}")
        return 0
    if args.command == "fragments" and args.fragments_command == "build":
        from matrix_fragments import write_fragment_build_section

        definition = write_fragment_build_section(args.xyzin)
        print(
            "Built MATRIX fragments: "
            f"{args.xyzin} (fragments={len(definition.fragments)}, "
            f"reference={definition.reference_fragment})"
        )
        return 0
    if args.command == "fragments" and args.fragments_command == "set-state":
        from matrix_fragments import write_fragment_electronic_states

        states: dict[str, tuple[int, int]] = {}
        for value in args.state:
            fields = value.split(":")
            if len(fields) != 3 or not fields[0]:
                raise ValueError(
                    f"invalid fragment state {value!r}; expected ID:CHARGE:MULTIPLICITY"
                )
            identifier, charge, multiplicity = fields
            if identifier in states:
                raise ValueError(f"duplicate fragment state: {identifier}")
            try:
                states[identifier] = (int(charge), int(multiplicity))
            except ValueError as exc:
                raise ValueError(f"invalid fragment state integers: {value!r}") from exc
        definition = write_fragment_electronic_states(args.xyzin, states)
        print(
            "Updated MATRIX fragment electronic states: "
            f"{args.xyzin} (fragments={len(definition.fragments)})"
        )
        return 0
    if args.command == "fragments" and args.fragments_command == "centers":
        from matrix_fragments import write_interaction_center_section

        definition = write_interaction_center_section(args.xyzin)
        print(
            "Built MATRIX interaction centers: "
            f"{args.xyzin} (centers={len(definition.centers)}, "
            f"interactions={len(definition.interactions)})"
        )
        return 0
    if args.command == "fragments" and args.fragments_command == "assemble-overlap":
        from matrix_fragments import assemble_overlapping_fragments, write_overlap_assembly
        from matrix_link import resolve_lcb25_geometry

        fragment_paths = list(args.fragment or ())
        fragment_paths.extend(
            resolve_lcb25_geometry(
                args.lcb25_root,
                identifier,
                dataset=args.lcb25_dataset,
            )
            for identifier in (args.lcb25_fragment or ())
        )

        result = assemble_overlapping_fragments(
            args.smiles,
            fragment_paths,
            max_fragment_atoms=args.max_fragment_atoms,
            min_overlap_atoms=args.min_overlap_atoms,
            relax=not args.no_relax,
            beam_width=args.beam_width,
            pose_max_iterations=args.pose_max_iterations,
            pose_tolerance_angstrom=args.pose_tolerance,
            max_overlap_rmsd_angstrom=args.max_overlap_rmsd,
            strict_quality=args.strict_quality,
            workers=args.workers,
            extract_common_subgraphs=args.extract_common_subgraphs,
        )
        output, manifest = write_overlap_assembly(
            result,
            args.output,
            manifest_path=args.manifest,
            embed_assembly_section=args.embed_assembly_section,
        )
        print(
            "Built overlap-constrained geometry: "
            f"{output} (atoms={len(result.atoms)}, "
            f"heavy_coverage={result.covered_heavy_atoms}/{result.target_heavy_atoms}, "
            f"steps={len(result.steps)}, max_fragment_atoms={result.max_fragment_atoms}, "
            f"max_overlap_rmsd={result.max_overlap_rmsd_angstrom:.6f}, "
            f"quality_warnings={len(result.quality_warnings)})"
        )
        print(f"Wrote assembly manifest: {manifest}")
        return 0
    return UNHANDLED

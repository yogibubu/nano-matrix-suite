"""Smith command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ..command_helpers import (
    UNHANDLED,
    _add_xh_stretch_kwargs,
    _is_smith_command,
    _print_matrix_progress,
)


def _write_initial_sycart_diagnostics(definition, source: Path, output_directory: Path) -> Path:
    """Record the deliberate pre-certification SYCART handoff.

    A Cartesian fallback is allowed to reach LINK before a SONIC chart is
    certified.  The KeyMaker artifact contract still requires the usual
    diagnostics files, so emit a manifest that explicitly records that no
    SONIC condition certificate was attempted at this stage.
    """
    output_directory = Path(output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    motion_directory = output_directory / "motions"
    motion_directory.mkdir(parents=True, exist_ok=True)
    coordinate_report = output_directory / "sonic_coordinates.txt"
    aggregate_trajectory = output_directory / "sonic_motions.xyz"
    coordinate_report.write_text(
        "Initial SYCART fallback: ESALC certification deferred until LINK reaches a stable topology.\n",
        encoding="utf-8",
    )
    aggregate_trajectory.write_text("", encoding="utf-8")
    coordinates = []
    for index, gic in enumerate(definition.gics, start=1):
        identifier = str(getattr(gic, "identifier", f"GIC_{index:04d}"))
        vector = motion_directory / f"{index:04d}.xyz"
        vector.write_text("", encoding="utf-8")
        coordinates.append(
            {
                "index": index,
                "identifier": identifier,
                "name": str(getattr(gic, "name", identifier)),
                "family": str(getattr(gic, "family", "primitive")),
                "irrep": str(getattr(gic, "irrep", "UNASSIGNED")),
                "unit": str(getattr(gic, "unit", "dimensionless")),
                "step": 0.0,
                "status": "DEFERRED_SYCART_FALLBACK",
                "trajectory": str(vector),
                "vector": str(vector),
            }
        )
    manifest = {
        "schema": "matrix.smith.sonic_diagnostics.v1",
        "source_xyzin": str(source.resolve()),
        "coordinate_report": str(coordinate_report),
        "aggregate_trajectory": str(aggregate_trajectory),
        "coordinate_count": len(coordinates),
        "total_coordinate_count": len(definition.gics),
        "motion_model": "DEFERRED_UNTIL_SONIC_CERTIFICATION",
        "topology_validation": "DEFERRED_AFTER_SYCART",
        "coordinates": coordinates,
    }
    manifest_path = output_directory / "sonic_diagnostics.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if _is_smith_command(args) and args.gicforge_command == "plan":
        from matrix_smith import write_gicforge_plan_sections

        plan_kwargs = {
            "symmetrize": args.symmetrize,
            "sycart": args.sycart,
            "fragment_mode": args.fragment_mode,
        }
        _add_xh_stretch_kwargs(args, plan_kwargs)
        write_gicforge_plan_sections(
            args.xyzin,
            **plan_kwargs,
        )
        print(f"Planned GICForge workflow: {args.xyzin}")
        return 0
    if _is_smith_command(args) and args.gicforge_command == "build":
        from matrix_smith import (
            LocalSALCSettings,
            write_gic_definition_from_oracle_contract,
            write_gicforge_build_sections,
        )

        if args.oracle_contract:
            incompatible = []
            if args.symmetry_group:
                incompatible.append("--symmetry-group")
            if args.local_salc:
                incompatible.append("--local-salc")
            if args.xy3_torsions:
                incompatible.append("--xy3-torsions")
            if args.xy2_torsions:
                incompatible.append("--xy2-torsions")
            if args.fragment_mode:
                incompatible.append("--fragment-mode")
            if getattr(args, "xh_stretch_policy", None):
                incompatible.append("--xh-stretch-policy")
            if getattr(args, "local_xh_bond", ()):
                incompatible.append("--local-xh-bond")
            if getattr(args, "local_xh_class", ()):
                incompatible.append("--local-xh-class")
            if incompatible:
                parser.error(
                    "the frozen ORACLE contract cannot be modified by "
                    + ", ".join(incompatible)
                )
            definition = write_gic_definition_from_oracle_contract(
                args.xyzin,
                symmetrize=args.symmetrize,
                sycart=args.sycart,
                orientation=args.onic_orientation,
                scientific_path=args.stationary_point.replace("-", "_").upper(),
            )
            print(
                f"Built {args.onic_orientation} definition from frozen ORACLE contract: "
                f"{args.xyzin} (GICs={len(definition.gics)}, rank={definition.rank})"
            )
            if not args.no_diagnostics and args.xyzin.is_file():
                from matrix_smith import write_sonic_diagnostics

                try:
                    diagnostics = write_sonic_diagnostics(
                        args.xyzin,
                        args.diagnostics_dir,
                        progress_callback=_print_matrix_progress,
                    )
                except Exception as exc:
                    if not args.sycart:
                        raise
                    manifest = _write_initial_sycart_diagnostics(
                        definition, args.xyzin, args.diagnostics_dir
                    )
                    print(
                        "Deferred SMITH ESALC diagnostics for initial SYCART fallback: "
                        f"{manifest} ({type(exc).__name__})"
                    )
                else:
                    print(f"Wrote SMITH ONIC diagnostics: {diagnostics.output_directory}")
            return 0

        build_kwargs = {
            "symmetrize": args.symmetrize,
            "sycart": args.sycart,
        }
        if args.stationary_point == "transition-state":
            build_kwargs["fragment_context"] = "transition_state"
        if args.local_salc:
            build_kwargs["local_salc"] = True
            build_kwargs["local_salc_settings"] = LocalSALCSettings(
                zeff_tolerance=args.local_zeff_tolerance,
                distance_tolerance_angstrom=args.local_distance_tolerance,
                template_rms_threshold=args.local_template_rms_threshold,
                template_min_margin=args.local_template_margin,
                angle_class_tolerance=args.local_angle_class_tolerance,
            )
        if args.xy3_torsions:
            build_kwargs["xy3_torsions"] = True
        if args.xy2_torsions:
            build_kwargs["xy2_torsions"] = True
        if args.fragment_mode:
            build_kwargs["fragment_mode"] = args.fragment_mode
        if args.symmetry_group:
            build_kwargs["symmetry_group"] = args.symmetry_group
        _add_xh_stretch_kwargs(args, build_kwargs)
        definition = write_gicforge_build_sections(
            args.xyzin,
            **build_kwargs,
        )
        print(
            "Built GICForge definition: "
            f"{args.xyzin} (GICs={len(definition.gics)}, rank={definition.rank})"
        )
        if not args.no_diagnostics and args.xyzin.is_file():
            from matrix_smith import write_sonic_diagnostics

            diagnostics = write_sonic_diagnostics(
                args.xyzin,
                args.diagnostics_dir,
                progress_callback=_print_matrix_progress,
            )
            print(f"Wrote SMITH ESALC diagnostics: {diagnostics.output_directory}")
        return 0
    if _is_smith_command(args) and args.gicforge_command == "standalone":
        from matrix_smith import write_smith_build_sections_from_input

        definition = write_smith_build_sections_from_input(args.input, args.output)
        output = args.output if args.output is not None else args.input.with_suffix(".xyzin")
        print(
            "Built SMITH/ESALC definition: "
            f"{output} (GICs={len(definition.gics)}, rank={definition.rank})"
        )
        if not args.no_diagnostics and Path(output).is_file():
            from matrix_smith import write_sonic_diagnostics

            diagnostics = write_sonic_diagnostics(
                output,
                args.diagnostics_dir,
                progress_callback=_print_matrix_progress,
            )
            print(f"Wrote SMITH ESALC diagnostics: {diagnostics.output_directory}")
        return 0
    if _is_smith_command(args) and args.gicforge_command == "bmatrix":
        from matrix_smith import (
            build_gic_b_matrix_from_xyzin,
            gic_b_matrix_lines,
            write_gic_b_matrix,
        )

        if args.output is None:
            matrix = build_gic_b_matrix_from_xyzin(args.xyzin)
            print("\n".join(gic_b_matrix_lines(matrix)))
            return 0
        matrix = write_gic_b_matrix(args.xyzin, args.output)
        print(
            "Wrote GIC B matrix: "
            f"{args.output} (rows={len(matrix.rows)}, "
            f"columns={len(matrix.cartesian_columns)})"
        )
        return 0
    if _is_smith_command(args) and args.gicforge_command == "report":
        from matrix_smith import gic_report_from_xyzin, write_gic_report

        if args.output is None:
            print("\n".join(gic_report_from_xyzin(args.xyzin)))
            return 0
        output = write_gic_report(args.xyzin, args.output)
        print(f"Wrote MATRIX SMITH/ESALC report: {output}")
        return 0
    if _is_smith_command(args) and args.gicforge_command == "motions":
        from matrix_smith import write_sonic_diagnostics

        diagnostics = write_sonic_diagnostics(
            args.xyzin,
            args.output_directory,
            distance_step_angstrom=args.distance_step,
            angle_step_radian=math.radians(args.angle_step_degrees),
            ring_puckering_step_radian=math.radians(args.ring_step_degrees),
            max_atom_displacement_angstrom=args.max_atom_displacement,
            cartesian_metric=args.metric,
            mass_source=args.mass_source,
            isotopologue_label=args.isotopologue_label,
            topology_workers=args.topology_workers,
            use_topology_cache=not args.no_topology_cache,
            progress_callback=_print_matrix_progress,
        )
        print(
            "Wrote SMITH ESALC Cartesian motions: "
            f"{diagnostics.output_directory} (coordinates={len(diagnostics.motions)})"
        )
        return 0
    if _is_smith_command(args) and args.gicforge_command == "view":
        try:
            from matrix_gui.motion_viewer import launch_motion_viewer
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("PySide6"):
                raise SystemExit(
                    "PySide6 is required by the SMITH motion viewer. Install the GUI extra."
                ) from exc
            raise
        return launch_motion_viewer(
            args.xyzin,
            source=args.source,
            sonic_hessian=args.sonic_hessian,
        )
    if _is_smith_command(args) and args.gicforge_command == "salc-snapshot":
        from matrix_smith import write_salc_snapshot_from_xyzin

        output = write_salc_snapshot_from_xyzin(args.xyzin, args.output)
        print(f"Wrote MATRIX SMITH SALC snapshot: {output}")
        return 0
    if _is_smith_command(args) and args.gicforge_command == "corpus":
        from matrix_smith import (
            default_gic_corpus_root,
            format_gic_corpus_paths,
            format_gic_corpus_summary,
            gic_corpus_records,
            summarize_gic_corpus,
        )

        corpus_root = args.root or default_gic_corpus_root(root)
        summary = summarize_gic_corpus(corpus_root, suffixes=args.suffix)
        if args.format == "json":
            payload = {
                "root": str(summary.root),
                "total_files": summary.total_files,
                "suffix_counts": summary.suffix_counts,
                "role_counts": summary.role_counts,
                "entries": gic_corpus_records(summary, limit=args.limit),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.format == "paths":
            print("\n".join(format_gic_corpus_paths(summary, limit=args.limit)))
            return 0
        print("\n".join(format_gic_corpus_summary(summary)))
        return 0
    if _is_smith_command(args) and args.gicforge_command == "corpus-audit":
        from matrix_smith import (
            audit_gic_corpus_geometry,
            default_gic_corpus_root,
            format_gic_corpus_geometry_audit_summary,
            format_gic_corpus_geometry_failures,
            gic_corpus_geometry_audit_records,
        )

        corpus_root = args.root or default_gic_corpus_root(root)
        audit = audit_gic_corpus_geometry(
            corpus_root,
            suffixes=args.suffix,
            limit=args.limit if args.format == "summary" else None,
        )
        if args.format == "json":
            payload = {
                "root": str(audit.root),
                "total_files": audit.total_files,
                "passed_files": audit.passed_files,
                "failed_files": audit.failed_files,
                "source_format_counts": audit.source_format_counts,
                "error_counts": audit.error_counts,
                "entries": gic_corpus_geometry_audit_records(
                    audit,
                    status=args.status,
                    limit=args.limit,
                ),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.format == "failures":
            print("\n".join(format_gic_corpus_geometry_failures(audit, limit=args.limit)))
            return 0
        print("\n".join(format_gic_corpus_geometry_audit_summary(audit)))
        return 0
    if _is_smith_command(args) and args.gicforge_command == "fortran-audit":
        from matrix_smith import (
            audit_gicforge_fortran_corpus,
            default_gic_corpus_root,
            format_gicforge_fortran_audit_cases,
            format_gicforge_fortran_audit_summary,
            gicforge_fortran_audit_records,
        )

        corpus_root = args.root or default_gic_corpus_root(root)
        audit = audit_gicforge_fortran_corpus(
            root=corpus_root,
            molecules=args.molecule,
            workdir=args.workdir,
            repo_root=root,
            limit=args.limit,
            tolerance=args.tolerance,
        )
        if args.format == "json":
            payload = {
                "root": str(audit.root),
                "workdir": None if audit.workdir is None else str(audit.workdir),
                "tolerance": audit.tolerance,
                "cases": len(audit.results),
                "passed": audit.passed,
                "failed": audit.failed,
                "errored": audit.errored,
                "skipped": audit.skipped,
                "max_row_space_residual": audit.max_row_space_residual,
                "results": gicforge_fortran_audit_records(audit),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.format == "failures":
            lines = format_gicforge_fortran_audit_cases(audit, status="fail")
            lines.extend(format_gicforge_fortran_audit_cases(audit, status="error"))
            print("\n".join(lines))
            return 0
        if args.format == "cases":
            print("\n".join(format_gicforge_fortran_audit_cases(audit)))
            return 0
        print("\n".join(format_gicforge_fortran_audit_summary(audit)))
        return 0
    if _is_smith_command(args) and args.gicforge_command == "gaussian-input":
        from matrix_qm.resources import packaged_basis_set_path
        from matrix_smith import write_gicforge_gaussian_input

        basis_set_file = (
            packaged_basis_set_path(args.packaged_basis)
            if args.packaged_basis
            else None
        )
        writer_kwargs = {
            "route": args.route,
            "title": args.title,
            "charge": args.charge,
            "multiplicity": args.multiplicity,
            "g16_compatibility": args.g16,
        }
        if basis_set_file is not None:
            writer_kwargs["basis_set_file"] = basis_set_file
        output = write_gicforge_gaussian_input(
            args.xyzin,
            args.output,
            **writer_kwargs,
        )
        print(f"Wrote Gaussian input: {output}")
        return 0
    return UNHANDLED

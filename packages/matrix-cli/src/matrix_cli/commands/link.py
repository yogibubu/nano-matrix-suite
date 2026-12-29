"""LINK command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
from dataclasses import replace
from importlib.util import find_spec
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..command_helpers import (
    UNHANDLED,
    _link_scan_direction,
)


# LINK campaigns commonly execute paired routes on the same immutable XY ZIN
# chart.  Keep the validated coordinate model alive when the CLI is reused
# in-process; the key includes file identity and all chart-selection inputs so
# a changed chart can never reuse stale coordinates.
_COORDINATE_MODEL_CACHE: dict[tuple[object, ...], object] = {}

def _select_geometry_correction_model(args: argparse.Namespace) -> Path | None:
    explicit = args.geometry_correction_model
    if explicit is None and not args.geometry_correction:
        return None
    if args.stationary_point != "minimum" or args.backend != "matrix-gfn2" or args.alpb_solvent is not None:
        raise ValueError("geometry correction requires a gas-phase MATRIX-GFN2 minimum")
    neo = find_spec("matrix_neo")
    if neo is None or neo.origin is None:
        raise ModuleNotFoundError(
            "Geometry correction requires matrix-neo, included with the MATRIX suite."
        )
    model = explicit if explicit is not None else Path(neo.origin).parent / "models"
    if not (model / "manifest.json").is_file():
        raise FileNotFoundError(model / "manifest.json")
    return model


def _prepare_sonic_input_if_needed(args: argparse.Namespace) -> Path:
    """Materialize the ORACLE/SMITH contract for a bare XYZ SONIC input.

    LINK historically expected callers to run ``link preprocess`` and
    ``smith build`` manually.  That made a perfectly valid raw XYZ fail with
    ``missing #TOPOLOGY`` or ``missing #GIC`` before the backend was ever
    called.  Keep the user file immutable and prepare a run-local enriched
    copy instead.
    """

    if str(args.coordinate_kind).strip().lower().replace("-", "_") not in {
        "sonic",
        "sycart",
        "simple_redundant",
        "simple_delocalized",
        "hessian_modes",
    }:
        return Path(args.xyzin)
    from matrix_core import read_sectioned_lines, section_content

    source = Path(args.xyzin).expanduser().resolve()
    sections = read_sectioned_lines(source)
    needs_topology = not section_content(sections, "TOPOLOGY")
    needs_gic = not section_content(sections, "GIC")
    if not needs_topology and not needs_gic:
        return source

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    prepared = run_dir / "link_prepared.xyzin"
    if needs_topology:
        from matrix_chem import SymmetryThresholds, preprocess_to_enriched_xyz

        preprocess_to_enriched_xyz(
            source,
            prepared,
            source_kind="auto",
            symmetry_thresholds=SymmetryThresholds(),
        )
        # Event geometries can contain disconnected atoms/fragments.  Make
        # the singleton-fragment contract explicit before SMITH validation.
        from matrix_fragments import write_fragment_build_section
        write_fragment_build_section(prepared)
        from matrix_chem import write_validation_section

        write_validation_section(prepared)
    else:
        shutil.copyfile(source, prepared)

    if str(getattr(args, "stationary_point", "minimum")) == "transition-state":
        # TS SONIC charts require ORACLE's explicit single-geometry TS
        # contract; regenerate it after importing the geometry.
        ts_prepared = prepared.with_name("link_prepared_ts.xyzin")
        completed = subprocess.run(
            [
                "matrix", "oracle", "analyze", str(prepared),
                "--source-kind", "enriched_xyz", "--stationary-point",
                "transition-state", "--freeze-onic-contract", "-o", str(ts_prepared),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "ORACLE TS perception failed: " + (completed.stdout + completed.stderr)
            )
        prepared = ts_prepared

    if needs_gic:
        from matrix_smith import write_gicforge_build_sections

        build_kwargs = {"symmetry_group": getattr(args, "symmetry_group", None)}
        if str(getattr(args, "stationary_point", "minimum")) == "transition-state":
            build_kwargs["fragment_context"] = "transition_state"
        write_gicforge_build_sections(prepared, **build_kwargs)
    print(f"Prepared ORACLE/SMITH SONIC input: {prepared}")
    return prepared


def _allow_cartesian_matrix_gfn2_preoptimization(
    coordinate_kind: str,
    backend: object | None,
) -> bool:
    """Allow only the documented topology-agnostic MATRIX-GFN2 seed route."""

    return bool(
        str(coordinate_kind).strip().lower().replace("-", "_") == "cartesian"
        and backend is not None
        and str(getattr(backend, "name", "")).strip().lower().replace("-", "_")
        == "matrix_gfn2"
    )


def _backend_launcher(args: argparse.Namespace) -> dict[str, object] | None:
    text = str(getattr(args, "backend_launcher_json", "")).strip()
    if not text:
        return None
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("--backend-launcher-json must encode an object")
    return payload


def _cached_coordinate_model(
    xyzin: Path,
    *,
    kind: str,
    coordinates: tuple[str, ...],
    allow_endpoint_connectivity_candidate: bool,
    task_regime: str | None,
    symmetry_group: str | None = None,
    matrix_free: bool = False,
    pair_error_tolerance: float | None = None,
    coordinate_model_from_xyzin,
):
    resolved = Path(xyzin).expanduser().resolve()
    stat = resolved.stat()
    key = (
        str(resolved),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        kind,
        coordinates,
        bool(allow_endpoint_connectivity_candidate),
        task_regime,
        symmetry_group,
        bool(matrix_free),
        pair_error_tolerance,
    )
    cached = _COORDINATE_MODEL_CACHE.get(key)
    if cached is None:
        cached = coordinate_model_from_xyzin(
            resolved,
            kind=kind,
            coordinates=coordinates,
            allow_endpoint_connectivity_candidate=allow_endpoint_connectivity_candidate,
            task_regime=task_regime,
            symmetry_group=symmetry_group,
            matrix_free=matrix_free,
            **(
                {"pair_error_tolerance": pair_error_tolerance}
                if pair_error_tolerance is not None
                else {}
            ),
        )
        _COORDINATE_MODEL_CACHE[key] = cached
    return cached


def _irc_requested(args: argparse.Namespace) -> bool:
    return not args.skip_irc and bool(
        args.verify_irc or args.irc_target_geometry or args.irc_continuation_report
    )


def _irc_target_geometries(args) -> tuple[np.ndarray, ...]:
    from matrix_chem import read_xyz

    paths = tuple(args.irc_target_geometry)
    if paths and len(paths) != 2:
        raise ValueError("--irc-target-geometry must be omitted or repeated exactly twice")
    source_atoms = read_xyz(args.xyzin).atoms
    targets = tuple(read_xyz(path) for path in paths)
    if any(target.atoms != source_atoms for target in targets):
        raise ValueError("IRC target atom ordering differs from the optimization input")
    return tuple(np.asarray(target.coordinates_angstrom, dtype=float) for target in targets)


def _aligned_initial_cartesian_derivatives(args, target_xyzin):
    """Read and rigidly align the declared initial derivatives to one TS input."""

    from matrix_chem import read_xyzin_geometry
    from matrix_link import hessian_input_from_engine_hessian, read_cartesian_gradient
    from matrix_link.optimizer import kabsch_rotation, rotate_cartesian_derivatives

    geometry = read_xyzin_geometry(target_xyzin)
    coordinates = np.asarray(geometry.coordinates_angstrom, dtype=float)
    imported = hessian_input_from_engine_hessian(
        args.initial_hessian_engine,
        args.initial_hessian_file,
        grd=args.initial_hessian_cfour_grd,
        output=args.initial_hessian_cfour_output,
    )
    source_coordinates = (
        np.asarray(imported.cartesian_coordinates_bohr, dtype=float) * 0.529177210903
    )
    from matrix_chem.topology.elements import atomic_number

    target_atomic_numbers = np.asarray(
        [atomic_number(symbol) for symbol in geometry.atoms], dtype=int
    )
    if not np.array_equal(target_atomic_numbers, imported.atomic_numbers):
        raise ValueError("initial Hessian atom ordering differs from the TS input")
    rotation = kabsch_rotation(source_coordinates, coordinates)
    source_gradient = (
        np.zeros(coordinates.size, dtype=float)
        if args.initial_hessian_gradient_file is None
        else read_cartesian_gradient(args.initial_hessian_gradient_file)
    )
    aligned_gradient, aligned_hessian = rotate_cartesian_derivatives(
        source_gradient,
        rotation,
        np.asarray(imported.cartesian_hessian, dtype=float),
    )
    assert aligned_hessian is not None
    return (
        geometry,
        coordinates,
        aligned_hessian,
        None if args.initial_hessian_gradient_file is None else aligned_gradient,
        source_coordinates,
        np.asarray(imported.cartesian_hessian, dtype=float),
        None if args.initial_hessian_gradient_file is None else source_gradient,
    )


def _verified_transition_state_hessian_source(
    settings,
    initial_hessian,
    initial_hessian_source: str,
    qm_artifact,
) -> str:
    if settings.stationary_point != "transition_state" or initial_hessian is None:
        return initial_hessian_source
    if qm_artifact is None:
        index = int(
            np.count_nonzero(np.linalg.eigvalsh(initial_hessian) < -settings.min_hessian_eigenvalue)
        )
    else:
        from matrix_link import cartesian_vibrational_hessian_index_from_engine

        engine, path, grd, output = qm_artifact
        index = cartesian_vibrational_hessian_index_from_engine(
            engine, path, grd=grd, output=output
        )
    return initial_hessian_source + f" + initial-vibrational-index-observed-{index}"


def _initial_symmetry_breaking_mode_displacement(args):
    mode_number = args.initial_hessian_symmetry_breaking_mode
    if mode_number is None:
        if args.allow_symmetry_lowering and not (
            getattr(args, "minimum_recovery", False)
            or getattr(args, "transition_state_branching", False)
        ):
            raise ValueError(
                "--allow-symmetry-lowering requires --initial-hessian-symmetry-breaking-mode"
            )
        return None
    if not args.allow_symmetry_lowering:
        raise PermissionError(
            "--initial-hessian-symmetry-breaking-mode requires explicit --allow-symmetry-lowering"
        )
    if args.stationary_point != "transition-state":
        raise ValueError("symmetry-breaking mode transport requires a transition-state search")
    if args.initial_hessian_file is None or not args.initial_hessian_engine:
        raise ValueError(
            "symmetry-breaking mode transport requires --initial-hessian-engine and "
            "--initial-hessian-file"
        )
    if args.initial_hessian_kind != "qm":
        raise ValueError("symmetry-breaking mode transport requires an exact QM Hessian")

    from matrix_link import InitialSymmetryBreakingModeDisplacement
    from matrix_qm.hessians import hessian_input_from_engine
    from matrix_qm.normal_modes import cartesian_normal_modes_from_hessian

    data = hessian_input_from_engine(
        args.initial_hessian_engine,
        args.initial_hessian_file,
        grd=args.initial_hessian_cfour_grd,
        output=args.initial_hessian_cfour_output,
    )
    modes = cartesian_normal_modes_from_hessian(
        data.cartesian_hessian,
        data.masses_amu,
        data.cartesian_coordinates_bohr,
        source=f"{args.initial_hessian_engine} exact Hessian",
    )
    index = int(mode_number) - 1
    if index < 0 or index >= len(modes.frequencies_cm):
        raise ValueError("symmetry-breaking mode number is outside the vibrational spectrum")
    if float(modes.frequencies_cm[index]) >= -1.0e-6:
        raise ValueError("the requested symmetry-breaking mode is not imaginary")

    return InitialSymmetryBreakingModeDisplacement(
        source_coordinates_angstrom=np.asarray(data.cartesian_coordinates_bohr, dtype=float)
        * 0.52917721092,
        source_cartesian_mode=np.asarray(modes.cartesian_directions[index], dtype=float).reshape(
            -1
        ),
        source_mode_index=index + 1,
        allow_symmetry_lowering=True,
    )


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "link" and args.link_command == "scan-continuation":
        from matrix_link.scan_restart import prepare_relaxed_scan_continuation
        result = prepare_relaxed_scan_continuation(json.loads(args.request.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        return 0
    if args.command == "link" and args.link_command == "bdpcs3":
        from matrix_chem.geometry_io import read_xyz_atoms_coords, write_xyz
        from matrix_link.bdpcs3 import refine_bdpcs3_hbf1

        if args.xyz.resolve() == args.out.resolve():
            parser.error("LINK BDPCS3 requires a separate output XYZ")
        try:
            atoms, coordinates, comment = read_xyz_atoms_coords(args.xyz)
            result = refine_bdpcs3_hbf1(atoms, coordinates)
            write_xyz(
                args.out,
                atoms,
                result.coordinates_angstrom,
                comment=f"{comment} | LINK HBF1 / weighted IS1" if comment else "LINK HBF1 / weighted IS1",
                precision=12,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps({
            "output_xyz": str(args.out),
            "iterations": result.iterations,
            "covalent_bond_count": result.covalent_bond_count,
            "hydrogen_bond_count": result.hydrogen_bond_count,
            "distance_rms_residual_angstrom": result.distance_rms_residual_angstrom,
            "max_distance_residual_angstrom": result.max_distance_residual_angstrom,
        }, indent=2))
        return 0

    if args.command == "link" and args.link_command == "initialization-run":
        from matrix_link import (
            initialization_request_from_dict,
            run_initialization_workflow,
        )

        payload = json.loads(args.request.read_text(encoding="utf-8"))
        request = initialization_request_from_dict(payload)
        result = run_initialization_workflow(
            args.xyzin,
            run_dir=args.run_dir,
            request=request,
            optimized_xyzin=args.optimized_xyzin,
        )
        print(f"converged: {int(result.converged)}")
        print(f"initial_xyzin: {result.initial_xyzin}")
        print(f"final_xyzin: {result.final_xyzin}")
        print(f"manifest: {result.manifest_path}")
        for stage in result.stages:
            steps = 0 if stage.optimizer_result is None else len(stage.optimizer_result.iterations)
            print(
                f"stage: {stage.index} provider={stage.provider} "
                f"action={stage.action} steps={steps}"
            )
        return 0 if result.converged else 2
    if args.command == "link" and args.link_command == "scan-prepare":
        from matrix_link import (
            PESExplorationPolicy,
            prepare_coordinate_scan,
            symmetric_displacements,
            write_scan_manifest,
        )

        policy = PESExplorationPolicy(retained_group=args.retained_group)
        direction = _link_scan_direction(
            args.xyzin,
            args.coordinate_kind,
            args.coordinate,
            retained_group=policy.retained_group,
        )
        displacements = (
            tuple(float(value) for value in args.displacement)
            if args.displacement
            else symmetric_displacements(args.step, args.points_each_side)
        )
        points = prepare_coordinate_scan(
            args.xyzin,
            direction,
            displacements,
            run_dir=args.run_dir,
            exploration_policy=policy,
        )
        manifest = write_scan_manifest(
            args.run_dir / "link_scan_manifest.json",
            xyzin_path=args.xyzin,
            direction=direction,
            points=points,
            engine_command=args.engine_command,
            external_protocol=args.external_protocol,
            exploration_policy=policy,
        )
        print(f"scan points: {len(points)}")
        print(f"manifest: {manifest}")
        print(f"coordinate: {direction.kind} {direction.label}")
        print(f"retained_group: {policy.retained_group}")
        return 0
    if args.command == "link" and args.link_command == "scan-run":
        from matrix_link import (
            PESExplorationPolicy,
            QMScanBackend,
            finite_difference_derivatives,
            prepare_coordinate_scan,
            run_external_scan_points,
            run_qm_scan_points,
            symmetric_displacements,
            write_finite_difference_derivatives,
            write_point_results_jsonl,
            write_scan_manifest,
        )

        if not args.backend and not args.engine_command.strip():
            raise ValueError("link scan-run needs --backend or --engine-command")
        policy = PESExplorationPolicy(retained_group=args.retained_group)
        direction = _link_scan_direction(
            args.xyzin,
            args.coordinate_kind,
            args.coordinate,
            retained_group=policy.retained_group,
        )
        points = prepare_coordinate_scan(
            args.xyzin,
            direction,
            symmetric_displacements(args.step, args.points_each_side),
            run_dir=args.run_dir,
            exploration_policy=policy,
        )
        if args.backend:
            results = run_qm_scan_points(
                args.xyzin,
                points,
                QMScanBackend(
                    name=args.backend,
                    route=args.route,
                    method=args.method,
                    basis=args.basis,
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    electronic_state=args.electronic_state,
                    excited_states=args.excited_states,
                    state_spin=args.state_spin,
                    freeze_core=args.freeze_core,
                    executable=args.executable,
                    launcher=_backend_launcher(args),
                    basis_file=args.basis_file,
                    force_field=args.force_field,
                    zaff_library=args.zaff_library,
                    timeout=args.timeout,
                    extra_args=tuple(args.extra_arg),
                    gradient_mode=args.gradient_mode,
                    numerical_gradient_step_bohr=args.numerical_gradient_step_bohr,
                    numerical_gradient_stencil=args.numerical_gradient_stencil,
                    processors=args.backend_workers,
                    memory_gb=args.backend_memory_gb,
                    finite_difference_energy_scf_tight=(args.gradient_mode == "energy"),
                ),
                run_dir=args.run_dir,
                exploration_policy=policy,
                reuse_center_state=args.reuse_center_state,
            )
            engine_command = f"matrix-qm-backend:{args.backend}"
        else:
            results = run_external_scan_points(
                points,
                engine_command=args.engine_command,
                timeout=args.timeout,
            )
            engine_command = args.engine_command
        log_path = write_point_results_jsonl(args.run_dir / "link_point_results.jsonl", results)
        manifest = write_scan_manifest(
            args.run_dir / "link_scan_manifest.json",
            xyzin_path=args.xyzin,
            direction=direction,
            points=points,
            engine_command=engine_command,
            exploration_policy=policy,
        )
        completed = tuple(result for result in results if result.status == "completed")
        print(f"scan points: {len(points)}")
        print(f"completed: {len(completed)}")
        print(f"results: {log_path}")
        print(f"manifest: {manifest}")
        print(f"retained_group: {policy.retained_group}")
        if len(completed) >= 2:
            derivatives = finite_difference_derivatives(
                completed,
                coordinate_label=direction.label,
                max_order=min(4, len(completed) - 1),
            )
            derivatives_path = write_finite_difference_derivatives(
                args.run_dir / "link_finite_difference_derivatives.json",
                derivatives,
            )
            print(f"derivatives: {derivatives_path}")
            if derivatives.energy_derivatives_hartree:
                print(
                    "energy derivatives hartree: "
                    + " ".join(f"{value:.12g}" for value in derivatives.energy_derivatives_hartree)
                )
        return 0
    if args.command == "link" and args.link_command == "hessian-run":
        from matrix_link import QMScanBackend, acquire_modal_hessian, acquire_sonic_hessian

        backend = QMScanBackend(
            name=args.backend,
            route=args.route,
            method=args.method,
            basis=args.basis,
            basis_file=args.basis_file,
            charge=args.charge,
            multiplicity=args.multiplicity,
            executable=args.executable,
            launcher=_backend_launcher(args),
            timeout=args.timeout,
            force_field=args.force_field,
            zaff_library=args.zaff_library,
            extra_args=tuple(args.extra_arg),
            processors=args.backend_workers,
            memory_gb=args.backend_memory_gb,
            electronic_state=args.electronic_state,
            excited_states=args.excited_states,
            state_spin=args.state_spin,
            freeze_core=args.freeze_core,
            # Energy-only SONIC Hessians must not request a backend Cartesian
            # gradient.  This is essential for TD-DFT/double-hybrid L1, where
            # LINK differentiates energies and APOC follows the state manifold.
            gradient_mode=(
                "analytic" if args.property_source == "cartesian-gradient" else "energy"
            ),
            finite_difference_energy_scf_tight=(args.property_source == "energy"),
            gaussian_native_checkpoint_restart=(
                args.property_source == "energy"
                and args.backend in {"gaussian", "g16", "gdv"}
            ),
        )
        if args.displacement_basis == "sycart":
            if args.backend != "matrix-gfn2":
                raise ValueError("--displacement-basis sycart is reserved for matrix-gfn2")
            from matrix_chem import atomic_mass, read_xyzin_geometry
            from matrix_chem.topology.elements import atomic_number
            from matrix_gfn2 import (
                BOHR_TO_ANGSTROM,
                GFN2Calculator,
                harmonic_analysis,
                sycart_hessian_plan_to_dict,
                sycart_hessian_to_sonic,
                write_sycart_hessian_plan,
            )
            from matrix_link import parallel_sycart_hessian
            from matrix_smith import (
                GICForgeContractError,
                build_gic_b_matrix,
                build_sycart_definition_from_xyzin,
                read_gic_definition_from_xyzin,
                read_sycart_definition_from_xyzin,
            )
            from matrix_core import load_keymaker_protocol_library

            protocol = load_keymaker_protocol_library().resolve_action(
                "prediction_assignment",
                "link.parallel_sycart_hessian",
                options={"backend": args.backend},
            )

            geometry = read_xyzin_geometry(args.xyzin)
            parity = tuple(int(value) for value in getattr(args, "sycart_sign_symmetric", ()))
            try:
                sycart_definition = read_sycart_definition_from_xyzin(args.xyzin)
            except GICForgeContractError:
                # Still symmetry-adapted: reconstruct only from the immutable
                # ORACLE molecular-symmetry contract, never from a TR-only nullspace.
                sycart_definition = build_sycart_definition_from_xyzin(args.xyzin)
            calculator = GFN2Calculator(
                geometry.atoms,
                charge=args.charge,
                multiplicity=args.multiplicity,
                maximum_scf_iterations=500,
            )
            result = parallel_sycart_hessian(
                calculator,
                geometry.atoms,
                geometry.coordinates_angstrom,
                basis_cartesian_from_sycart=np.asarray(
                    sycart_definition.vectors, dtype=float
                ).T,
                irreps=tuple(sycart_definition.irreps),
                sign_symmetric=parity,
                step_bohr=args.sycart_step_bohr,
                workers=args.parallel_workers,
            )
            plan = result.plan
            plan_path = write_sycart_hessian_plan(args.run_dir / "sycart-hessian-plan.json", plan)
            cartesian = plan.basis @ result.hessian_hartree_per_coordinate2 @ plan.basis.T
            masses = np.asarray(
                [atomic_mass(int(atomic_number(atom) or 0)) for atom in geometry.atoms],
                dtype=float,
            )
            harmonic = harmonic_analysis(
                cartesian,
                geometry.coordinates_angstrom,
                masses,
            )
            definition = read_gic_definition_from_xyzin(args.xyzin)
            sonic_b = build_gic_b_matrix(
                definition,
                coordinates_angstrom=geometry.coordinates_angstrom,
            )
            sonic_b_per_angstrom = np.asarray(sonic_b.rows, dtype=float)
            # The frozen SYCART displacement is measured in bohr, whereas
            # SMITH's SONIC B matrix differentiates with respect to angstrom.
            sonic_b_per_bohr = sonic_b_per_angstrom * BOHR_TO_ANGSTROM
            sonic = sycart_hessian_to_sonic(
                plan,
                result.hessian_hartree_per_coordinate2,
                sonic_b_per_bohr,
            )
            for left, left_irrep in enumerate(sonic_b.irreps):
                for right, right_irrep in enumerate(sonic_b.irreps):
                    if left_irrep != right_irrep:
                        sonic[left, right] = 0.0
            result_path = args.run_dir / "sycart-hessian-gf.json"
            payload = {
                "schema": "matrix-gfn2/sycart-hessian-result/v2",
                "xyzin": str(args.xyzin.resolve()),
                "backend": "matrix-gfn2",
                "protocol": {
                    "id": protocol.protocol_id,
                    "version": protocol.manifest_version,
                    "sha256": protocol.sha256,
                },
                "displacement_basis": "sycart",
                "plan": sycart_hessian_plan_to_dict(plan),
                "plan_path": str(plan_path),
                "hessian_hartree_per_sycart_coordinate2": result.hessian_hartree_per_coordinate2.tolist(),
                "sycart_irreps": list(plan.irreps),
                "hessian_hartree_per_sonic_coordinate2": sonic.tolist(),
                "sonic_irreps": list(sonic_b.irreps),
                "hessian_hartree_per_cartesian_coordinate2": cartesian.tolist(),
                "frequencies_cm-1": harmonic.frequencies_cm1.tolist(),
                "cartesian_mass_weighted_normal_modes": harmonic.mass_weighted_modes.tolist(),
                "gradient_evaluations": result.gradient_evaluations,
                "one_point_columns": list(result.one_point_columns),
                "two_point_columns": list(result.two_point_columns),
                "rigid_coordinates_excluded": 6,
                "sonic_conversion_contract": (
                    "J = B_sonic_cartesian @ B_sycart_cartesian; "
                    "H_sonic = J^{+T} @ H_sycart @ J^+"
                ),
            }
            result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            # The Hessian-scaling campaign must use descriptors from exactly
            # the same resident GFN2 state and geometry as the curvature.
            # Never substitute CM5/PBE0 or an external xTB post-processing
            # call here.
            from matrix_gfn2 import write_gfn2_scaling_observables

            center = calculator.evaluate(geometry.coordinates_angstrom)
            observables_path = write_gfn2_scaling_observables(
                args.run_dir / "gfn2_scaling_observables.json",
                geometry.atoms,
                geometry.coordinates_angstrom,
                center,
            )
            print("displacement_basis: sycart")
            print(f"sycart_active_coordinates: {plan.basis.shape[1]}")
            print(f"gradient_evaluations: {result.gradient_evaluations}")
            print("frequencies_cm-1: " + " ".join(f"{value:.6f}" for value in harmonic.frequencies_cm1))
            print(f"result: {result_path}")
            print(f"scaling_observables: {observables_path}")
            return 0
        if args.displacement_basis == "normal-modes":
            adaptive_curvatures = None
            adaptive_floor = None
            adaptive_source = "lower_level_normal_modes"
            if args.adaptive_normal_mode_steps:
                from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
                from matrix_qm.sections import read_normal_modes_section

                normal_modes = read_normal_modes_section(args.xyzin)
                frequencies_cm = np.asarray(normal_modes.frequencies_cm, dtype=float)
                adaptive_curvatures = np.square(
                    np.abs(frequencies_cm) / HESSIAN_EIGENVALUE_TO_CM
                )
                adaptive_floor = float(args.normal_mode_curvature_floor)
                if adaptive_floor <= 0.0:
                    raise ValueError("--normal-mode-curvature-floor must be positive")
                adaptive_source = "stored_lower_level_harmonic_frequencies"
            result = acquire_modal_hessian(
                args.xyzin,
                run_dir=args.run_dir,
                backend=backend,
                workers=args.parallel_workers,
                step_sqrt_amu_bohr=args.normal_mode_step_sqrt_amu_bohr,
                property_source=args.property_source,
                include_mixed=args.include_mixed,
                mixed_stencil=args.mixed_stencil,
                timeout=args.timeout,
                curvatures_hartree_per_q2=adaptive_curvatures,
                curvature_floor_hartree_per_q2=adaptive_floor,
                curvature_source=adaptive_source,
            )
            print("displacement_basis: normal-modes")
            print(f"property_source: {result['plan']['property_source']}")
            print(f"energy_or_gradient_points: {result['plan']['energy_or_gradient_points']}")
            print(f"result: {result['result_path']}")
        else:
            result = acquire_sonic_hessian(
                args.xyzin,
                run_dir=args.run_dir,
                backend=backend,
                workers=args.parallel_workers,
                stretch_step_angstrom=args.stretch_step_angstrom,
                angular_step_radian=args.angular_step_radian,
                property_source=args.property_source,
                mixed_stencil=args.mixed_stencil,
                include_mixed=args.include_mixed,
                timeout=args.timeout,
            )
            print("displacement_basis: sonic")
            print(f"property_source: {result.plan.property_source}")
            print(f"symmetry_blocks: {len(result.plan.symmetry_blocks)}")
            print(f"energy_or_gradient_points: {result.plan.energy_point_count}")
            print(f"result: {result.result_path}")
        return 0
    if args.command == "link" and args.link_command == "optimize-input":
        from matrix_link import run_optimization_input

        kwargs = {"apply_bdpcs3": True} if args.bdpcs3 else {}
        result = run_optimization_input(args.input, run_dir=args.run_dir, **kwargs)
        print(f"status: {result.status}")
        print(f"iterations: {len(result.iterations)}")
        print(f"final energy hartree: {result.final_energy_hartree:.12f}")
        print(f"log: {(args.run_dir / 'optimization.log').resolve()}")
        if args.bdpcs3:
            print(f"bdpcs3_report: {(args.run_dir / 'link_bdpcs3.json').resolve()}")
        return 0 if result.converged else 2
    if args.command == "link" and args.link_command == "optimize":
        args.geometry_correction_model = _select_geometry_correction_model(args)
        if not 1 <= args.coordinate_workers <= 8:
            raise ValueError("--coordinate-workers must be between 1 and 8")
        # The compiled primitive evaluator owns these workers.  Keep this
        # independent of backend-workers so a one-thread MATRIX-GFN2 evaluation can
        # coexist with parallel ORACLE/SMITH coordinate algebra.
        os.environ["MATRIX_COORDINATE_THREADS"] = str(args.coordinate_workers)
        from matrix_link import (
            MinimumRecoverySettings,
            QMBackendTerm,
            QMScanBackend,
            OptimizerSettings,
            TransitionStateBranchingSettings,
            branch_transition_state,
            build_optimizer_hessian_seed,
            chart_lifecycle_controller_from_xyzin,
            coordinate_model_from_typed_onic,
            coordinate_model_from_xyzin,
            optimize_geometry,
            optimizer_hessian_from_engine_hessian,
            optimizer_hessian_from_gaussian_hessian,
            read_cartesian_gradient,
            read_optimizer_hessian,
            recover_minimum,
        )

        if args.minimum_recovery and args.stationary_point != "minimum":
            raise ValueError("--minimum-recovery is defined only for minimum searches")
        if args.minimum_recovery and not args.allow_symmetry_lowering:
            raise ValueError("--minimum-recovery requires explicit --allow-symmetry-lowering")
        if args.minimum_recovery and args.allow_approximate_final_hessian:
            raise ValueError(
                "--minimum-recovery cannot be combined with --allow-approximate-final-hessian"
            )
        if args.transition_state_branching and args.stationary_point != "transition-state":
            raise ValueError(
                "--transition-state-branching requires --stationary-point transition-state"
            )
        if args.transition_state_branching and not args.allow_symmetry_lowering:
            raise ValueError(
                "--transition-state-branching requires explicit --allow-symmetry-lowering"
            )
        if args.transition_state_branching and args.allow_approximate_final_hessian:
            raise ValueError("--transition-state-branching cannot use an approximate final Hessian")
        if args.alpb_solvent is not None and (
            args.backend != "matrix-gfn2" or args.canonical_qm_request is not None
        ):
            raise ValueError("--alpb-solvent requires --backend matrix-gfn2")
        recovery_settings = MinimumRecoverySettings(
            enabled=bool(args.minimum_recovery),
            allow_symmetry_lowering=bool(args.allow_symmetry_lowering),
            maximum_atom_displacement_angstrom=args.minimum_recovery_displacement,
            negative_frequency_cutoff_cm=args.minimum_recovery_frequency_cutoff,
            mode_degeneracy_tolerance_cm=(args.minimum_recovery_mode_degeneracy_tolerance),
        )
        ts_branching_settings = TransitionStateBranchingSettings(
            enabled=bool(args.transition_state_branching),
            allow_symmetry_lowering=bool(args.allow_symmetry_lowering),
            maximum_atom_displacement_angstrom=args.ts_branch_displacement,
            mode_degeneracy_tolerance_cm=args.ts_mode_degeneracy_tolerance,
            reaction_mode_overlap_threshold=args.transition_mode_overlap_threshold,
            resume=bool(args.resume),
        )

        canonical_resolved = None
        canonical_plan = None
        if args.canonical_qm_request is not None:
            from matrix_link.canonical_adapter import plan_canonical_backend_adapter

            if args.backend or args.engine_command.strip():
                raise ValueError(
                    "--canonical-qm-request cannot be combined with --backend or --engine-command"
                )
            forbidden_overrides = {
                "--route": args.route,
                "--method": args.method,
                "--basis": args.basis,
                "--extra-arg": args.extra_arg,
                "--force-field": args.force_field,
                "--zaff-library": args.zaff_library,
            }
            changed = [name for name, value in forbidden_overrides.items() if value]
            if changed:
                raise ValueError(
                    "canonical QM requests reject free scientific overrides: " + ", ".join(changed)
                )
            from matrix_qm import (
                canonical_qm_request_from_dict,
                resolve_canonical_qm_run,
            )

            request_payload = json.loads(args.canonical_qm_request.read_text(encoding="utf-8"))
            canonical_request = canonical_qm_request_from_dict(request_payload)
            canonical_resolved = resolve_canonical_qm_run(canonical_request)
            if canonical_resolved.payload["request"]["derivative"] != "gradient":
                raise ValueError("LINK optimization requires a canonical gradient request")
            expected = str(args.canonical_qm_run_sha256).strip()
            if expected and expected != canonical_resolved.manifest_sha256:
                raise RuntimeError(
                    "CLI and KEYMAKER canonical resolved-run hashes differ: "
                    f"{canonical_resolved.manifest_sha256} != {expected}"
                )
            canonical_plan = plan_canonical_backend_adapter(
                canonical_resolved.to_dict(),
                allow_uncertified_validation=args.allow_uncertified_validation,
                executable=args.executable,
                basis_file=args.basis_file,
                timeout=args.timeout,
                processors=args.backend_workers,
                memory_gb=args.backend_memory_gb,
            )
            if not canonical_plan.executable or canonical_plan.backend_spec is None:
                blockers = ", ".join(canonical_plan.blockers) or "not certified"
                raise RuntimeError(
                    f"canonical adapter {canonical_plan.capability_id} is unavailable: {blockers}"
                )
        elif not args.backend and not args.engine_command.strip():
            raise ValueError(
                "link optimize needs --canonical-qm-request, --backend or --engine-command"
            )
        backend = None
        gradient_contract = None
        if canonical_plan is not None:
            backend = replace(
                canonical_plan.backend_spec,
                reuse_density_projection=args.reuse_density_projection,
                initial_scf_density_artifact=args.initial_scf_density_artifact,
                gaussian_native_checkpoint_restart=args.gaussian_native_checkpoint_restart,
                gaussian_nosymm_authorized=False,
            )
        elif args.backend in {
            "l2-mp2-g16",
            "pl2-mp2-orca",
            "pl2-f12-orca",
            "pl2-f12-molpro",
            "junchs-gdv",
            "junchs-cfour",
            "junchs-molpro",
            "l2-molpro",
            "pl2-orca",
            "fast-molpro",
            "pl2-lite-f12-molpro",
            "pl2-lite-mp2-molpro",
            "pl2-lite-db-molpro",
            "l2-lite-db-molpro",
            "l2-lite-f12-molpro",
            "l2f12-lite-hybrid-molpro",
            "pl2f12-lite-hybrid-molpro",
            "pl2f12-may-lite-molpro",
            "pfpa-lite-molpro",
            "l2fpa-lite-molpro",
            "l2fpa-molpro",
            "cheap-lite-molpro",
            "fpa-q5-t-cv-molpro",
            "fpa-haq5-hat-cv-molpro",
            "sherrill-tq-dz-cv-molpro",
            "pcs2-orca",
            "pcs2-mrcc",
            "ppcs2-orca",
            "ppcs2-mrcc",
            "pcs2-molpro",
            "l2f12-may-molpro",
            "l2f12-may-lite-molpro",
            "ppcs2-molpro",
        }:
            if args.backend == "pcs2-mrcc":
                from matrix_link import pcs_mrcc_backend

                backend = pcs_mrcc_backend(
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    executable=args.executable,
                    timeout=args.timeout,
                    processors=args.backend_workers,
                    memory_gb=args.backend_memory_gb,
                    composite_parallel_workers=args.composite_parallel_workers,
                )
            else:
                from matrix_link import (
                    composite_protocol_backend,
                    composite_protocol_gradient_contract,
                    load_composite_protocol,
                )

                protocol = load_composite_protocol(args.backend)
                gradient_contract = composite_protocol_gradient_contract(protocol)
                expected_id = str(args.composite_protocol_id).strip()
                expected_hash = str(args.composite_protocol_sha256).strip()
                if not expected_id or not expected_hash:
                    raise RuntimeError(
                        "frozen composite calculations must be launched by KeyMaker "
                        "with the pinned protocol identifier and hash"
                    )
                if expected_id != protocol.protocol_id:
                    raise RuntimeError("CLI and KeyMaker composite protocol identifiers differ")
                if expected_hash != protocol.sha256:
                    raise RuntimeError("CLI and KeyMaker composite protocol hashes differ")
                forbidden_overrides = {
                    "--method": args.method,
                    "--basis": args.basis,
                    "--route": args.route,
                    "--extra-arg": args.extra_arg,
                    "--force-field": args.force_field,
                    "--zaff-library": args.zaff_library,
                    "--freeze-core": args.freeze_core,
                    "--gradient-mode": str(args.gradient_mode).strip().casefold()
                    != gradient_contract.mode,
                    "--numerical-gradient-step-bohr": float(args.numerical_gradient_step_bohr)
                    != gradient_contract.numerical_step_bohr,
                    "--numerical-gradient-stencil": str(args.numerical_gradient_stencil)
                    .strip()
                    .casefold()
                    != gradient_contract.numerical_stencil,
                }
                changed = [name for name, value in forbidden_overrides.items() if value]
                if changed:
                    raise ValueError(
                        "frozen composite protocols reject scientific overrides: "
                        + ", ".join(changed)
                    )
                backend = composite_protocol_backend(
                    args.backend,
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    executable=args.executable,
                    timeout=args.timeout,
                    processors=args.backend_workers,
                    memory_gb=args.backend_memory_gb,
                    composite_parallel_workers=args.composite_parallel_workers,
                )
        elif args.backend:
            backend = QMScanBackend(
                name=args.backend,
                route=args.route,
                method=args.method,
                basis=args.basis,
                basis_file=args.basis_file,
                charge=args.charge,
                multiplicity=args.multiplicity,
                executable=args.executable,
                launcher=_backend_launcher(args),
                timeout=args.timeout,
                force_field=args.force_field,
                zaff_library=args.zaff_library,
                extra_args=tuple(args.extra_arg),
                gradient_mode=args.gradient_mode,
                numerical_gradient_step_bohr=args.numerical_gradient_step_bohr,
                numerical_gradient_stencil=args.numerical_gradient_stencil,
                processors=args.backend_workers,
                memory_gb=args.backend_memory_gb,
                electronic_state=args.electronic_state,
                excited_states=args.excited_states,
                state_spin=args.state_spin,
                state_tracking=args.state_tracking.replace("-", "_"),
                freeze_core=args.freeze_core,
                reuse_density_projection=args.reuse_density_projection,
                initial_scf_density_artifact=args.initial_scf_density_artifact,
                gaussian_native_checkpoint_restart=args.gaussian_native_checkpoint_restart,
                gaussian_nosymm_authorized=False,
                pyfock_initial_guess=args.pyfock_initial_guess,
                matrix_gfn2_alpb_solvent=args.alpb_solvent,
            )
        # Keymaker's layered contract is carried into the immutable LINK
        # backend here.  LINK uses zero-based indices internally; the public
        # command line deliberately remains one-based like Gaussian input.
        layered_qm = tuple(int(index) - 1 for index in args.qm_region_atom)
        layered_qm2 = tuple(int(index) - 1 for index in args.qm2_region_atom)
        layered_mm = tuple(int(index) - 1 for index in args.mm_region_atom)
        if any(index < 0 for index in (*layered_qm, *layered_qm2, *layered_mm)):
            raise ValueError("layered QM/MM atom indices must be positive one-based values")
        if layered_qm2 and not layered_qm:
            raise ValueError("--qm2-region-atom requires at least one --qm-region-atom")
        if args.electrostatic_embedding and not layered_qm:
            raise ValueError("--electrostatic-embedding requires --qm-region-atom")
        topology_bonds = []
        for item in args.topology_bond:
            token = str(item).replace(":", "-")
            try:
                left, right = (int(part) - 1 for part in token.split("-", 1))
            except Exception as exc:
                raise ValueError(f"invalid --topology-bond {item!r}; expected I-J") from exc
            if left < 0 or right < 0 or left == right:
                raise ValueError(f"invalid --topology-bond {item!r}")
            topology_bonds.append((left, right))
        if backend is not None and layered_qm:
            route = str(backend.route or "")
            if args.electrostatic_embedding and backend.name.casefold() in {"gaussian", "g16", "gdv"}:
                if "oniom(" not in route.casefold():
                    method = backend.method or "HF"
                    basis = backend.basis or "STO-3G"
                    route = f"#p ONIOM({method}/{basis}:UFF,EmbedCharge) Force"
                elif "embedcharge" not in route.casefold():
                    route = route.replace(")", ",EmbedCharge)", 1)
            backend = replace(
                backend,
                route=route,
                oniom_high_atoms=tuple(layered_qm),
                oniom_atom_types=tuple(str(item) for item in args.oniom_atom_type),
                topology_bonds=tuple(topology_bonds),
                gaussian_connectivity_bonds=tuple(
                    (left, right, 1.0) for left, right in topology_bonds
                ) or backend.gaussian_connectivity_bonds,
                oniom_link_atom_scale=float(args.link_atom_scale),
                resolution={
                    **dict(backend.resolution or {}),
                    "layered_qm_region_atoms": [index + 1 for index in layered_qm],
                    "layered_qm2_region_atoms": [index + 1 for index in layered_qm2],
                    "layered_mm_region_atoms": [index + 1 for index in layered_mm],
                    "electrostatic_embedding": bool(args.electrostatic_embedding),
                    "link_atom_scale": float(args.link_atom_scale),
                },
            )
            low_backend_name = str(getattr(args, "oniom_low_backend", "")).strip().casefold()
            if low_backend_name:
                if backend.name.casefold() not in {"gaussian", "g16", "gdv"}:
                    raise ValueError("internal subtractive ONIOM currently requires a GDV/Gaussian high backend")
                if low_backend_name == "matrix-gfn2":
                    low_backend = QMScanBackend(
                        name="matrix_gfn2",
                        method="MATRIX-GFN2",
                        charge=args.charge,
                        multiplicity=args.multiplicity,
                        processors=args.backend_workers,
                        memory_gb=args.backend_memory_gb,
                        gradient_mode="analytic",
                    )
                else:
                    low_backend = QMScanBackend(
                        name="gfnff",
                        method="GFN-FF",
                        charge=args.charge,
                        multiplicity=args.multiplicity,
                        processors=args.backend_workers,
                        memory_gb=args.backend_memory_gb,
                        force_field=args.force_field,
                        topology_bonds=tuple(topology_bonds),
                    )
                backend = QMScanBackend(
                    name="capped_subtractive",
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    processors=args.backend_workers,
                    memory_gb=args.backend_memory_gb,
                    oniom_high_atoms=tuple(layered_qm),
                    topology_bonds=tuple(topology_bonds),
                    oniom_link_atom_scale=float(args.link_atom_scale),
                    composite_terms=(
                        QMBackendTerm("low_real", 1.0, low_backend),
                        QMBackendTerm("high_model", 1.0, backend),
                        QMBackendTerm("low_model", -1.0, low_backend),
                    ),
                    resolution={
                        "implementation": "KeyMaker resident subtractive ONIOM",
                        "high_backend": "gdv",
                        "low_backend": low_backend_name,
                    },
                )
        if canonical_resolved is not None:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            (args.run_dir / "canonical_qm_request.json").write_text(
                json.dumps(canonical_request.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            (args.run_dir / "canonical_qm_run.json").write_text(
                json.dumps(canonical_resolved.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if args.bdpcs3:
            from matrix_link.bdpcs3 import prepare_dpcs3_backend

            backend = prepare_dpcs3_backend(backend)
        convergence = {
            "normal": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
            "tight": (1.0e-8, 1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5),
            # The active stopping test for this role is carried by
            # OptimizerSettings.convergence_profile.  Keep ordinary values in
            # the inactive Gaussian fields so no unrelated step policy drifts.
            "geometry-seed": (1.0e-6, 4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
        }[args.convergence]
        convergence_profile = (
            "geometry_seed" if args.convergence == "geometry-seed" else "stationary"
        )
        if any(index <= 0 for index in args.fixed_atom) or len(set(args.fixed_atom)) != len(
            args.fixed_atom
        ):
            raise ValueError("--fixed-atom values must be unique one-based atom indices")
        if canonical_plan is not None:
            if canonical_plan.derivative_mode in {"analytic", "composed_analytic"}:
                prefer_analytic_gradient = True
                fd_stencil_policy = "one_sided_only"
            elif canonical_plan.derivative_mode == "link_numerical_energy":
                prefer_analytic_gradient = False
                fd_stencil_policy = "stalled_two_sided"
            else:
                raise RuntimeError(
                    "canonical LINK optimization has no approved gradient policy: "
                    f"{canonical_plan.derivative_mode}"
                )
        else:
            prefer_analytic_gradient = not args.no_analytic_gradient
            numerical_backend = bool(
                backend is not None
                and str(getattr(backend, "gradient_mode", "")).strip().casefold()
                in {"energy", "sonic_one_sided_hybrid"}
            )
            fd_stencil_policy = (
                "stalled_two_sided"
                if numerical_backend
                or (gradient_contract is not None and gradient_contract.uses_numerical_gradient)
                or not prefer_analytic_gradient
                else "one_sided_only"
            )
        signed_steps = tuple(getattr(args, "fd_calibrated_signed_step", ()))
        settings = OptimizerSettings(
            convergence_profile=convergence_profile,
            fd_stencil_policy=fd_stencil_policy,
            stationary_point=args.stationary_point.replace("-", "_"),
            transition_mode=args.transition_mode - 1,
            transition_mode_overlap_threshold=args.transition_mode_overlap_threshold,
            compute_final_hessian=bool(
                args.compute_final_hessian
                or args.minimum_recovery
                or args.transition_state_branching
            ),
            require_exact_final_hessian=False if args.allow_approximate_final_hessian else None,
            verify_irc=_irc_requested(args),
            irc_step_size=args.irc_step_size,
            irc_max_steps=args.irc_max_steps,
            irc_gradient_tolerance=args.irc_gradient_tolerance,
            irc_target_rmsd_tolerance=args.irc_target_rmsd_tolerance,
            irc_continuation_report=(
                None if args.irc_continuation_report is None else str(args.irc_continuation_report)
            ),
            max_steps=args.max_steps,
            trust_radius=args.trust_radius,
            max_trust_radius=args.max_trust_radius,
            gradient_tolerance=args.gradient_tolerance,
            step_tolerance=args.step_tolerance,
            energy_tolerance=(
                convergence[0]
                if args.convergence == "tight" and args.energy_tolerance == 1.0e-6
                else args.energy_tolerance
            ),
            max_force_tolerance=(
                convergence[1] if args.max_force_tolerance is None else args.max_force_tolerance
            ),
            rms_force_tolerance=(
                convergence[2] if args.rms_force_tolerance is None else args.rms_force_tolerance
            ),
            max_displacement_tolerance=(
                convergence[3]
                if args.max_displacement_tolerance is None
                else args.max_displacement_tolerance
            ),
            rms_displacement_tolerance=(
                convergence[4]
                if args.rms_displacement_tolerance is None
                else args.rms_displacement_tolerance
            ),
            fd_step=args.fd_step,
            fd_calibrated_steps_bohr=tuple(getattr(args, "fd_calibrated_step", ())) + signed_steps,
            fd_calibrated_signed_coordinates=tuple(label for label, _length in signed_steps),
            fd_forward_error_budget_hartree=getattr(args, "fd_forward_error_budget", None),
            fd_totally_symmetric_only=bool(args.symmetry_reduction),
            fd_hard_characteristic_scale=args.fd_hard_characteristic_scale,
            fd_soft_characteristic_scale=args.fd_soft_characteristic_scale,
            fd_min_step=args.fd_min_step,
            fd_max_step=args.fd_max_step,
            energy_noise=args.energy_noise,
            numerical_energy_noise_floor=args.numerical_energy_noise_floor,
            energy_noise_samples=args.auto_energy_noise_samples,
            fd_refresh_interval=args.fd_refresh_interval,
            fd_gradient_change_tolerance=args.fd_gradient_change_tolerance,
            selective_min_refresh_fraction=args.selective_min_refresh_fraction,
            selective_coupling_threshold=args.selective_coupling_threshold,
            selective_fallback_rejections=args.selective_fallback_rejections,
            selective_fallback_gradient_growth=args.selective_fallback_gradient_growth,
            surrogate_max_samples=args.surrogate_max_samples,
            fd_parallel_workers=args.fd_parallel_workers,
            hessian_coupling_threshold=args.hessian_coupling_threshold,
            symmetry_reduction=args.symmetry_reduction,
            prefer_analytic_gradient=prefer_analytic_gradient,
            adaptive_electronic_accuracy=bool(args.adaptive_electronic_accuracy),
            gaussian_first_point_relaxed_accuracy=bool(
                getattr(args, "gaussian_first_point_relaxed_accuracy", False)
            ),
            cache_tolerance=args.cache_tolerance,
            resume=args.resume,
            min_hessian_eigenvalue=args.min_hessian_eigenvalue,
            max_hessian_condition=args.max_hessian_condition,
            line_search_reductions=args.line_search_reductions,
            initial_hessian_model=args.initial_hessian_model,
            initial_hessian_pair_tolerance=getattr(args, "initial_hessian_pair_tolerance", None),
            hessian_update=args.hessian_update,
            step_model=args.step_model.replace("-", "_"),
            profile_trust_solver=getattr(args, "profile_trust_solver", "off"),
            standard_trust_solver=getattr(args, "standard_trust_solver", "rfo"),
            lbfgs_history=args.lbfgs_history,
            lbfgs_min_active_coordinates=args.lbfgs_min_active_coordinates,
            lbfgs_dense_memory_limit_mb=args.lbfgs_dense_memory_limit_mb,
            optimizer_checkpoint_interval=args.optimizer_checkpoint_interval,
            fixed_atoms=tuple(index - 1 for index in args.fixed_atom),
            enable_gdiis=args.gdiis,
            gdiis_start=args.gdiis_start,
            gdiis_history=args.gdiis_history,
            excited_state_gap_control=args.excited_state_gap_control,
            excited_state_small_gap_hartree=args.excited_state_small_gap_hartree,
            excited_state_gap_recovery_factor=args.excited_state_gap_recovery_factor,
            excited_state_small_gap_trust_scale=args.excited_state_small_gap_trust_scale,
            energy_increase_tolerance=args.energy_increase_tolerance,
            coordinate_drift_warning=args.coordinate_drift_warning,
            fragment_radial_curvature=args.fragment_radial_curvature,
            fragment_tangential_curvature=args.fragment_tangential_curvature,
            fragment_rotation_curvature=args.fragment_rotation_curvature,
            fragment_rotation_rebase_threshold=args.fragment_rotation_rebase_threshold,
            coordinate_phase_max_steps=args.coordinate_phase_max_steps,
            coordinate_phase_gradient_factor=args.coordinate_phase_gradient_factor,
            backtransform_continuation_step=args.backtransform_continuation_step,
            backtransform_max_substeps=args.backtransform_max_substeps,
            backtransform_method=args.backtransform_method,
            include_cv_exponential_field=args.core_valence_exponential,
        )
        optimization_xyzin = args.xyzin
        prepared_xyzin = _prepare_sonic_input_if_needed(args)
        if prepared_xyzin != Path(args.xyzin).expanduser().resolve():
            args.xyzin = prepared_xyzin
            optimization_xyzin = prepared_xyzin
        if args.soop_reference_definition is not None and not args.chart_lifecycle:
            raise ValueError("--soop-reference-definition requires --chart-lifecycle")
        endpoint_selection = None
        reactive_sonic_result = None
        reactive_sonic_applied = False
        if args.reactive_sonic_pool is not None:
            if args.endpoint_connectivity_candidate is not None:
                raise ValueError(
                    "use either --reactive-sonic-pool or "
                    "--endpoint-connectivity-candidate, not both"
                )
            if args.coordinate_kind != "sonic":
                raise ValueError("--reactive-sonic-pool requires --coordinate-kind sonic")
            if args.stationary_point != "transition-state":
                raise ValueError("--reactive-sonic-pool requires a transition-state optimization")
            if args.initial_hessian_file is None or not args.initial_hessian_engine:
                raise ValueError(
                    "--reactive-sonic-pool requires --initial-hessian-engine "
                    "and --initial-hessian-file"
                )
            if (
                args.variables
                or args.coordinate
                or args.chart_lifecycle
                or args.initial_hessian_seed_backend
                or args.initial_hessian_seed_command
            ):
                raise ValueError(
                    "reactive-pool adaptation requires the complete frozen SONIC chart "
                    "and a precomputed Cartesian Hessian"
                )
            from matrix_smith import (
                read_reactive_sonic_pool_artifact,
                recenter_sonic_definition_from_xyzin,
            )

            (
                geometry,
                _coordinates,
                _aligned_hessian,
                _aligned_gradient,
                hessian_coordinates,
                source_hessian,
                source_gradient,
            ) = _aligned_initial_cartesian_derivatives(args, args.xyzin)
            artifact = read_reactive_sonic_pool_artifact(args.reactive_sonic_pool)
            from matrix_link import hessian_adapt_reactive_sonic_pool

            reactive_sonic_result = hessian_adapt_reactive_sonic_pool(
                artifact.definition,
                artifact.common_count,
                geometry.atoms,
                hessian_coordinates,
                source_hessian,
                cartesian_gradient_hartree_per_bohr=source_gradient,
                transition_modes=args.transition_mode - 1,
            )
            args.run_dir.mkdir(parents=True, exist_ok=True)
            if reactive_sonic_result.reactive_instability_captured:
                adapted_xyzin = args.run_dir / "hessian_adapted_reactive_sonic.xyzin"
                shutil.copyfile(args.xyzin, adapted_xyzin)
                recenter_sonic_definition_from_xyzin(
                    adapted_xyzin,
                    reactive_sonic_result.definition,
                    preserve_primitive_source=True,
                )
                optimization_xyzin = adapted_xyzin
                reactive_sonic_applied = True
            diagnostics = reactive_sonic_result.diagnostics()
            diagnostics["application_decision"] = (
                "APPLIED"
                if reactive_sonic_applied
                else "STANDARD_TS_SONIC_RETAINED_REACTIVE_INSTABILITY_NOT_CAPTURED"
            )
            (args.run_dir / "hessian_adapted_reactive_sonic.json").write_text(
                json.dumps(
                    diagnostics,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
        if args.endpoint_connectivity_candidate is not None:
            if args.coordinate_kind != "sonic":
                raise ValueError(
                    "--endpoint-connectivity-candidate requires --coordinate-kind sonic"
                )
            if args.stationary_point != "transition-state":
                raise ValueError(
                    "--endpoint-connectivity-candidate requires a transition-state optimization"
                )
            if args.initial_hessian_file is None or not args.initial_hessian_engine:
                raise ValueError(
                    "--endpoint-connectivity-candidate requires --initial-hessian-engine "
                    "and --initial-hessian-file"
                )
            if (
                args.variables
                or args.coordinate
                or args.chart_lifecycle
                or args.initial_hessian_seed_backend
                or args.initial_hessian_seed_command
            ):
                raise ValueError(
                    "endpoint-connectivity selection requires the complete frozen SONIC "
                    "chart and a precomputed Cartesian Hessian"
                )
            from matrix_smith import (
                read_gic_definition_from_xyzin,
                select_endpoint_connectivity_ts_definition,
            )

            (
                standard_geometry,
                standard_coordinates,
                aligned_hessian,
                _aligned_gradient,
                _source_coordinates,
                _source_hessian,
                _source_gradient,
            ) = _aligned_initial_cartesian_derivatives(args, args.xyzin)
            from matrix_chem import read_xyzin_geometry

            candidate_geometry = read_xyzin_geometry(args.endpoint_connectivity_candidate)
            candidate_coordinates = np.asarray(candidate_geometry.coordinates_angstrom, dtype=float)
            if tuple(standard_geometry.atoms) != tuple(candidate_geometry.atoms) or not np.allclose(
                standard_coordinates,
                candidate_coordinates,
                rtol=0.0,
                atol=1.0e-8,
            ):
                raise ValueError(
                    "endpoint-connectivity candidate geometry differs from the standard TS input"
                )
            endpoint_selection = select_endpoint_connectivity_ts_definition(
                read_gic_definition_from_xyzin(args.xyzin),
                read_gic_definition_from_xyzin(args.endpoint_connectivity_candidate),
                standard_geometry.atoms,
                standard_coordinates,
                aligned_hessian,
                transition_mode=args.transition_mode - 1,
            )
            if endpoint_selection.selected_chart == "ENDPOINT_CONNECTIVITY_SONIC":
                optimization_xyzin = args.endpoint_connectivity_candidate
            args.run_dir.mkdir(parents=True, exist_ok=True)
            (args.run_dir / "endpoint_connectivity_ts_selection.json").write_text(
                json.dumps(
                    {
                        "schema": endpoint_selection.schema,
                        "selected_chart": endpoint_selection.selected_chart,
                        "reason": endpoint_selection.reason,
                        "standard_xyzin": str(args.xyzin),
                        "endpoint_xyzin": str(args.endpoint_connectivity_candidate),
                        "selected_xyzin": str(optimization_xyzin),
                        "endpoint_reaction_mode_alignment": (
                            endpoint_selection.endpoint_reaction_mode_alignment
                        ),
                        "standard_best_mode_alignment": (
                            endpoint_selection.standard_best_mode_alignment
                        ),
                        "endpoint_reaction_mode_curvature": (
                            endpoint_selection.endpoint_reaction_mode_curvature
                        ),
                        "standard_best_mode_curvature": (
                            endpoint_selection.standard_best_mode_curvature
                        ),
                        "endpoint_stability_adjusted_alignment": (
                            endpoint_selection.endpoint_stability_adjusted_alignment
                        ),
                        "standard_stability_adjusted_alignment": (
                            endpoint_selection.standard_stability_adjusted_alignment
                        ),
                        "endpoint_mode_weighted_curvature": (
                            endpoint_selection.endpoint_mode_weighted_curvature
                        ),
                        "standard_mode_weighted_curvature": (
                            endpoint_selection.standard_mode_weighted_curvature
                        ),
                        "endpoint_mode_participation": (
                            endpoint_selection.endpoint_mode_participation
                        ),
                        "standard_mode_participation": (
                            endpoint_selection.standard_mode_participation
                        ),
                        "endpoint_wilson_condition": (endpoint_selection.endpoint_wilson_condition),
                        "standard_wilson_condition": (endpoint_selection.standard_wilson_condition),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        if args.variables and args.coordinate:
            raise ValueError("use either --variables or --coordinate, not both")
        if args.coordinate_kind == "typed_onic" and (args.variables or args.coordinate):
            raise ValueError("typed_onic uses the complete frozen artifact coordinate order")
        if args.variables:
            from matrix_link import active_variable_contract_from_file

            coordinate_model = active_variable_contract_from_file(args.xyzin, args.variables).model
        elif args.coordinate_kind == "typed_onic":
            from matrix_link import TypedOnicRuntime

            coordinate_model = coordinate_model_from_typed_onic(
                TypedOnicRuntime.from_xyzin(optimization_xyzin)
            )
        elif args.chart_lifecycle:
            from matrix_smith import read_gic_definition_from_xyzin

            lifecycle_definition = read_gic_definition_from_xyzin(args.xyzin)
            coordinate_model = coordinate_model_from_xyzin(
                optimization_xyzin,
                kind="sonic",
                # Keep the canonical ORACLE/SMITH chart complete but do not
                # mark every GIC as an explicit user-selected subset.  The
                # latter disables the compiled sparse SONIC runtime and sends
                # medium systems through the slow Python corrector.
                coordinates=(),
                sonic_definition=lifecycle_definition,
                symmetry_group=args.symmetry_group,
                task_regime=(
                    "TRANSITION_STATE"
                    if args.stationary_point == "transition-state"
                    else "MINIMUM"
                    if args.stationary_point == "minimum"
                    else None
                ),
                matrix_free=(args.stationary_point == "minimum"),
            )
        else:
            # Automatic SYCART-to-SONIC routing must not require a SONIC chart
            # at the starting geometry.  The spatial hybrid driver deliberately
            # performs the first Cartesian classification and rebuilds
            # ORACLE/SMITH after each accepted SYCART block.
            coordinate_kind_for_model = (
                "sycart" if args.automatic_sycarts else args.coordinate_kind
            )
            if args.automatic_sycarts:
                from matrix_core import read_sectioned_lines, section_content
                if not section_content(read_sectioned_lines(optimization_xyzin), "SYCART"):
                    from matrix_smith import write_sycart_build_section
                    write_sycart_build_section(optimization_xyzin)
            coordinate_model = _cached_coordinate_model(
                optimization_xyzin,
                kind=coordinate_kind_for_model,
                coordinates=tuple(args.coordinate),
                symmetry_group=args.symmetry_group,
                allow_endpoint_connectivity_candidate=bool(
                    reactive_sonic_applied
                    or (
                        endpoint_selection is not None
                        and endpoint_selection.selected_chart == "ENDPOINT_CONNECTIVITY_SONIC"
                    )
                ),
                task_regime=(
                    "TRANSITION_STATE"
                    if args.stationary_point == "transition-state"
                    else "MINIMUM"
                    if args.stationary_point == "minimum"
                    else None
                ),
                matrix_free=(
                    not args.automatic_sycarts
                    and
                    args.coordinate_kind
                    in {
                        "sonic",
                        "sycart",
                        "cartesian-symmetry",
                        "simple-redundant",
                        "hessian-modes",
                    }
                    and args.stationary_point == "minimum"
                    and not args.coordinate
                    and args.step_model in {"lbfgs", "auto"}
                ),
                coordinate_model_from_xyzin=coordinate_model_from_xyzin,
                pair_error_tolerance=getattr(args, "initial_hessian_pair_tolerance", None),
            )
        chart_lifecycle_controller = None
        if args.chart_lifecycle:
            if args.coordinate_kind != "sonic" or args.variables or args.coordinate:
                raise ValueError("--chart-lifecycle requires the complete canonical SONIC model")
            chart_lifecycle_controller = chart_lifecycle_controller_from_xyzin(
                args.xyzin,
                run_dir=args.run_dir,
                coordinate_model=coordinate_model,
                stationary_point=args.stationary_point,
                smith_refresh_interval=(1 if args.soop_reference_definition is not None else 0),
                soop_reference_definition_path=args.soop_reference_definition,
            )
        frozen_chart_reference = None
        if args.frozen_chart_manifest is not None:
            if not args.frozen_chart_case:
                raise ValueError("--frozen-chart-manifest requires --frozen-chart-case")
            if args.chart_lifecycle:
                raise ValueError("immutable chart replay forbids --chart-lifecycle")
            from matrix_link import load_frozen_chart_reference

            frozen_chart_reference = load_frozen_chart_reference(
                args.frozen_chart_manifest,
                args.frozen_chart_case,
            )
        elif args.frozen_chart_case:
            raise ValueError("--frozen-chart-case requires --frozen-chart-manifest")
        seed_job_requested = bool(
            args.initial_hessian_seed_backend or args.initial_hessian_seed_command
        )
        if args.initial_hessian_gradient_file is not None and not args.initial_hessian_file:
            raise ValueError("--initial-hessian-gradient-file requires --initial-hessian-file")
        seed_options = [
            bool(args.initial_hessian),
            bool(args.initial_hessian_file and not seed_job_requested),
            bool(args.initial_hessian_gaussian),
            seed_job_requested,
            bool(args.initial_hessian_gaussian_route),
        ]
        if sum(seed_options) > 1:
            raise ValueError(
                "use only one initial Hessian source: --initial-hessian, "
                "--initial-hessian-file, --initial-hessian-gaussian, "
                "--initial-hessian-seed-backend/--initial-hessian-seed-command, "
                "or --initial-hessian-gaussian-route"
            )
        initial_hessian = None
        initial_cartesian_gradient = None
        initial_hessian_source = "metric-diagonal"
        refine_initial_qm_hessian_with_b_prime = False
        initial_qm_hessian_artifact = None
        if args.initial_hessian_gaussian:
            print(
                "warning: --initial-hessian-gaussian is deprecated; use "
                "--initial-hessian-engine gaussian --initial-hessian-file",
                file=sys.stderr,
            )
        if args.initial_hessian_gaussian_route:
            print(
                "warning: --initial-hessian-gaussian-route is deprecated; use "
                "--initial-hessian-seed-backend gaussian --initial-hessian-seed-route",
                file=sys.stderr,
            )
        if args.initial_hessian:
            initial_hessian = read_optimizer_hessian(
                args.initial_hessian,
                expected_labels=coordinate_model.labels,
            )
            initial_hessian_source = f"optimizer-hessian {args.initial_hessian}"
        elif args.initial_hessian_file:
            if not args.initial_hessian_engine:
                raise ValueError("--initial-hessian-file needs --initial-hessian-engine")
            imported_gradient = (
                None
                if args.initial_hessian_gradient_file is None
                else read_cartesian_gradient(args.initial_hessian_gradient_file)
            )
            initial_cartesian_gradient = imported_gradient
            initial_hessian = optimizer_hessian_from_engine_hessian(
                args.initial_hessian_engine,
                args.initial_hessian_file,
                coordinate_model,
                grd=args.initial_hessian_cfour_grd,
                output=args.initial_hessian_cfour_output,
                cartesian_gradient_hartree_per_bohr=imported_gradient,
                use_b_prime=imported_gradient is not None,
                b_prime_parallel_workers=args.initial_hessian_b_prime_workers,
                hessian_kind=args.initial_hessian_kind,
                xyzin_path=optimization_xyzin,
            )
            refine_initial_qm_hessian_with_b_prime = bool(
                args.initial_hessian_kind == "qm" and imported_gradient is None
            )
            if args.initial_hessian_kind == "qm":
                initial_qm_hessian_artifact = (
                    args.initial_hessian_engine,
                    args.initial_hessian_file,
                    args.initial_hessian_cfour_grd,
                    args.initial_hessian_cfour_output,
                )
            initial_hessian_source = (
                f"{args.initial_hessian_engine}-hessian {args.initial_hessian_file}"
                + (
                    " + exact-curvilinear-architect-b-prime-diagnostic"
                    if imported_gradient is not None
                    else (
                        " + oracle-atlas-source-to-active-congruence-no-b-prime"
                        if args.initial_hessian_kind == "force-field"
                        else " + direct-active-congruence-no-b-prime"
                    )
                )
            )
        elif args.initial_hessian_gaussian:
            initial_hessian = optimizer_hessian_from_gaussian_hessian(
                args.initial_hessian_gaussian,
                coordinate_model,
            )
            initial_hessian_source = f"gaussian-hessian {args.initial_hessian_gaussian}"
            refine_initial_qm_hessian_with_b_prime = True
            initial_qm_hessian_artifact = (
                "gaussian",
                args.initial_hessian_gaussian,
                None,
                None,
            )
        elif args.initial_hessian_seed_backend or args.initial_hessian_seed_command:
            seed_engine = args.initial_hessian_seed_backend
            if not seed_engine:
                raise ValueError(
                    "--initial-hessian-seed-command needs --initial-hessian-seed-backend"
                )
            seed_dir = args.initial_hessian_run_dir or (args.run_dir / "hessian_seed")
            initial_hessian, seed_output = build_optimizer_hessian_seed(
                args.xyzin,
                coordinate_model,
                engine=seed_engine,
                run_dir=seed_dir,
                route=args.initial_hessian_seed_route,
                method=args.initial_hessian_seed_method,
                basis=args.initial_hessian_seed_basis,
                charge=args.charge,
                multiplicity=args.multiplicity,
                executable=args.initial_hessian_seed_executable or args.executable,
                timeout=args.timeout,
                engine_command=args.initial_hessian_seed_command,
                hessian_path=args.initial_hessian_file,
                hessian_kind=args.initial_hessian_kind,
                parallel_workers=args.fd_parallel_workers,
                composite_protocol_selector=args.backend,
                composite_protocol_id=args.composite_protocol_id,
                composite_protocol_sha256=args.composite_protocol_sha256,
            )
            seed_name = str(seed_engine).strip().casefold().replace("-", "").replace("_", "")
            seed_has_same_level_b_prime = seed_name in {
                "gaussian",
                "g16",
                "gdv",
                "gaussian16",
            }
            seed_is_approximate_lower_level = seed_name in {"matrixgfn2", "xtb"}
            initial_hessian_source = f"{seed_engine}-hessian-seed {seed_output} + " + (
                "oracle-atlas-source-to-active-congruence-no-b-prime"
                if args.initial_hessian_kind == "force-field"
                else "exact-curvilinear-congruence-with-same-level-b-prime"
                if seed_has_same_level_b_prime
                else "approximate-lower-level-linear-congruence-no-b-prime"
                if seed_is_approximate_lower_level
                else "direct-active-congruence-no-b-prime"
            )
            refine_initial_qm_hessian_with_b_prime = bool(
                args.initial_hessian_kind == "qm"
                and not seed_has_same_level_b_prime
                and not seed_is_approximate_lower_level
            )
            if (
                args.initial_hessian_kind == "qm"
                and not seed_has_same_level_b_prime
                and not seed_is_approximate_lower_level
            ):
                initial_qm_hessian_artifact = (seed_engine, seed_output, None, None)
        elif args.initial_hessian_gaussian_route:
            seed_dir = args.initial_hessian_run_dir or (args.run_dir / "hessian_seed")
            initial_hessian, seed_log = build_optimizer_hessian_seed(
                args.xyzin,
                coordinate_model,
                engine="gaussian",
                run_dir=seed_dir,
                route=args.initial_hessian_gaussian_route,
                charge=args.charge,
                multiplicity=args.multiplicity,
                executable=args.executable,
                timeout=args.timeout,
            )
            initial_hessian_source = (
                f"gaussian-hessian-job {seed_log} + linear-congruence-no-b-prime"
            )
            refine_initial_qm_hessian_with_b_prime = True
            initial_qm_hessian_artifact = ("gaussian", seed_log, None, None)
        initial_hessian_source = _verified_transition_state_hessian_source(
            settings,
            initial_hessian,
            initial_hessian_source,
            initial_qm_hessian_artifact,
        )
        initial_symmetry_breaking_mode_displacement = _initial_symmetry_breaking_mode_displacement(
            args
        )
        if initial_symmetry_breaking_mode_displacement is not None:
            # The exact Hessian belongs to the symmetric source geometry.
            # Its source-geometry internal force constants are preserved for
            # the pure A'' displacement; adding B-prime from the distorted
            # target gradient would falsely reinterpret it as a target
            # Hessian and does not match native ReadAllGIC/ReadFC transport.
            refine_initial_qm_hessian_with_b_prime = False
            initial_hessian_source += (
                " + source-geometry-internal-force-constants-preserved-without-target-b-prime"
            )
        irc_targets = _irc_target_geometries(args)
        irc_target_arguments = {} if not irc_targets else {"irc_target_geometries": irc_targets}
        hybrid_result = None
        if args.automatic_sycarts:
            if settings.stationary_point != "minimum":
                raise ValueError("automatic SYCART-to-SONIC handoff is defined only for minima")
            if args.coordinate_kind != "sonic":
                raise ValueError(
                    "automatic SYCART-to-SONIC handoff requires --coordinate-kind sonic"
                )
            from matrix_link import optimize_geometry_hybrid

            hybrid_result = optimize_geometry_hybrid(
                optimization_xyzin,
                run_dir=args.run_dir,
                backend=backend,
                first_settings=settings,
                second_settings=settings,
                switch_steps=None,
                automatic_sycarts=True,
                sycart_probe_interval=args.sycart_probe_interval,
                sycart_max_steps=args.sycart_max_steps,
                first_step_model="lbfgs",
                second_step_model="lbfgs",
                second_matrix_free=True,
                engine_command=args.engine_command,
                timeout=args.timeout,
            )
            result = hybrid_result.second
        else:
            profile_backend = None
            profile_choice = getattr(args, "profile_trust_backend", None)
            if profile_choice is not None:
                profile_backend = QMScanBackend(
                    "pyscf" if profile_choice == "hf-sto-3g" else "matrix_gfn2",
                    method="HF" if profile_choice == "hf-sto-3g" else "",
                    basis="STO-3G" if profile_choice == "hf-sto-3g" else "",
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    gradient_mode="analytic",
                )
            result = optimize_geometry(
                optimization_xyzin,
                run_dir=args.run_dir,
                coordinate_model=coordinate_model,
                engine_command=args.engine_command,
                backend=backend,
                settings=settings,
                profile_trust_backend=profile_backend,
                timeout=args.timeout,
                initial_hessian=initial_hessian,
                initial_cartesian_gradient_hartree_per_bohr=initial_cartesian_gradient,
                initial_hessian_source=initial_hessian_source,
                initial_symmetry_breaking_mode_displacement=(
                    initial_symmetry_breaking_mode_displacement
                ),
                refine_initial_qm_hessian_with_b_prime=(refine_initial_qm_hessian_with_b_prime),
                initial_hessian_b_prime_workers=args.initial_hessian_b_prime_workers,
                require_frozen_symmetry_contract=args.require_frozen_symmetry_contract,
                chart_lifecycle_controller=chart_lifecycle_controller,
                frozen_chart_reference=frozen_chart_reference,
                # MATRIX-GFN2 is the deliberate topology-agnostic seed route:
                # permit its Cartesian preoptimization; the enclosing
                # initialization workflow then re-perceives with ORACLE/SMITH
                # and rebuilds the qualified SONIC/SYCART chart.  Do not
                # broaden this exception to arbitrary backends or LINK
                # production optimizations.
                allow_non_sonic_coordinates=_allow_cartesian_matrix_gfn2_preoptimization(
                    args.coordinate_kind, backend
                ),
                **irc_target_arguments,
            )
        recovery_result = None
        ts_branching_result = None
        result_xyzin = optimization_xyzin
        source_result = result
        if args.transition_state_branching and result.exact_final_hessian:
            if result.final_hessian_index == 2:
                ts_branching_result = branch_transition_state(
                    optimization_xyzin,
                    result,
                    run_dir=args.run_dir / "transition-state-branching",
                    settings=ts_branching_settings,
                    backend=backend,
                    engine_command=args.engine_command,
                    timeout=args.timeout,
                    parent_symmetry_group=args.symmetry_group,
                    irc_target_geometries=irc_targets,
                )
                if ts_branching_result.selected_attempt is not None:
                    selected_ts = ts_branching_result.selected_attempt
                    assert selected_ts.result is not None
                    result = selected_ts.result
                    result_xyzin = selected_ts.xyzin_path
        if args.minimum_recovery and result.exact_final_hessian:
            if result.final_hessian_index > 0:
                recovery_result = recover_minimum(
                    optimization_xyzin,
                    result,
                    run_dir=args.run_dir / "minimum-recovery",
                    settings=recovery_settings,
                    backend=backend,
                    engine_command=args.engine_command,
                    timeout=args.timeout,
                    parent_symmetry_group=args.symmetry_group,
                )
                if recovery_result.selected_attempt is not None:
                    selected = recovery_result.selected_attempt
                    assert selected.result is not None
                    result = selected.result
                    result_xyzin = selected.xyzin_path
        # Hybrid/recovery workflows finish in a qualified subdirectory.  The
        # public LINK/KeyMaker artifact contract is rooted at ``run_dir``;
        # promote the observables belonging to the actually selected final
        # geometry so geometry-only jobs expose SCC charges and Mayer orders.
        final_observables = result.summary_path.parent / "gfn2_scaling_observables.json"
        public_observables = args.run_dir / "gfn2_scaling_observables.json"
        if final_observables.is_file() and final_observables.resolve() != public_observables.resolve():
            shutil.copy2(final_observables, public_observables)
        if args.optimized_xyzin is not None:
            from matrix_core import replace_xyz_block
            from matrix_chem import MolecularGeometry, read_enriched_xyz

            optimized_xyzin = args.optimized_xyzin.expanduser().resolve()
            optimized_xyzin.parent.mkdir(parents=True, exist_ok=True)
            geometry = read_enriched_xyz(result_xyzin)
            if args.chart_lifecycle:
                from matrix_oracle import materialize_optimization_chart_artifact

                regime = (
                    "TRANSITION_STATE" if args.stationary_point == "transition-state" else "MINIMUM"
                )
                materialize_optimization_chart_artifact(
                    result_xyzin,
                    optimized_xyzin,
                    result.atoms,
                    result.final_coordinates_angstrom,
                    task_regime=regime,
                )
            else:
                shutil.copyfile(result_xyzin, optimized_xyzin)
                optimized_geometry = MolecularGeometry(
                    atoms=geometry.atoms,
                    coordinates_angstrom=result.final_coordinates_angstrom,
                    comment=f"MATRIX LINK optimized geometry; source={result_xyzin}",
                    source_format="link_optimized",
                    source_path=optimized_xyzin,
                    charge=geometry.charge,
                    multiplicity=geometry.multiplicity,
                )
                replace_xyz_block(
                    optimized_xyzin,
                    optimized_geometry.xyz_lines(),
                )
            print(f"optimized_xyzin: {optimized_xyzin}")
        if args.geometry_correction_model is not None and result.converged:
            from matrix_neo import correct_optimized_geometry

            corrected_report = correct_optimized_geometry(
                result.atoms, result.final_coordinates_angstrom,
                model_dir=args.geometry_correction_model, run_dir=args.run_dir,
            )
            abc = corrected_report["rotational_constants_equilibrium_MHz"]
            print(f"corrected_xyz: {corrected_report['corrected_xyz']}")
            a_constant = "undefined" if abc["A"] is None else f"{abc['A']:.6f}"
            print(f"corrected_rotational_constants_equilibrium_MHz: A={a_constant} B={abc['B']:.6f} C={abc['C']:.6f}")
            print(f"geometry_correction_report: {args.run_dir / 'geometry_correction.json'}")
        elif args.geometry_correction_model is not None:
            print("geometry_correction_status: skipped_unconverged")
        if args.bdpcs3:
            from matrix_link.bdpcs3 import write_postoptimization_bdpcs3

            report = write_postoptimization_bdpcs3(
                result, args.run_dir, charge=backend.charge, multiplicity=backend.multiplicity,
            )
            print(f"bdpcs3_status: {report['status']}")
            print(f"bdpcs3_report: {args.run_dir / 'link_bdpcs3.json'}")
        print(f"status: {result.status}")
        print(f"converged: {int(result.converged)}")
        print(f"final_energy_hartree: {result.final_energy_hartree:.12g}")
        print(f"optimization_steps: {len(result.iterations)}")
        print(f"gaussian_equivalent_steps: {len(result.iterations)}")
        print(f"qm_evaluations: {result.qm_evaluations}")
        if result.profile_trust is not None:
            print(f"profile_backend: {result.profile_trust['backend']}")
            print(f"profile_qm_evaluations: {result.profile_trust['qm_evaluations']}")
            print(f"profile_wall_seconds: {result.profile_trust['wall_seconds']:.6f}")
        print(f"energy_evaluations: {result.energy_evaluations}")
        print(f"gradient_evaluations: {result.gradient_evaluations}")
        print(f"hessian_evaluations: {result.hessian_evaluations}")
        print(f"fd_displacements: {result.fd_displacements}")
        print(f"cache_hits: {result.cache_hits}")
        print(f"cache: {result.cache_path}")
        print(f"trajectory: {result.trajectory_path}")
        print(f"trace: {result.trace_path}")
        print(f"summary: {result.summary_path}")
        if args.minimum_recovery:
            if not source_result.exact_final_hessian:
                print("minimum_recovery_status: not_eligible_without_exact_final_hessian")
            elif source_result.final_hessian_index == 0:
                print("minimum_recovery_status: not_needed_index_zero")
            elif recovery_result is None:
                print("minimum_recovery_status: not_run")
            else:
                print(
                    "minimum_recovery_status: "
                    + ("certified" if recovery_result.certified else "no_certified_branch")
                )
                print(f"minimum_recovery_summary: {recovery_result.summary_path}")
                if recovery_result.selected_attempt is not None:
                    print(
                        "minimum_recovery_selected_direction: "
                        f"{recovery_result.selected_attempt.branch.direction:+d}"
                    )
        if args.transition_state_branching:
            if not source_result.exact_final_hessian:
                print("transition_state_branching_status: not_eligible_without_exact_hessian")
            elif source_result.final_hessian_index == 1:
                print("transition_state_branching_status: not_needed_index_one")
            elif source_result.final_hessian_index != 2:
                print("transition_state_branching_status: not_eligible_non_index_two")
            elif ts_branching_result is None:
                print("transition_state_branching_status: not_run")
            else:
                print(
                    "transition_state_branching_status: "
                    + ("certified" if ts_branching_result.certified else "no_certified_branch")
                )
                print(f"transition_state_branching_summary: {ts_branching_result.summary_path}")
        if hybrid_result is not None:
            print(f"hybrid_handoff: {args.run_dir / 'hybrid_handoff.json'}")
        print(f"final_hessian: {result.final_hessian_path}")
        if canonical_resolved is not None:
            print(f"canonical_qm_run_sha256: {canonical_resolved.manifest_sha256}")
            print(f"canonical_qm_run: {args.run_dir / 'canonical_qm_run.json'}")
        if result.final_cartesian_hessian_path is not None:
            print(f"final_cartesian_hessian: {result.final_cartesian_hessian_path}")
            print(
                "final_frequencies_cm-1: "
                + " ".join(f"{value:.8g}" for value in result.final_frequencies_cm)
            )
        if result.irc_path is not None:
            print(f"irc_verification: {result.irc_path}")
        return 0
    if args.command == "link" and args.link_command == "optimize-gf":
        from matrix_chem.xyzin_geometry import replace_xyzin_geometry
        from matrix_gf import (
            run_xyzin_gf_report_from_engine_hessian,
            run_xyzin_gf_report_from_fchk,
            run_xyzin_gf_report_from_xyzin,
            write_csv_tables,
            write_gf_ped_section_from_report,
        )
        from matrix_link import (
            QMScanBackend,
            OptimizerSettings,
            build_optimizer_hessian_seed,
            coordinate_model_from_typed_onic,
            coordinate_model_from_xyzin,
            optimize_geometry,
            optimizer_hessian_from_engine_hessian,
            read_optimizer_hessian,
        )

        if not args.backend and not args.engine_command.strip():
            raise ValueError("link optimize-gf needs --backend or --engine-command")
        backend = None
        if args.backend:
            backend = QMScanBackend(
                name=args.backend,
                route=args.route,
                method=args.method,
                basis=args.basis,
                charge=args.charge,
                multiplicity=args.multiplicity,
                executable=args.executable,
                launcher=_backend_launcher(args),
                timeout=args.timeout,
                force_field=args.force_field,
                zaff_library=args.zaff_library,
            )
        settings = OptimizerSettings(
            stationary_point=args.stationary_point,
            transition_mode=args.transition_mode - 1,
            transition_mode_overlap_threshold=args.transition_mode_overlap_threshold,
            compute_final_hessian=bool(args.compute_final_hessian),
            require_exact_final_hessian=False if args.allow_approximate_final_hessian else None,
            verify_irc=_irc_requested(args),
            irc_step_size=args.irc_step_size,
            irc_max_steps=args.irc_max_steps,
            irc_gradient_tolerance=args.irc_gradient_tolerance,
            irc_target_rmsd_tolerance=args.irc_target_rmsd_tolerance,
            irc_continuation_report=(
                None if args.irc_continuation_report is None else str(args.irc_continuation_report)
            ),
            max_steps=args.max_steps,
            trust_radius=args.trust_radius,
            max_trust_radius=args.max_trust_radius,
            gradient_tolerance=args.gradient_tolerance,
            step_tolerance=args.step_tolerance,
            energy_tolerance=args.energy_tolerance,
            fd_step=args.fd_step,
            fd_min_step=args.fd_min_step,
            fd_max_step=args.fd_max_step,
            energy_noise=args.energy_noise,
            fd_refresh_interval=args.fd_refresh_interval,
            fd_gradient_change_tolerance=args.fd_gradient_change_tolerance,
            selective_min_refresh_fraction=args.selective_min_refresh_fraction,
            selective_coupling_threshold=args.selective_coupling_threshold,
            selective_fallback_rejections=args.selective_fallback_rejections,
            selective_fallback_gradient_growth=args.selective_fallback_gradient_growth,
            surrogate_max_samples=args.surrogate_max_samples,
            fd_parallel_workers=args.fd_parallel_workers,
            hessian_coupling_threshold=args.hessian_coupling_threshold,
            prefer_analytic_gradient=not args.no_analytic_gradient,
            cache_tolerance=args.cache_tolerance,
            min_hessian_eigenvalue=args.min_hessian_eigenvalue,
            max_hessian_condition=args.max_hessian_condition,
            line_search_reductions=args.line_search_reductions,
            initial_hessian_model=args.initial_hessian_model,
            hessian_update=args.hessian_update,
            enable_gdiis=args.gdiis,
            gdiis_start=args.gdiis_start,
            gdiis_history=args.gdiis_history,
            energy_increase_tolerance=args.energy_increase_tolerance,
            coordinate_drift_warning=args.coordinate_drift_warning,
            fragment_radial_curvature=args.fragment_radial_curvature,
            fragment_tangential_curvature=args.fragment_tangential_curvature,
            fragment_rotation_curvature=args.fragment_rotation_curvature,
            fragment_rotation_rebase_threshold=args.fragment_rotation_rebase_threshold,
            coordinate_phase_max_steps=args.coordinate_phase_max_steps,
            coordinate_phase_gradient_factor=args.coordinate_phase_gradient_factor,
            backtransform_continuation_step=args.backtransform_continuation_step,
            backtransform_max_substeps=args.backtransform_max_substeps,
            backtransform_method=args.backtransform_method,
        )
        if args.coordinate_kind == "typed_onic":
            if args.coordinate:
                raise ValueError("typed_onic uses the complete frozen artifact coordinate order")
            from matrix_link import TypedOnicRuntime

            coordinate_model = coordinate_model_from_typed_onic(
                TypedOnicRuntime.from_xyzin(args.xyzin)
            )
        else:
            coordinate_model = coordinate_model_from_xyzin(
                args.xyzin,
                kind=args.coordinate_kind,
                coordinates=tuple(args.coordinate),
                symmetry_group=args.symmetry_group,
            )
        initial_hessian = None
        initial_hessian_source = "metric-diagonal"
        refine_initial_qm_hessian_with_b_prime = False
        initial_qm_hessian_artifact = None
        if args.initial_hessian:
            initial_hessian = read_optimizer_hessian(
                args.initial_hessian,
                expected_labels=coordinate_model.labels,
            )
            initial_hessian_source = f"optimizer-hessian {args.initial_hessian}"
        elif args.initial_hessian_file:
            if not args.initial_hessian_engine:
                raise ValueError("--initial-hessian-file needs --initial-hessian-engine")
            initial_hessian = optimizer_hessian_from_engine_hessian(
                args.initial_hessian_engine,
                args.initial_hessian_file,
                coordinate_model,
                grd=args.initial_hessian_cfour_grd,
                output=args.initial_hessian_cfour_output,
                hessian_kind=args.initial_hessian_kind,
                xyzin_path=args.xyzin,
            )
            initial_hessian_source = (
                f"{args.initial_hessian_engine}-hessian {args.initial_hessian_file}"
                + (
                    " + oracle-atlas-source-to-active-congruence-no-b-prime"
                    if args.initial_hessian_kind == "force-field"
                    else " + direct-active-congruence-no-b-prime"
                )
            )
            refine_initial_qm_hessian_with_b_prime = args.initial_hessian_kind == "qm"
            if args.initial_hessian_kind == "qm":
                initial_qm_hessian_artifact = (
                    args.initial_hessian_engine,
                    args.initial_hessian_file,
                    args.initial_hessian_cfour_grd,
                    args.initial_hessian_cfour_output,
                )
        elif args.initial_hessian_seed_backend or args.initial_hessian_seed_command:
            seed_engine = args.initial_hessian_seed_backend
            if not seed_engine:
                raise ValueError(
                    "--initial-hessian-seed-command needs --initial-hessian-seed-backend"
                )
            seed_dir = args.initial_hessian_run_dir or (args.run_dir / "hessian_seed")
            initial_hessian, seed_output = build_optimizer_hessian_seed(
                args.xyzin,
                coordinate_model,
                engine=seed_engine,
                run_dir=seed_dir,
                route=args.initial_hessian_seed_route,
                method=args.initial_hessian_seed_method,
                basis=args.initial_hessian_seed_basis,
                charge=args.charge,
                multiplicity=args.multiplicity,
                executable=args.initial_hessian_seed_executable or args.executable,
                timeout=args.timeout,
                engine_command=args.initial_hessian_seed_command,
                hessian_path=args.initial_hessian_file,
                hessian_kind=args.initial_hessian_kind,
                parallel_workers=args.fd_parallel_workers,
                composite_protocol_selector=args.backend,
                composite_protocol_id=args.composite_protocol_id,
                composite_protocol_sha256=args.composite_protocol_sha256,
            )
            seed_name = str(seed_engine).strip().casefold().replace("-", "").replace("_", "")
            seed_is_approximate_lower_level = seed_name in {"matrixgfn2", "xtb"}
            initial_hessian_source = f"{seed_engine}-hessian-seed {seed_output} + " + (
                "oracle-atlas-source-to-active-congruence-no-b-prime"
                if args.initial_hessian_kind == "force-field"
                else "approximate-lower-level-linear-congruence-no-b-prime"
                if seed_is_approximate_lower_level
                else "direct-active-congruence-no-b-prime"
            )
            refine_initial_qm_hessian_with_b_prime = bool(
                args.initial_hessian_kind == "qm" and not seed_is_approximate_lower_level
            )
            if args.initial_hessian_kind == "qm" and not seed_is_approximate_lower_level:
                initial_qm_hessian_artifact = (seed_engine, seed_output, None, None)
        initial_hessian_source = _verified_transition_state_hessian_source(
            settings,
            initial_hessian,
            initial_hessian_source,
            initial_qm_hessian_artifact,
        )
        irc_targets = _irc_target_geometries(args)
        irc_target_arguments = {} if not irc_targets else {"irc_target_geometries": irc_targets}
        result = optimize_geometry(
            args.xyzin,
            run_dir=args.run_dir,
            coordinate_model=coordinate_model,
            engine_command=args.engine_command,
            backend=backend,
            settings=settings,
            timeout=args.timeout,
            initial_hessian=initial_hessian,
            initial_hessian_source=initial_hessian_source,
            refine_initial_qm_hessian_with_b_prime=(refine_initial_qm_hessian_with_b_prime),
            initial_hessian_b_prime_workers=args.initial_hessian_b_prime_workers,
            **irc_target_arguments,
        )
        optimized_xyzin = args.optimized_xyzin or (args.run_dir / "optimized.xyzin")
        optimized_xyzin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.xyzin, optimized_xyzin)
        replace_xyzin_geometry(
            optimized_xyzin,
            result.atoms,
            result.final_coordinates_angstrom,
            comment=f"MATRIX optimized geometry; source={args.xyzin}",
        )
        gf_source_kind = "xyzin"
        gf_source_path = optimized_xyzin
        resolved_gf_field = None
        resolved_gf_provenance = None
        potential_backend_name = (
            "" if backend is None else str(backend.name).strip().casefold().replace("_", "-")
        )
        if potential_backend_name == "zaff":
            from matrix_zaff import (
                explicit_zaff_resolution,
                resolve_zaff_force_field,
            )

            resolved_gf_provenance = (
                explicit_zaff_resolution(backend.force_field)
                if backend.force_field is not None
                else resolve_zaff_force_field(
                    result.atoms,
                    result.final_coordinates_angstrom,
                    charge=backend.charge,
                    multiplicity=backend.multiplicity,
                    library=backend.zaff_library,
                )
            )
            resolved_gf_field = resolved_gf_provenance.force_field_path
        if args.gf_fchk is not None and args.gf_hessian_file is not None:
            raise ValueError("link optimize-gf uses either --gf-fchk or --gf-hessian-file")
        if args.gf_fchk is not None:
            report = run_xyzin_gf_report_from_fchk(
                args.gf_fchk,
                optimized_xyzin,
                block_by_irrep=args.gf_symmetry_blocks,
            )
            gf_source_kind = "fchk"
            gf_source_path = args.gf_fchk
        elif args.gf_hessian_file is not None:
            if not args.gf_hessian_engine:
                raise ValueError("--gf-hessian-file needs --gf-hessian-engine")
            if args.gf_write_hessian_section:
                from matrix_qm import (
                    cartesian_hessian_section_from_hessian_input,
                    hessian_input_from_engine,
                    write_cartesian_hessian_section,
                )

                hessian_input = hessian_input_from_engine(
                    args.gf_hessian_engine,
                    args.gf_hessian_file,
                    grd=args.gf_hessian_cfour_grd,
                    output=args.gf_hessian_cfour_output,
                )
                write_cartesian_hessian_section(
                    optimized_xyzin,
                    cartesian_hessian_section_from_hessian_input(
                        hessian_input,
                        source=f"{args.gf_hessian_engine}-hessian {args.gf_hessian_file}",
                    ),
                )
            report = run_xyzin_gf_report_from_engine_hessian(
                args.gf_hessian_engine,
                args.gf_hessian_file,
                optimized_xyzin,
                cfour_grd=args.gf_hessian_cfour_grd,
                cfour_output=args.gf_hessian_cfour_output,
                block_by_irrep=args.gf_symmetry_blocks,
            )
            gf_source_kind = str(args.gf_hessian_engine)
            gf_source_path = args.gf_hessian_file
        elif resolved_gf_field is not None:
            from matrix_chem import BOHR_TO_ANGSTROM, atomic_mass
            from matrix_chem.topology.elements import atomic_number
            from matrix_engines import DerivativeOrder, PotentialSystem, evaluate_session
            from matrix_qm import CartesianHessianSection, write_cartesian_hessian_section

            from matrix_zaff import ZaffBackend

            session = ZaffBackend().prepare(
                PotentialSystem(
                    atoms=tuple(result.atoms),
                    charge=backend.charge,
                    multiplicity=backend.multiplicity,
                ),
                model=str(resolved_gf_field),
                options={
                    "zoom_level": backend.zaff_zoom_level,
                    "xyzin": optimized_xyzin,
                },
            )
            evaluation = evaluate_session(
                session,
                result.final_coordinates_angstrom,
                derivative_order=DerivativeOrder.HESSIAN,
            )
            runtime_label = "MATRIX_ZAFF_RESIDENT"
            source_label = f"ZAFF {resolved_gf_field}"
            cartesian_hessian = evaluation.hessian_hartree_per_bohr2
            if cartesian_hessian is None:
                raise ValueError("ZAFF did not return a Cartesian Hessian")
            atomic_numbers = tuple(int(atomic_number(atom) or 0) for atom in result.atoms)
            if any(number <= 0 for number in atomic_numbers):
                raise ValueError("ZAFF frequency analysis needs recognized atoms")
            write_cartesian_hessian_section(
                optimized_xyzin,
                CartesianHessianSection(
                    atomic_numbers=atomic_numbers,
                    cartesian_coordinates_bohr=(
                        result.final_coordinates_angstrom / BOHR_TO_ANGSTROM
                    ),
                    masses_amu=tuple(atomic_mass(number) for number in atomic_numbers),
                    cartesian_hessian=cartesian_hessian,
                    source=source_label,
                    provenance={
                        "RUNTIME": runtime_label,
                        "CONSUMER": "LINK/GF",
                        "ZAFF_RESOLUTION": json.dumps(
                            resolved_gf_provenance.to_dict(), sort_keys=True
                        ),
                    },
                ),
            )
            report = run_xyzin_gf_report_from_xyzin(
                optimized_xyzin,
                block_by_irrep=args.gf_symmetry_blocks,
            )
            gf_source_kind = potential_backend_name
            gf_source_path = resolved_gf_field
        else:
            report = run_xyzin_gf_report_from_xyzin(
                optimized_xyzin,
                block_by_irrep=args.gf_symmetry_blocks,
            )
        if args.gf_out is not None:
            args.gf_out.parent.mkdir(parents=True, exist_ok=True)
            args.gf_out.write_text(report.text + "\n", encoding="utf-8")
        if args.gf_csv_dir is not None:
            write_csv_tables(report, args.gf_csv_dir, prefix="gic_gf")
        if not args.no_gf_section:
            write_gf_ped_section_from_report(
                optimized_xyzin,
                report,
                source_kind=gf_source_kind,
                source_path=gf_source_path,
                report_path=args.gf_out,
                csv_dir=args.gf_csv_dir,
            )
        workflow_path = args.run_dir / "optimize_gf_workflow.json"
        geometry_check = None
        if getattr(report, "geometry_comparison", None) is not None:
            geometry_check = {
                "raw_rms_angstrom": report.geometry_comparison.raw_rms_angstrom,
                "raw_max_angstrom": report.geometry_comparison.raw_max_angstrom,
                "aligned_rms_angstrom": report.geometry_comparison.aligned_rms_angstrom,
                "aligned_max_angstrom": report.geometry_comparison.aligned_max_angstrom,
                "warning": report.geometry_comparison.warning,
            }
        workflow_path.write_text(
            json.dumps(
                {
                    "schema": "matrix.link.optimize_gf.workflow.v1",
                    "optimizer_summary": str(result.summary_path),
                    "optimizer_final_hessian": str(result.final_hessian_path),
                    "optimized_xyzin": str(optimized_xyzin),
                    "gf_hessian_source_kind": gf_source_kind,
                    "gf_hessian_source_path": str(gf_source_path),
                    "gf_coordinate_geometry": str(optimized_xyzin),
                    "gf_geometry_rule": "B and G are built from the optimized xyzin geometry; external Cartesian Hessian coordinates are reported by geometry_check.",
                    "geometry_check": geometry_check,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"optimizer_status: {result.status}")
        print(f"optimizer_converged: {int(result.converged)}")
        print(f"optimizer_summary: {result.summary_path}")
        print(f"optimizer_final_hessian: {result.final_hessian_path}")
        print(f"optimized_xyzin: {optimized_xyzin}")
        print(f"optimize_gf_workflow: {workflow_path}")
        if args.gf_out is not None:
            print(f"gf_report: {args.gf_out}")
        if args.gf_csv_dir is not None:
            print(f"gf_csv_dir: {args.gf_csv_dir}")
        return 0
    if args.command == "link" and args.link_command == "benchmark-optimizer":
        from matrix_link import run_optimizer_validation_benchmark

        report = run_optimizer_validation_benchmark(
            args.run_dir,
            max_steps=args.max_steps,
            include_sonic=args.include_sonic,
        )
        completed = sum(1 for item in report.runs if item.converged)
        print(f"benchmark_runs: {len(report.runs)}")
        print(f"converged: {completed}")
        print(f"json: {report.json_path}")
        print(f"markdown: {report.markdown_path}")
        return 0
    if args.command == "link" and args.link_command == "optimize-chain":
        from matrix_link import optimization_level_from_json, optimize_from_smiles_multilevel

        level_payloads = list(args.level)
        if args.level_file is not None:
            payload = json.loads(args.level_file.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload = payload.get("levels", [])
            if not isinstance(payload, list):
                raise ValueError("--level-file must contain a JSON list or {'levels': [...]}")
            level_payloads.extend(json.dumps(item) for item in payload)
        if not level_payloads:
            raise ValueError("link optimize-chain needs at least one --level or --level-file entry")
        result = optimize_from_smiles_multilevel(
            args.smiles or "",
            run_dir=args.run_dir,
            levels=tuple(optimization_level_from_json(item) for item in level_payloads),
            source_xyz=args.xyz,
            title=args.title,
            charge=args.charge,
            multiplicity=args.multiplicity,
            random_seed=args.random_seed,
        )
        print(f"initial_xyzin: {result.initial_xyzin}")
        print(f"final_xyzin: {result.final_xyzin}")
        print(f"manifest: {result.manifest_path}")
        print(f"report: {result.report_text_path}")
        print(f"report_json: {result.report_json_path}")
        for item in result.results:
            print(
                f"level: {item.summary_path.parent.name} status={item.status} "
                f"steps={len(item.iterations)} qm_evaluations={item.qm_evaluations}"
            )
        return 0
    if args.command == "link" and args.link_command == "report":
        from matrix_link import write_optimization_report

        text_path, json_path = write_optimization_report(
            args.manifest,
            text_path=args.out,
            json_path=args.json_out,
            title=args.title,
            charge=args.charge,
            multiplicity=args.multiplicity,
            initial_geometry_source=args.initial_geometry_source,
        )
        print(f"report: {text_path}")
        print(f"report_json: {json_path}")
        return 0
    return UNHANDLED

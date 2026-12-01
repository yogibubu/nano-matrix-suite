"""Acquisition command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..command_helpers import (
    UNHANDLED,
    _is_link_command,
)

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if _is_link_command(args):
        from matrix_chem import SymmetryThresholds, preprocess_to_enriched_xyz

        result = preprocess_to_enriched_xyz(
            args.source,
            args.output,
            source_kind=args.source_kind,
            symmetry_thresholds=SymmetryThresholds(
                distance_angstrom=args.symmetry_distance,
                inertia_relative=args.symmetry_inertia,
                max_rotation_order=args.max_rotation_order,
            ),
        )
        if args.validate:
            from matrix_chem import write_validation_section

            validation = write_validation_section(args.output)
            print(f"Validated MATRIX molecule: {args.output} ({validation.status})")
        print(
            "Preprocessed ORACLE-import molecule: "
            f"{result.path} ({result.geometry.natoms} atoms, "
            f"PG={result.point_group}, bonds={result.topology_bond_count}, "
            f"rings={result.ring_count})"
        )
        return 0
    if args.command == "link" and args.link_command == "prepare":
        from matrix_link import prepare_link_section

        section = prepare_link_section(
            args.xyzin,
            run_dir=args.run_dir,
            engine_command=args.engine_command,
            coordinate_model=args.coordinate_model,
            active_space=args.active_space,
            max_steps=args.max_steps,
            trust_radius=args.trust_radius,
            gradient_tolerance=args.gradient_tolerance,
            step_tolerance=args.step_tolerance,
            energy_tolerance=args.energy_tolerance,
            energy_unit=args.energy_unit,
            gradient_unit=args.gradient_unit,
            external_protocol=args.external_protocol,
        )
        print(f"Updated #LINK: {args.xyzin}")
        print(f"manifest: {section.manifest_path}")
        print(f"run_dir: {section.run_dir}")
        print(f"coordinate_model: {section.coordinate_model}")
        print(f"engine_command: {section.engine_command}")
        return 0
    if args.command == "link" and args.link_command == "status":
        from matrix_link import link_section_summary_lines, read_link_section

        print("\n".join(link_section_summary_lines(read_link_section(args.xyzin))))
        return 0
    if args.command == "link" and args.link_command == "driver-run":
        from matrix_link import (
            QMScanBackend,
            active_variable_contract_from_file,
            coordinate_model_from_xyzin,
            run_external_driver_loop,
        )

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
                force_field=args.force_field,
                zaff_library=args.zaff_library,
                timeout=args.timeout,
                extra_args=tuple(args.extra_arg),
            )
        calculator_backends = {}
        for record in args.calculator_profile:
            calculator_id, separator, backend_name = record.partition("=")
            calculator_id = calculator_id.strip()
            backend_name = backend_name.strip()
            if not separator or not calculator_id or not backend_name:
                raise ValueError("--calculator-profile must have the form ID=BACKEND")
            if calculator_id in calculator_backends or calculator_id == "link-default":
                raise ValueError(f"duplicate or reserved calculator profile: {calculator_id}")
            calculator_backends[calculator_id] = QMScanBackend(
                name=backend_name,
                route=args.route,
                method=args.method,
                basis=args.basis,
                charge=args.charge,
                multiplicity=args.multiplicity,
                timeout=args.timeout,
                extra_args=tuple(args.extra_arg),
                force_field=args.force_field,
                zaff_library=args.zaff_library,
            )
        calculator_commands = {}
        for record in args.calculator_command:
            calculator_id, separator, command = record.partition("=")
            calculator_id = calculator_id.strip()
            command = command.strip()
            if not separator or not calculator_id or not command:
                raise ValueError("--calculator-command must have the form ID=COMMAND")
            if (
                calculator_id in calculator_commands
                or calculator_id in calculator_backends
                or calculator_id == "link-default"
            ):
                raise ValueError(f"duplicate or reserved calculator profile: {calculator_id}")
            calculator_commands[calculator_id] = command
        if args.variables and args.coordinate:
            raise ValueError("use either --variables or --coordinate, not both")
        variable_contract = (
            active_variable_contract_from_file(
                args.xyzin,
                args.variables,
                retained_group=args.retained_group,
                pes_exploration=True,
            )
            if args.variables
            else None
        )
        model = (
            variable_contract.model
            if variable_contract is not None
            else coordinate_model_from_xyzin(
                args.xyzin,
                kind="sonic",
                coordinates=tuple(args.coordinate),
                pes_exploration=True,
                retained_group=args.retained_group,
            )
        )
        result = run_external_driver_loop(
            args.xyzin,
            run_dir=args.run_dir,
            driver_command=args.driver_command,
            coordinate_model=model,
            engine_command=args.engine_command,
            backend=backend,
            timeout=args.timeout,
            max_cycles=args.max_cycles,
            batch_workers=args.batch_workers,
            initial_evaluation_owner=args.initial_evaluation_owner,
            initial_properties=tuple(args.property or ("energy",)),
            active_variable_contract=variable_contract,
            calculator_backends=calculator_backends,
            calculator_engine_commands=calculator_commands,
            resume=args.resume,
            run_id=args.run_id,
            retained_group=args.retained_group,
            independent_candidates=args.independent_candidates,
        )
        print(f"status: {result.status}")
        print(f"cycles: {result.cycles}")
        print(f"points: {result.point_count}")
        print(f"completed: {result.completed_point_count}")
        print(f"summary: {result.summary_path}")
        print(f"trace: {result.trace_path}")
        print(f"retained_group: {args.retained_group}")
        return 0 if result.status in {"complete", "completed", "stop"} else 2
    if args.command == "link" and args.link_command == "mock-sentinel":
        from matrix_link.mock_sentinel import main as mock_sentinel_main

        command = [str(args.request), str(args.response), "--mode", args.mode]
        command.extend(("--batch-size", str(args.batch_size)))
        if args.driver_owned:
            command.append("--driver-owned")
        return mock_sentinel_main(command)
    if args.command == "link" and args.link_command == "typed-onic":
        from ..cli import main

        if not args.arguments:
            raise ValueError("link typed-onic needs a self-contained xyzin artifact")
        if "--coordinate-kind" in args.arguments:
            raise ValueError("link typed-onic fixes --coordinate-kind=typed_onic")
        return main(
            [
                "link",
                "optimize",
                *args.arguments,
                "--coordinate-kind",
                "typed_onic",
            ]
        )
    if args.command == "sentinel" and args.sentinel_command == "run":
        from matrix_sentinel import run_protocol_cycle

        run_protocol_cycle(
            args.request,
            args.response,
            args.config,
            state_dir=args.state_dir,
            calculator_id=args.calculator_id,
        )
        return 0
    return UNHANDLED

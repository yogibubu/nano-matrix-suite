"""Backends command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matrix_engines import prepare_external_qm_launch_plan

from ..calculation_authorization import (
    authorize_cli_calculation,
    calculation_resources_from_args,
)
from ..command_helpers import (
    UNHANDLED,
    _print_external_qm_run_result,
    _print_external_qm_status,
    _print_semidiagonal_summary,
    _semidiagonal_summary_dict,
)


def _prepare_external_cli_plan(spec, args: argparse.Namespace):
    resources = calculation_resources_from_args(args)
    plan = prepare_external_qm_launch_plan(
        args.workdir,
        spec,
        executable=args.executable,
        input_path=args.input,
        extra_args=tuple(args.extra_arg),
        resources=resources,
    )
    return resources, plan, authorize_cli_calculation(plan, args)

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "gaussian" and args.gaussian_command == "summary":
        from matrix_gaussian import summarize_gaussian_log

        summary = summarize_gaussian_log(args.log)
        print(f"path: {summary.path}")
        print(f"normal_termination: {int(summary.normal_termination)}")
        print(f"scf_count: {len(summary.scf_energies_hartree)}")
        if summary.scf_energies_hartree:
            print(f"last_scf_hartree: {summary.scf_energies_hartree[-1]:.12g}")
        print(f"standard_orientations: {summary.standard_orientation_count}")
        print(f"input_orientations: {summary.input_orientation_count}")
        print(f"frequencies: {len(summary.frequencies_cm)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "status":
        from matrix_gaussian import gaussian_job_status

        status = gaussian_job_status(args.workdir)
        print(f"status: {status.status}")
        print(f"workdir: {status.workdir}")
        print(f"log: {status.log_path}")
        if status.input_path is not None:
            print(f"input: {status.input_path}")
        if status.pid is not None:
            print(f"pid: {status.pid}")
        print(f"normal_termination: {int(status.normal_termination)}")
        print(f"error_termination: {int(status.error_termination)}")
        print(f"message: {status.message}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "run":
        from matrix_gaussian import prepare_gaussian_launch_plan, run_gaussian_job

        resources = calculation_resources_from_args(args)
        launch_plan = prepare_gaussian_launch_plan(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            resources=resources,
        )
        authorization = authorize_cli_calculation(launch_plan, args)
        if authorization is None:
            return 2

        result = run_gaussian_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            background=args.background,
            timeout=args.timeout,
            resources=resources,
            launch_authorization=authorization,
        )
        print(f"gaussian_input: {result.input_path}")
        print(f"gaussian_log: {result.log_path}")
        if result.pid is not None:
            print(f"pid: {result.pid}")
        if result.exit_code is not None:
            print(f"exit_code: {result.exit_code}")
        if result.success is not None:
            print(f"success: {int(result.success)}")
        print(f"message: {result.message}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "formchk":
        from matrix_gaussian import FORMCHK_EXECUTABLE, formchk_checkpoint

        output = formchk_checkpoint(
            args.chk,
            args.fchk,
            executable=args.executable or FORMCHK_EXECUTABLE,
            timeout=args.timeout,
        )
        print(f"Wrote formatted checkpoint: {output}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "fchk-summary":
        from matrix_gaussian import read_gaussian_fchk_qff

        data = read_gaussian_fchk_qff(args.fchk)
        print(f"path: {args.fchk}")
        print(f"atoms: {len(data.atomic_numbers)}")
        print(f"hessian_lower: {len(data.cartesian_hessian_lower)}")
        print(f"harmonic_frequencies: {len(data.harmonic_frequencies_cm)}")
        print(f"anharmonic_frequencies: {len(data.anharmonic_frequencies_cm)}")
        print(f"anharmonic_e2_values: {len(data.anharmonic_e2)}")
        print(f"normal_mode_values: {len(data.normal_modes)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "semidiagonal-input":
        from matrix_gaussian import write_semidiagonal_cubic_vibrot_gaussian_input

        output = write_semidiagonal_cubic_vibrot_gaussian_input(
            args.output,
            oldchk=args.oldchk,
            route=args.route,
            harmonic_chk=args.harmonic_chk,
            cubic_chk=args.cubic_chk,
            symmetry=args.symmetry,
            xyzin=args.xyzin,
            manifest_path=args.manifest,
            write_manifest=not args.no_manifest,
        )
        print(f"Wrote Gaussian semidiagonal vibrot input: {output}")
        if not args.no_manifest:
            manifest = args.manifest or output.with_suffix(output.suffix + ".manifest.json")
            print(f"manifest: {manifest}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "semidiagonal-summary":
        from matrix_gaussian import compute_deltabvib_from_semidiagonal_cubic_data
        from matrix_gaussian import read_gaussian_semidiagonal_cubic_rovib
        from matrix_gaussian import semidiagonal_cubic_cm

        data = read_gaussian_semidiagonal_cubic_rovib(args.log)
        delta = compute_deltabvib_from_semidiagonal_cubic_data(data)
        cubic_count = len(semidiagonal_cubic_cm(data))
        summary = _semidiagonal_summary_dict(args.log, data, delta, cubic_count)
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            _print_semidiagonal_summary(summary)
        return 0
    if args.command == "gaussian" and args.gaussian_command == "semidiagonal-promote":
        from matrix_gaussian import compute_deltabvib_from_semidiagonal_cubic_data
        from matrix_gaussian import promote_gaussian_rovib_to_xyzin
        from matrix_gaussian import read_gaussian_semidiagonal_cubic_rovib
        from matrix_gaussian import semidiagonal_cubic_cm

        data = read_gaussian_semidiagonal_cubic_rovib(args.log)
        delta = compute_deltabvib_from_semidiagonal_cubic_data(data)
        cubic_count = len(semidiagonal_cubic_cm(data))
        promotion = promote_gaussian_rovib_to_xyzin(args.log, args.xyzin)
        summary = _semidiagonal_summary_dict(args.log, data, delta, cubic_count)
        summary.update(
            {
                "xyzin": str(args.xyzin),
                "wrote_vibrational": promotion.wrote_vibrational,
                "wrote_rotational": promotion.wrote_rotational,
                "wrote_deltabvib": promotion.wrote_deltabvib,
                "wrote_semidiagonal_cubic": promotion.wrote_semidiagonal_cubic,
            }
        )
        if args.json:
            print(json.dumps(summary, indent=2, sort_keys=True))
        else:
            _print_semidiagonal_summary(summary)
            print(f"xyzin: {args.xyzin}")
            print(f"wrote_vibrational: {int(promotion.wrote_vibrational)}")
            print(f"wrote_rotational: {int(promotion.wrote_rotational)}")
            print(f"wrote_deltabvib: {int(promotion.wrote_deltabvib)}")
            print(f"wrote_semidiagonal_cubic: {int(promotion.wrote_semidiagonal_cubic)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "promote-fchk":
        from matrix_gaussian import promote_gaussian_fchk_to_xyzin

        result = promote_gaussian_fchk_to_xyzin(
            args.fchk,
            args.xyzin,
            write_cartesian_hessian=not args.no_cartesian_hessian,
            write_normal_modes=not args.no_normal_modes,
            write_qff=not args.no_qff,
            write_electronic=not args.no_electronic,
            write_orbitals=not args.no_orbitals,
        )
        print(f"Promoted Gaussian FCHK data: {result.fchk_path} -> {result.xyzin}")
        print(f"wrote_cartesian_hessian: {int(result.wrote_cartesian_hessian)}")
        print(f"wrote_normal_modes: {int(result.wrote_normal_modes)}")
        print(f"wrote_qff: {int(result.wrote_qff)}")
        print(f"wrote_electronic: {int(result.wrote_electronic)}")
        print(f"wrote_orbitals: {int(result.wrote_orbitals)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "promote-log-hessian":
        from matrix_gaussian import promote_gaussian_log_hessian_to_xyzin

        result = promote_gaussian_log_hessian_to_xyzin(
            args.log,
            args.xyzin,
            write_normal_modes=not args.no_normal_modes,
        )
        print(f"Promoted Gaussian log Hessian: {result.log_path} -> {result.xyzin}")
        print(f"wrote_cartesian_hessian: {int(result.wrote_cartesian_hessian)}")
        print(f"wrote_normal_modes: {int(result.wrote_normal_modes)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "promote-electronic":
        from matrix_gaussian import promote_gaussian_electronic_log_to_xyzin

        result = promote_gaussian_electronic_log_to_xyzin(
            args.log,
            args.xyzin,
            write_electronic=not args.no_electronic,
            write_transitions=not args.no_transitions,
            orbital_files=tuple(args.orbital_file),
        )
        print(f"Promoted Gaussian electronic data: {result.log_path} -> {result.xyzin}")
        print(f"wrote_electronic: {int(result.wrote_electronic)}")
        print(f"wrote_transitions: {int(result.wrote_transitions)}")
        print(f"wrote_orbitals: {int(result.wrote_orbitals)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "promote-rovib":
        from matrix_gaussian import promote_gaussian_rovib_to_xyzin

        result = promote_gaussian_rovib_to_xyzin(
            args.log,
            args.xyzin,
            write_vibrational=not args.no_vibrational,
            write_rotational=not args.no_rotational,
            write_deltabvib=not args.no_deltabvib,
            write_semidiagonal_cubic=not args.no_semidiagonal_cubic,
            invert_imaginary_modes=not args.no_invert_imaginary,
            exclude_modes=tuple(args.exclude_mode),
        )
        print(f"Promoted Gaussian rovib data: {result.log_path} -> {result.xyzin}")
        print(f"wrote_vibrational: {int(result.wrote_vibrational)}")
        print(f"wrote_rotational: {int(result.wrote_rotational)}")
        print(f"wrote_deltabvib: {int(result.wrote_deltabvib)}")
        print(f"wrote_semidiagonal_cubic: {int(result.wrote_semidiagonal_cubic)}")
        return 0
    if args.command == "gaussian" and args.gaussian_command == "promote-quadrupole":
        from matrix_gaussian import promote_gaussian_quadrupole_properties_to_xyzin

        result = promote_gaussian_quadrupole_properties_to_xyzin(args.log, args.xyzin)
        print(f"Promoted Gaussian quadrupole properties: {result.log_path} -> {result.xyzin}")
        print(f"wrote_properties: {int(result.wrote_properties)}")
        print(f"property_count: {result.property_count}")
        return 0
    if args.command == "molpro" and args.molpro_command == "status":
        from matrix_molpro import molpro_job_status

        status = molpro_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "molpro" and args.molpro_command == "run":
        from matrix_molpro import MOLPRO_SPEC, run_molpro_job

        resources, _plan, authorization = _prepare_external_cli_plan(MOLPRO_SPEC, args)
        if authorization is None:
            return 2

        result = run_molpro_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "molpro" and args.molpro_command == "summary":
        from matrix_molpro import summarize_molpro_output

        summary = summarize_molpro_output(args.output)
        print(f"path: {summary.path}")
        print(f"atoms: {summary.geometry.natoms}")
        print(f"charge: {summary.charge}")
        print(f"multiplicity: {summary.multiplicity}")
        print(f"atomic_coordinate_blocks: {summary.atomic_coordinate_blocks}")
        return 0
    if args.command == "molpro" and args.molpro_command == "promote":
        from matrix_molpro import promote_molpro_output_to_xyzin

        result = promote_molpro_output_to_xyzin(
            args.output,
            args.xyzin,
            symmetry_distance=args.symmetry_distance,
            symmetry_inertia=args.symmetry_inertia,
            max_rotation_order=args.max_rotation_order,
        )
        print(
            "Promoted Molpro output: "
            f"{args.output} -> {result.path} ({result.geometry.natoms} atoms, "
            f"PG={result.point_group}, bonds={result.topology_bond_count}, "
            f"rings={result.ring_count})"
        )
        return 0
    if args.command == "molpro" and args.molpro_command == "promote-quadrupole":
        from matrix_molpro import promote_molpro_quadrupole_properties_to_xyzin

        result = promote_molpro_quadrupole_properties_to_xyzin(
            args.output,
            args.xyzin,
            atom=args.atom,
            isotope=args.isotope or "",
        )
        print(f"Promoted Molpro quadrupole properties: {result.output_path} -> {result.xyzin}")
        print(f"wrote_properties: {int(result.wrote_properties)}")
        print(f"property_count: {result.property_count}")
        return 0
    if args.command == "molpro" and args.molpro_command == "molden":
        from matrix_molpro import promote_molpro_molden_to_xyzin

        result = promote_molpro_molden_to_xyzin(
            args.output,
            args.xyzin,
            molden=args.molden,
        )
        print(f"Registered Molpro Molden file: {result.molden_path} -> {result.xyzin}")
        print(f"wrote_orbitals: {int(result.wrote_orbitals)}")
        return 0
    if args.command == "orca" and args.orca_command == "status":
        from matrix_orca import orca_job_status

        status = orca_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "orca" and args.orca_command == "run":
        from matrix_orca import ORCA_SPEC, run_orca_job

        resources, _plan, authorization = _prepare_external_cli_plan(ORCA_SPEC, args)
        if authorization is None:
            return 2

        result = run_orca_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "orca" and args.orca_command == "summary":
        from matrix_orca import summarize_orca_output

        summary = summarize_orca_output(args.output)
        print(f"path: {summary.path}")
        print(f"atoms: {summary.geometry.natoms}")
        print(f"charge: {summary.charge}")
        print(f"multiplicity: {summary.multiplicity}")
        if summary.final_energy_hartree is not None:
            print(f"final_energy_hartree: {summary.final_energy_hartree:.12g}")
        print(f"frequencies: {len(summary.frequencies_cm)}")
        print(f"cartesian_hessian: {int(summary.cartesian_hessian is not None)}")
        print(f"cartesian_coordinate_blocks: {summary.cartesian_coordinate_blocks}")
        print(f"normal_termination: {int(summary.normal_termination)}")
        return 0
    if args.command == "orca" and args.orca_command == "promote":
        from matrix_orca import promote_orca_output_to_xyzin

        result = promote_orca_output_to_xyzin(
            args.output,
            args.xyzin,
            symmetry_distance=args.symmetry_distance,
            symmetry_inertia=args.symmetry_inertia,
            max_rotation_order=args.max_rotation_order,
        )
        print(f"Promoted ORCA output: {result.output_path} -> {result.xyzin}")
        print(f"wrote_geometry: {int(result.wrote_geometry)}")
        print(f"wrote_cartesian_hessian: {int(result.wrote_cartesian_hessian)}")
        return 0
    if args.command == "orca" and args.orca_command == "promote-quadrupole":
        from matrix_orca import promote_orca_quadrupole_properties_to_xyzin

        result = promote_orca_quadrupole_properties_to_xyzin(args.output, args.xyzin)
        print(f"Promoted ORCA quadrupole properties: {result.output_path} -> {result.xyzin}")
        print(f"wrote_properties: {int(result.wrote_properties)}")
        print(f"property_count: {result.property_count}")
        return 0
    if args.command == "orca" and args.orca_command == "molden":
        from matrix_orca import promote_orca_molden_to_xyzin

        result = promote_orca_molden_to_xyzin(
            args.gbw,
            args.xyzin,
            output=args.output,
            executable=args.executable,
            timeout=args.timeout,
        )
        print(f"Converted ORCA GBW to Molden: {result.gbw_path} -> {result.molden_path}")
        print(f"Registered ORCA Molden file: {result.molden_path} -> {result.xyzin}")
        print(f"wrote_orbitals: {int(result.wrote_orbitals)}")
        return 0
    if args.command == "nwchem" and args.nwchem_command == "status":
        from matrix_link import nwchem_job_status

        status = nwchem_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "nwchem" and args.nwchem_command == "run":
        from matrix_link import NWCHEM_SPEC, run_nwchem_job

        resources, _plan, authorization = _prepare_external_cli_plan(NWCHEM_SPEC, args)
        if authorization is None:
            return 2
        result = run_nwchem_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "mrcc" and args.mrcc_command == "status":
        from matrix_mrcc import mrcc_job_status

        status = mrcc_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "mrcc" and args.mrcc_command == "run":
        from matrix_mrcc import MRCC_SPEC, run_mrcc_job

        resources, _plan, authorization = _prepare_external_cli_plan(MRCC_SPEC, args)
        if authorization is None:
            return 2

        result = run_mrcc_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "mrcc" and args.mrcc_command == "summary":
        from matrix_mrcc import summarize_mrcc_output

        summary = summarize_mrcc_output(args.output)
        print(f"path: {summary.path}")
        print(f"atoms: {summary.geometry.natoms}")
        print(f"charge: {summary.charge}")
        print(f"multiplicity: {summary.multiplicity}")
        print(f"cartesian_coordinate_blocks: {summary.cartesian_coordinate_blocks}")
        print(f"frequencies: {len(summary.frequencies_cm)}")
        print(f"cartesian_hessian: {int(summary.cartesian_hessian is not None)}")
        return 0
    if args.command == "mrcc" and args.mrcc_command == "promote":
        from matrix_mrcc import promote_mrcc_output_to_xyzin

        result = promote_mrcc_output_to_xyzin(
            args.output,
            args.xyzin,
            symmetry_distance=args.symmetry_distance,
            symmetry_inertia=args.symmetry_inertia,
            max_rotation_order=args.max_rotation_order,
        )
        print(
            "Promoted MRCC output: "
            f"{args.output} -> {result.path} ({result.geometry.natoms} atoms, "
            f"PG={result.point_group}, bonds={result.topology_bond_count}, "
            f"rings={result.ring_count})"
        )
        return 0
    if args.command == "cfour" and args.cfour_command == "status":
        from matrix_cfour import cfour_job_status

        status = cfour_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "cfour" and args.cfour_command == "run":
        from matrix_cfour import CFOUR_SPEC, run_cfour_job

        resources, _plan, authorization = _prepare_external_cli_plan(CFOUR_SPEC, args)
        if authorization is None:
            return 2

        result = run_cfour_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "xtb" and args.xtb_command == "status":
        from matrix_xtb import xtb_job_status

        status = xtb_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "xtb" and args.xtb_command == "run":
        from matrix_xtb import XTB_SPEC, run_xtb_job

        resources, _plan, authorization = _prepare_external_cli_plan(XTB_SPEC, args)
        if authorization is None:
            return 2

        result = run_xtb_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "xtb" and args.xtb_command == "summary":
        from matrix_xtb import summarize_xtb_output

        summary = summarize_xtb_output(args.output, geometry=args.geometry)
        print(f"path: {summary.path}")
        print(f"atoms: {summary.geometry.natoms}")
        print(f"charge: {summary.charge}")
        print(f"multiplicity: {summary.multiplicity}")
        if summary.final_energy_hartree is not None:
            print(f"final_energy_hartree: {summary.final_energy_hartree:.12g}")
        if summary.gradient_norm_hartree_per_bohr is not None:
            print(f"gradient_norm_hartree_per_bohr: {summary.gradient_norm_hartree_per_bohr:.12g}")
        if summary.homo_lumo_gap_ev is not None:
            print(f"homo_lumo_gap_ev: {summary.homo_lumo_gap_ev:.12g}")
        print(f"normal_termination: {int(summary.normal_termination)}")
        return 0
    if args.command == "pyscf" and args.pyscf_command == "status":
        from matrix_pyscf import pyscf_job_status

        status = pyscf_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "pyscf" and args.pyscf_command == "run":
        from matrix_pyscf import PYSCF_SPEC, run_pyscf_job

        resources, _plan, authorization = _prepare_external_cli_plan(PYSCF_SPEC, args)
        if authorization is None:
            return 2

        result = run_pyscf_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "pyscf" and args.pyscf_command == "summary":
        from matrix_pyscf import summarize_pyscf_output

        summary = summarize_pyscf_output(args.output)
        print(f"path: {summary.path}")
        print(f"atoms: {summary.geometry.natoms if summary.geometry is not None else 0}")
        print(f"charge: {summary.charge}")
        print(f"multiplicity: {summary.multiplicity}")
        print(f"method: {summary.method}")
        print(f"basis: {summary.basis}")
        if summary.final_energy_hartree is not None:
            print(f"final_energy_hartree: {summary.final_energy_hartree:.12g}")
        print(f"gradient: {int(summary.gradient_hartree_per_bohr is not None)}")
        print(f"converged: {int(summary.converged)}")
        print(f"normal_termination: {int(summary.normal_termination)}")
        return 0
    if args.command == "et" and args.et_command == "status":
        from matrix_et import et_job_status

        status = et_job_status(
            args.workdir,
            input_path=args.input,
            output_path=args.output,
        )
        _print_external_qm_status(status)
        return 0
    if args.command == "et" and args.et_command == "run":
        from matrix_et import ET_SPEC, run_et_job

        resources, _plan, authorization = _prepare_external_cli_plan(ET_SPEC, args)
        if authorization is None:
            return 2

        result = run_et_job(
            args.workdir,
            executable=args.executable,
            input_path=args.input,
            output_path=args.output,
            background=args.background,
            timeout=args.timeout,
            extra_args=tuple(args.extra_arg),
            resources=resources,
            launch_authorization=authorization,
        )
        _print_external_qm_run_result(result)
        return 0
    if args.command == "lcb25" and args.lcb25_command == "fetch":
        from matrix_link import sync_lcb25_library

        manifest = sync_lcb25_library(args.root, datasets=args.dataset, force=args.force)
        print(f"Synced LCB25 library: {manifest}")
        return 0
    if args.command == "lcb25" and args.lcb25_command == "list":
        from matrix_link import lcb25_geometry_paths

        geometries = lcb25_geometry_paths(args.root, dataset=args.dataset)
        if args.json:
            print(
                json.dumps(
                    {
                        "schema": "matrix.lcb25.selection.v1",
                        "cache_root": str(args.root.expanduser().resolve()),
                        "dataset": args.dataset,
                        "geometries": [
                            {
                                "name": path.stem,
                                "path": str(path),
                            }
                            for path in geometries
                        ],
                    },
                    indent=2,
                )
            )
        else:
            print("\n".join(path.stem for path in geometries))
        return 0
    if args.command == "lcb25" and args.lcb25_command == "resolve":
        from matrix_link import resolve_lcb25_geometry

        print(resolve_lcb25_geometry(args.root, args.identifier, dataset=args.dataset))
        return 0
    return UNHANDLED

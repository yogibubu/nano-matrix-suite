"""TRINITY spectroscopy command dispatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..command_helpers import UNHANDLED


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == 'trinity' and args.trinity_command == 'transition-state':
        from matrix_trinity import run_transition_state_workflow
        result = run_transition_state_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(f'TRINITY local transition-state normal form: {args.out}')
        return 0
    if ((args.command=='sati' and args.sati_command=='hdcpt2') or
            (args.command=='trinity' and args.trinity_command=='hdcpt2')):
        from matrix_trinity import run_esalc_hdc_workflow
        configuration=json.loads(args.configuration.read_text())
        expected='matrix.'+args.command+'.esalc_hdc_request.v1'
        if configuration.get('schema')!=expected:
            parser.error(f'{args.command} hdcpt2 requires its corresponding request schema')
        result=run_esalc_hdc_workflow(configuration)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'{args.command.upper()} HDC Hamiltonian-completion result: {args.out}')
        return 0
    if args.command=='sati' and args.sati_command=='vpt2':
        from matrix_trinity import run_esalc_vpt2_vibronic_workflow
        result=run_esalc_vpt2_vibronic_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'SATI nonresonant VPT2 result: {args.out}')
        return 0
    if args.command=='sati' and args.sati_command=='optical':
        from matrix_trinity import run_esalc_optical_workflow
        result=run_esalc_optical_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'SATI optical result: {args.out}')
        return 0
    if args.command=='sati' and args.sati_command=='raman':
        from matrix_trinity import run_esalc_resonance_raman_workflow
        result=run_esalc_resonance_raman_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f'SATI resonance Raman result: {args.out}')
        return 0
    if (args.command == 'trinity' and args.trinity_command == 'vibronic') or (args.command == 'sati' and args.sati_command == 'vibronic'):
        from matrix_trinity import run_esalc_vibronic_workflow
        result=run_esalc_vibronic_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(f"{args.command.upper()} ESALC vibronic result: {args.out}")
        return 0 if result['status']=='internal_checks_passed' else 2
    if args.command != "trinity" or args.trinity_command != "ir-from-fchk":
        return UNHANDLED

    from matrix_trinity import dipole_surface_and_ir_from_gaussian_fchk

    result = dipole_surface_and_ir_from_gaussian_fchk(
        args.fchk,
        displacement=args.displacement,
        symmetry_tolerance=args.symmetry_tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.surface_output is not None:
        args.surface_output.parent.mkdir(parents=True, exist_ok=True)
        args.surface_output.write_text(
            json.dumps(result.property_surface.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(args.output)
    for label, frequency, intensity in zip(
        result.mode_labels,
        result.frequencies_cm1,
        result.intensities_km_mol,
        strict=True,
    ):
        print(f"{label} {frequency:12.4f} cm-1 {intensity:12.6f} km mol-1")
    return 0

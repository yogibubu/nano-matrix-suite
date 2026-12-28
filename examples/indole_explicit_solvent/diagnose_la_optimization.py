#!/usr/bin/env python3
"""Read-only diagnosis of the native La optimization already running on Oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket

import numpy as np

BOHR_ANGSTROM = .529177210903


def native_table(text, marker, atoms=16):
    tail = (text.split(marker)[-1] if marker else text).splitlines()
    rows = []
    for line in tail:
        fields = line.split()
        if len(fields) >= 5 and fields[0].isdigit() and fields[1].isdigit():
            if int(fields[0]) != len(rows)+1:
                if rows:
                    break
                continue
            rows.append([float(x) for x in fields[-3:]])
            if len(rows) == atoms:
                return np.array(rows)
    return None


def records(text):
    result = []
    for block in text.split('Input orientation:')[1:]:
        coordinates = native_table(block, '', atoms=16)
        energy = re.findall(r'Total Energy, E\(CIS/TDA\)\s*=\s*([-0-9.]+)', block)
        scf = re.findall(r'SCF Done:.*?=\s*([-0-9.]+).*?after\s+(\d+) cycles', block)
        steps = re.findall(r'Step number\s+(\d+) out of', block)
        if coordinates is None or not energy or not steps or 'Forces (Hartrees/Bohr)' not in block:
            continue
        forces = native_table(block, 'Forces (Hartrees/Bohr)')
        if forces is None:
            continue
        excited = re.findall(r'Excited State\s+(\d+):.*?\s([0-9.]+) eV.*?f=\s*([0-9.]+)', block)
        states = {root:dict(energy_ev=float(e), oscillator_strength=float(f)) for root,e,f in excited}
        if set(states) != {'1','2','3','4'}:
            raise ValueError('complete four-root printed state summary required')
        internal = re.findall(r'Maximum Force\s+([0-9.]+)\s+([0-9.]+)', block)
        rms = re.findall(r'RMS\s+Force\s+([0-9.]+)\s+([0-9.]+)', block)
        item = dict(step=int(steps[-1]), energy_hartree=float(energy[-1]),
            scf_energy_hartree=float(scf[-1][0]), scf_cycles=int(scf[-1][1]),
            coordinates_angstrom=coordinates.tolist(), forces_hartree_per_bohr=forces.tolist(),
            maximum_internal_force=float(internal[-1][0]), maximum_force_threshold=float(internal[-1][1]),
            rms_internal_force=float(rms[-1][0]), rms_force_threshold=float(rms[-1][1]),
            states=states,
            root1_printed_character=re.findall(r'\d+\s*->\s*\d+\s+[-0-9.]+',
                block.split('Excited State   1:')[-1].split('This state for optimization')[0]),
            steepest_descent='Steepest descent instead of Quadratic search' in block,
            energy_rise='Energy rises -- skip Quadratic/GDIIS search' in block,
            line_search_no_minimum='Skip linear search -- no minimum in search direction' in block)
        result.append(item)
    return result


def work_check(a, b):
    displacement = (np.array(b['coordinates_angstrom'])-a['coordinates_angstrom'])/BOHR_ANGSTROM
    force = .5*(np.array(a['forces_hartree_per_bohr'])+b['forces_hartree_per_bohr'])
    predicted = -float(np.sum(force*displacement))
    actual = b['energy_hartree']-a['energy_hartree']
    # Native coordinates have six printed decimals, forces nine; energies nine.
    rounding_bound = float(np.sum(abs(force))*1e-6/BOHR_ANGSTROM
        +np.sum(abs(displacement))*5e-10+1e-9)
    return dict(from_step=a['step'], to_step=b['step'],
        actual_energy_change_hartree=actual, trapezoid_gradient_work_hartree=predicted,
        energy_minus_work_hartree=actual-predicted,
        print_rounding_bound_hartree=rounding_bound,
        max_displacement_angstrom=float(abs(displacement).max()*BOHR_ANGSTROM))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('diagnostic must run on verified Oracle')
    raw = args.log.read_bytes()
    text = raw.decode()
    points = records(text)
    if len(points) < 12:
        raise ValueError('insufficient completed native optimization points')
    tail = points[-20:]
    periodicity = []
    for lag in range(1,9):
        pairs = list(zip(tail[:-lag], tail[lag:]))
        periodicity.append(dict(lag=lag,
            max_energy_difference_hartree=max(abs(a['energy_hartree']-b['energy_hartree']) for a,b in pairs),
            max_coordinate_difference_angstrom=max(float(np.max(abs(np.array(a['coordinates_angstrom'])-b['coordinates_angstrom']))) for a,b in pairs)))
    report = dict(source=str(args.log), source_prefix_sha256=hashlib.sha256(raw).hexdigest(),
        source_prefix_bytes=len(raw), completed_gradient_evaluations=len(points),
        ongoing_step=max(map(int,re.findall(r'Step number\s+(\d+)',text))),
        last20=tail, tail_periodicity=periodicity,
        last_work_checks=[work_check(a,b) for a,b in zip(tail[:-1],tail[1:])],
        minimum_root1_root2_gap_ev=min(x['states']['2']['energy_ev']-x['states']['1']['energy_ev'] for x in tail),
        printed_amplitudes_are_not_full_wavefunction_identity=True,
        method_unchanged=True, new_electronic_jobs=0)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ['completed_gradient_evaluations','ongoing_step','tail_periodicity','minimum_root1_root2_gap_ev']},indent=2))
    print('Last work checks',json.dumps(report['last_work_checks'][-5:],indent=2))


if __name__ == '__main__':
    main()

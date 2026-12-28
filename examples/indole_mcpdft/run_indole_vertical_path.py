"""One S0-relaxed path for vertical indole vibronic models, using LINK/GDV.

No excited-state geometry optimization and no automatic acquisition refinement.
The saved path is the only geometry source for subsequent vertical TDA points.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from matrix_core import atomic_json_write
from matrix_link.qim_optimizer import build_qim_contract_from_transition_state, optimize_constrained_qim, write_constrained_qim_result
from matrix_link.point_calculators import GaussianPointCalculator
from matrix_link.scan import QMScanBackend
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data

BOHR_TO_ANGSTROM = .529177210903


class BoundedGroundCalculator:
    def __init__(self, calculator, reference, contract, plan, counter_path):
        self.calculator = calculator
        self.reference = np.asarray(reference).ravel()
        self.direction = np.asarray(contract.cartesian_direction)
        self.masses = np.asarray(contract.cartesian_masses)
        self.q_values = np.asarray(contract.points)
        self.plan = plan
        self.counter_path = counter_path
        self.counts = json.loads(counter_path.read_text()) if counter_path.exists() else {}

    def evaluate(self, coordinates):
        q = float(((np.asarray(coordinates).ravel()-self.reference)*self.masses) @ self.direction)
        index = int(np.argmin(abs(self.q_values-q)))
        if abs(self.q_values[index]-q) > 1e-7:
            raise ValueError('Geometry is outside the frozen Q amplitudes')
        key = str(index)
        if self.counts.get(key, 0) >= self.plan['maximum_electronic_gradient_evaluations_per_profile_point']:
            raise RuntimeError('Frozen per-point electronic budget exhausted; no automatic extension')
        if sum(self.counts.values()) >= self.plan['maximum_electronic_gradient_evaluations_total']:
            raise RuntimeError('Frozen total electronic gradient budget exhausted')
        # Reserve before launch, so interruption cannot silently replenish the
        # electronic budget. Cached evaluations are conservatively counted too.
        self.counts[key] = self.counts.get(key, 0)+1
        atomic_json_write(self.counter_path, self.counts)
        return self.calculator.evaluate(coordinates)


def acquire(plan_path, exports, output, basis, executable):
    plan = json.loads(plan_path.read_text())
    if plan['status'] != 'AUTHORIZED_SHARED_S0_VERTICAL_PATH':
        raise ValueError('An authorized shared-S0 acquisition plan is required')
    if socket.gethostname() != 'oracle.sns.it':
        raise RuntimeError('This acquisition is authorized on Oracle only')
    if (plan['relaxation_state'] != 'S0' or not plan['shared_geometry_for_all_states']
            or plan['excited_state_optimizations'] != 0):
        raise ValueError('Vertical models must use the single S0-relaxed path')
    output.mkdir(parents=True, exist_ok=True)
    initial = read_gaussian_vibronic_data(exports/'S0.fchk')
    source = read_gaussian_vibronic_data(exports/'Lb_planar.fchk')
    for name, field in [('S0', initial), ('Lb_planar', source)]:
        if field['sha256'] != plan['source_hashes'][name]:
            raise ValueError('Source force field differs from the frozen plan')
    source = align_gaussian_vibronic_data(source, initial)
    q_values = plan['Q_values_angstrom_sqrt_amu']
    contract = build_qim_contract_from_transition_state(source['hessian_hartree_per_bohr2'],
        source['masses_amu'], q_values,
        reference_coordinates_angstrom=source['coordinates_bohr']*BOHR_TO_ANGSTROM)
    modes = cartesian_normal_modes_from_hessian(initial['hessian_hartree_per_bohr2'],
        initial['masses_amu'], initial['coordinates_bohr'])
    u = modes.mass_weighted_modes.reshape(42, -1).T
    masses = np.repeat(initial['masses_amu'], 3)
    direction = np.asarray(contract.cartesian_direction)*np.sqrt(masses)
    projected = u @ (u.T @ direction)
    projection_norm = float(np.linalg.norm(projected))
    projected /= projection_norm
    contract = replace(contract, cartesian_direction=tuple(projected/np.sqrt(masses)))
    reference = initial['coordinates_bohr']*BOHR_TO_ANGSTROM
    backend = QMScanBackend(name='gdv', method='PBEPBE', basis_file=basis,
        route='#p PBEPBE/Gen 5D 7F IOp(3/76=0800002000) SCF=(Conver=10,MaxCycle=100) Int=UltraFine CPHF=(Grid=UltraFine)',
        processors=plan['threads_per_job'], memory_gb=plan['memory_GB_per_job'],
        executable=executable, gradient_mode='analytic', electronic_state=0)
    elements = tuple(['N']+['C']*8+['H']*7)
    calculator = GaussianPointCalculator(backend, elements, output/'ground_evaluations')
    bounded = BoundedGroundCalculator(calculator, reference, contract, plan, output/'electronic_budget.json')
    atomic_json_write(output/'path_contract.json', dict(contract=contract.to_dict(),
        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        source_mode_projection_norm=projection_norm, geometry_reference='S0', relaxation_state='S0',
        excited_state_optimizations=0, source_hashes=plan['source_hashes']))
    result = optimize_constrained_qim(bounded, reference, contract,
        max_iterations=plan['optimization_max_iterations'],
        gradient_tolerance=plan['transverse_gradient_tolerance_native'],
        checkpoint_path=output/'S0_path_checkpoint.json')
    write_constrained_qim_result(output/'S0_relaxed_path.json', result)
    print('S0 path complete:', len(result.points), 'qualified geometries', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--exports', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--basis', type=Path, required=True)
    p.add_argument('--gdv', required=True)
    a = p.parse_args()
    acquire(a.plan.resolve(), a.exports.resolve(), a.output.resolve(), a.basis.resolve(), a.gdv)


if __name__ == '__main__':
    main()

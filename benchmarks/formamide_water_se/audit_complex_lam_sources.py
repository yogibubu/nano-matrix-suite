"""Inventory hydrate E/G/H and dipole archives before a coupled LAM acquisition.

The four physical primitive gradients diagnose a tangent subspace only; they
do not replace the native ORACLE/SMITH chart used by the production DVR/fit.
No electronic or nuclear-motion job is launched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Use a verified remote compute host')
    from matrix_gaussian import read_gaussian_fchk, lower_to_symmetric
    from matrix_qm import cartesian_normal_modes_from_hessian
    from matrix_smith.coordinate_kernel.primitives import Primitive
    from matrix_smith.coordinate_kernel.pipeline import b_matrix_analytic

    report = dict(host=os.uname().nodename, new_QM=0, final_DeltaVib_ready=False,
                  scope='Source inventory and local four-coordinate tangent audit', isomers={})
    for label, water_atoms in [('Ib', (0, 1, 7, 8)), ('Ic', (0, 2, 7, 8))]:
        root = args.source / label
        paths = sorted(root.glob('*/state.fchk'))
        records = []
        for path in paths:
            if not (path.parent / 'harmonic_audit.json').exists():
                continue
            data = read_gaussian_fchk(path)
            if list(data.atomic_numbers) != [6, 8, 7, 1, 1, 1, 1, 8, 1]:
                raise ValueError('Source atom identity mismatch: ' + str(path))
            x = np.array(data.cartesian_coordinates_bohr) * .529177210903
            mass = np.array(data.masses_amu)
            modes = cartesian_normal_modes_from_hessian(
                lower_to_symmetric(data.cartesian_hessian_lower), mass,
                data.cartesian_coordinates_bohr)
            freq = np.array(modes.frequencies_cm)
            primitives = [Primitive('dihedral', atoms) for atoms in
                          [(1, 0, 2, 4), (1, 0, 2, 5), (2, 1, 0, 3), water_atoms]]
            B = b_matrix_analytic(primitives, x)
            tangent = np.array(modes.mass_weighted_modes).reshape(21, 27)
            W = (B / np.repeat(np.sqrt(mass), 3)) @ tangent.T
            _, singular, vt = np.linalg.svd(W, full_matrices=True)
            if singular[-1] < 1e-8:
                raise ValueError('Dependent physical active coordinates: ' + str(path))
            bath = vt[4:].T
            h = bath.T @ np.diag(freq * np.abs(freq)) @ bath
            eigen = np.linalg.eigvalsh(h)
            n = np.cross(x[1]-x[0], x[2]-x[0]); n /= np.linalg.norm(n)
            heights = (x-x[0]) @ n
            records.append(dict(
                path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frequencies_cm=freq.tolist(), imaginary_count=int(sum(freq < 0)),
                physical_active_dihedrals_one_based=[[i+1 for i in p.atoms] for p in primitives],
                active_rank=4, active_condition=float(singular[0]/singular[-1]),
                active_mode_projection=np.sum(vt[:4]**2, axis=0).tolist(),
                complementary_bath_frequencies_cm=(np.sign(eigen)*np.sqrt(abs(eigen))).tolist(),
                complementary_bath_positive=bool(eigen.min() > 0),
                atom_heights_above_FAM_plane_A=heights.tolist(),
                FAM_max_height_A=float(abs(heights[:6]).max()),
                dipole_available=getattr(data, 'dipole_moment_au', None) is not None,
                dipole_derivatives_available=getattr(data, 'dipole_derivatives_au_per_bohr', None) is not None))
        points = json.loads((root/'torsion_points.json').read_text())
        report['isomers'][label] = dict(
            references=records, existing_water_path_points=len(points),
            existing_water_path_degrees=[p['phi_deg'] for p in points],
            local_well_VPT2=json.loads((root/'VPT2_deltavib.json').read_text()),
            four_dimensional_off_reference_EGH_available=False,
            missing='Validated coupled intrinsic-H/water potential and transverse response; matched rotational counterterm',
            experimental_fit='Parent B,C with experimental substate constraints; A is not an independent precise structural observation',
            reference_policy='PCS4 and NERD native symmetry; preserve the noncoplanar water hydrogens in Ic')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

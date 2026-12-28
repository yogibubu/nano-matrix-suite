"""Freeze four S2 TDA E/G/H points; no electronic acquisition here."""
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from matrix_dvr.analytic_fit_policy import validate_sample_plan, POLICY_ID
from matrix_gaussian.fchk import read_gaussian_fchk


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    root = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
    if (root/'request.json').exists():
        raise RuntimeError('Existing frozen plan must be preserved')
    validate_sample_plan(sample_count=5, sample_budget=5)
    source = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_B3LYP_20261028/4pyrone_S2_TDA_B3LYP_opt_freq.fchk')
    reference = read_gaussian_fchk(source)
    if np.any(reference.harmonic_frequencies_cm <= 0):
        raise ValueError('Qualified real-frequency TDA minimum required')
    xyz = reference.cartesian_coordinates_bohr*.529177210903
    heavy = xyz[reference.atomic_numbers > 1]
    center = heavy.mean(axis=0)
    _, _, vh = np.linalg.svd(heavy-center)
    normal = vh[-1]
    deviation = ((xyz-center)@normal)[:, None]*normal
    planar = xyz-deviation
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/'path.npz', minimum_angstrom=xyz, planar_projection_angstrom=planar,
                        displacement_angstrom=deviation, plane_normal=normal)
    route = '#p B3LYP/6-31+G(d) TDA=(Singlets,Root=2) Freq'
    jobs = []
    # No TDA planar observation exists: spend one of the four points at t=0.
    for name, t in [('mirror', -1.), ('planar', 0.), ('inner', .5), ('outer', 1.5)]:
        directory = root/name
        directory.mkdir()
        geometry = planar+t*deviation
        lines = ['%chk=point.chk', '%mem=128GB', '%nprocshared=32', route, '',
                 f'4-pyrone S2 TDA frozen path t={t}; no optimization', '', '0 1']
        lines += [str(z)+' '+' '.join(f'{v:.12f}' for v in row)
                  for z, row in zip(reference.atomic_numbers, geometry)]
        path = directory/'gauin.gjf'
        path.write_text('\n'.join(lines)+'\n\n')
        jobs.append(dict(name=name, t=t, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    request = dict(schema='matrix.pyrone.s2.tda.frozen_path.v1', status='approved',
        user_request='User authorized four bounded path points, selected TDA consistently with S1, authorized exact TDA model, then instructed proceed with calculations on 28 October 2026',
        route=route, additional_electronic_points=4, sample_budget=5,
        existing_points=['qualified TDA S2 nonplanar minimum t=1'],
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        protocol_id=POLICY_ID, memory_gb=128, threads=32, maximum_concurrent_jobs=1,
        path='fixed best-fit plane projection of all atoms from relaxed TDA minimum',
        planar_point_is_optimized_saddle=False, TD_samples_used_as_TDA_targets=False,
        dense_QM_grid=False, automatic_electronic_refinement=False,
        selection='out-of-plane potential and analytic Hessian variation; nonlinear coupling ranking pending',
        jobs=jobs)
    (root/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    print(json.dumps(request, indent=2), flush=True)


if __name__ == '__main__':
    main()

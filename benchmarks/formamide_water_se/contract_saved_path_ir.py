"""IR matrix elements on a saved one-coordinate DVR and an analytic dipole.

Reuses the saved Hamiltonian, or recovers its missing wavevectors for a new
property request. All electronic observations are archived FCHK dipoles.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('points', 'path', 'surface', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--states', type=Path)
    p.add_argument('--symmetry', choices=('reflection', 'exchange'), required=True)
    p.add_argument('--degree', type=int, default=2)
    p.add_argument('--state-count', type=int, default=40)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified remote compute host required')
    from scipy.interpolate import CubicSpline
    from matrix_gaussian import read_gaussian_fchk
    from matrix_rovib.lam_rotation import read_lam_rotation_surface, solve_lam_basis
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    a.output.mkdir(parents=True, exist_ok=True)
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    points = json.loads(a.points.read_text())
    surface = read_lam_rotation_surface(a.surface)
    request = dict(symmetry=a.symmetry, degree=a.degree, new_QM=0,
        sources={k:sha(getattr(a, k)) for k in ('points', 'path', 'surface')},
        point_fchk_sha256={row['fchk']:sha(row['fchk']) for row in points},
        driver_sha256=sha(__file__), state_count=a.state_count,
        states_sha256=None if a.states is None else sha(a.states),
        scope='Saved one-path Hamiltonian and analytic electronic dipole; no intrinsic-H/fast-mode combination bands')
    if (a.output/'request.json').exists() and json.loads((a.output/'request.json').read_text()) != request:
        raise ValueError('Immutable path-IR request changed')
    (a.output/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    path = np.load(a.path)
    if 'q_knots_rad' in path:
        knots, xyz = path['q_knots_rad'], path['geometry_knots_A']
        spline = CubicSpline(knots, xyz, axis=0)
    else:
        knots, xyz = path['phi_rad'], path['coordinates_A']
        spline = CubicSpline(knots, xyz, axis=0, bc_type='periodic')
    def target(q):
        if a.symmetry == 'exchange':q = (q-knots[0]) % (2*np.pi)+knots[0]
        return spline(q)
    observations, angles, alignment = [], [], []
    for row in points:
        data = read_gaussian_fchk(Path(row['fchk']))
        mass = np.asarray(data.masses_amu)
        old = data.cartesian_coordinates_bohr*.529177210903
        new = target(row['q_rad'])
        old -= np.average(old, axis=0, weights=mass)
        new -= np.average(new, axis=0, weights=mass)
        u, _, vt = np.linalg.svd((old*mass[:, None]).T@new)
        rotation = u@np.diag([1., 1., np.linalg.det(u@vt)])@vt
        error = float(np.sqrt(np.mean((old@rotation-new)**2)))
        if error > .01:raise ValueError('Electronic point differs from the saved physical path')
        observations.append(data.dipole_moment_au@rotation)
        angles.append(row['q_rad']);alignment.append(error)
    angles, observations = np.array(angles), np.array(observations)
    q = np.asarray(surface.coordinates[0])
    def design(theta, component):
        if a.symmetry == 'reflection':
            if component == 2:return np.stack([np.sin(k*theta) for k in range(1, a.degree+1)], axis=-1)
            return np.stack([np.cos(k*theta) for k in range(a.degree+1)], axis=-1)
        return np.stack([np.ones_like(theta)]+[fn(2*k*theta) for fn in (np.cos, np.sin)
            for k in range(1, a.degree+1)], axis=-1)
    mu = np.empty((len(q), 3)); coefficients = []; residuals = []; loo = []
    for c in range(3):
        X = design(angles, c)
        if np.linalg.matrix_rank(X) < X.shape[1]:raise ValueError('Unidentified analytic dipole fit')
        co = np.linalg.lstsq(X, observations[:, c], rcond=None)[0]
        mu[:, c] = design(q, c)@co;coefficients.append(co.tolist())
        residuals.append(float(np.max(abs(X@co-observations[:, c]))))
        validation = []
        for i in range(len(X)):
            idx = np.arange(len(X)) != i
            if np.linalg.matrix_rank(X[idx]) == X.shape[1]:
                co_i = np.linalg.lstsq(X[idx], observations[idx, c], rcond=None)[0]
                validation.append(float(X[i]@co_i-observations[i, c]))
        loo.append(max(map(abs, validation), default=None))
    checkpoint = a.output/'states.npz'
    if a.states is not None:
        states = np.load(a.states)
        if len(q) != len(states['q']) or np.max(abs(q-states['q'])) > 1e-8:
            raise ValueError('Saved state quadrature differs from its surface')
        energies, vectors, sectors = states['energies_MHz'], states['vectors'], states['symmetry_sectors']
    elif checkpoint.exists():
        states = np.load(checkpoint)
        energies, vectors, sectors = states['energies_MHz'], states['vectors'], states['symmetry_sectors']
    else:
        print('Recovering missing wavevectors for the archived Hamiltonian', flush=True)
        result = solve_lam_basis(surface, state_count=a.state_count)
        energies, vectors, sectors = result.energies_MHz, result.vectors, result.symmetry_sectors
        np.savez_compressed(checkpoint, energies_MHz=energies, vectors=vectors, symmetry_sectors=sectors, q=q)
    if np.max(abs(vectors.conj().T@vectors-np.eye(vectors.shape[1]))) > 1e-7:
        raise ValueError('DVR vectors are not normalized on the saved quadrature')
    lines = []
    initials = [0] if a.symmetry == 'reflection' else [int(np.flatnonzero(sectors == s)[0]) for s in np.unique(sectors)]
    for initial in initials:
        moments = np.einsum('p,pc,pn->nc', vectors[:, initial].conj(), mu, vectors)
        for final in range(initial+1, len(energies)):
            gap = float((energies[final]-energies[initial])/29979.2458)
            strength = float(np.sum(abs(moments[final])**2))
            forbidden = a.symmetry == 'exchange' and sectors[final] != sectors[initial]
            if forbidden and strength > 1e-12:
                raise ValueError('Water-exchange dipole selection rule failed')
            lines.append(dict(initial=initial, final=final, initial_sector=int(sectors[initial]),
                final_sector=int(sectors[final]), frequency_cm=gap, strength_au2=strength,
                intensity_km_mol=IR_TRANSITION_FACTOR*gap*strength,
                exchange_forbidden=bool(forbidden)))
    np.savez_compressed(a.output/'dipole_surface.npz', q_rad=q, dipole_au=mu,
        source_q_rad=angles, source_dipole_au=observations)
    report = dict(request=request, fit_coefficients=coefficients,
        maximum_dipole_residual_au=residuals, leave_one_out_maximum_au=loo,
        maximum_point_path_alignment_rms_A=max(alignment),
        energies_cm=(energies/29979.2458).tolist(), lines=lines,
        initial_population='Sector-resolved line strengths; no fitted conformer or spin populations',
        limitations=['One-coordinate electronic dipole surface', 'Finite analytic property fit on existing points',
            'No mixed transitions with the complementary modes'])
    (a.output/'spectrum.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Completed path IR', len(lines), 'transitions', flush=True)


if __name__ == '__main__':main()

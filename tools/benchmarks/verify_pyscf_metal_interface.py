"""Remote-only replay of unchanged PySCF metal response records through TRINITY."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def run(root, output, metal):
    if platform.node() != 'oracle.sns.it':
        raise RuntimeError('This numerical verification is authorized only on Oracle')
    sys.path.insert(0, str(root))
    from projected_tddft import load_reference
    from windowed_tddft import dipole_symmetry
    from compare_response import HARTREE_EV, GAMMA, LASER_EV
    from compare_tda_response import solve_tda
    from matrix_trinity.pyscf_response import PySCFComplexPolarizability
    import pyscf

    started = time.monotonic()
    folder = output / metal
    folder.mkdir(parents=True, exist_ok=True)
    matrices = root / metal / 'extended-window-response/response-matrices.npz'
    checkpoint = root / metal / 'projected-response/svp.fchk'
    curves = root / 'tda-response' / f'cam-{metal}.npz'
    summary = root / 'tda-response' / f'cam-{metal}.json'
    fingerprints = {str(p): digest(p) for p in (matrices, checkpoint, curves, summary)}
    print(metal, 'checking orbital/dipole correspondence', flush=True)
    mol, coeff, energies, occupations = load_reference(checkpoint, metal)
    coeff, energies, irreps = dipole_symmetry(mol, coeff, energies, occupations)
    occ = occupations > 0
    dipoles = np.einsum('pi,apq,qj->aij', coeff[:, occ],
                        mol.intor_symmetric('int1e_r', comp=3), coeff[:, ~occ], optimize=True)
    gaps = energies[~occ] - energies[occ, None]
    sectors = irreps[occ, None] ^ irreps[None, ~occ]
    weights = np.bincount(sectors.ravel(), weights=dipoles[0].ravel()**2)
    sector = int(weights.argmax())
    i, j = np.nonzero((sectors == sector) & (gaps * HARTREE_EV <= 80.))
    with np.load(matrices) as archive:
        stored_dipole = archive['dipole']
        stored_gaps = archive['gaps']
        gap_error = float(np.max(np.abs(gaps[i, j] - stored_gaps)))
        # Degenerate-orbital phases can change on replay. Compare invariant
        # magnitudes; archived A and dipoles must stay in their common gauge.
        dipole_error = float(np.max(np.abs(np.abs(dipoles[0, i, j]) - np.abs(stored_dipole))))
        np.testing.assert_allclose(gaps[i, j], stored_gaps, rtol=0, atol=1e-12)
        # Rotations within degenerate orbital subspaces can also redistribute
        # individual magnitudes. Group by the unchanged orbital gap and check
        # the summed electric-dipole norm, which is invariant under that rotation.
        _, groups = np.unique(np.round(stored_gaps, 11), return_inverse=True)
        fresh_weights = np.bincount(groups, weights=dipoles[0, i, j]**2)
        saved_weights = np.bincount(groups, weights=stored_dipole**2)
        grouped_error = float(np.max(np.abs(fresh_weights-saved_weights)))
        np.testing.assert_allclose(fresh_weights, saved_weights, rtol=2e-6, atol=2e-7)
        plus, minus = archive['plus'], archive['minus']
        a = (plus + minus) * .5
        del plus, minus
    metadata = dict(backend='pyscf', version=pyscf.__version__,
        reference_space=f'fixed {metal}20; x Cartesian dipole sector; orbital gaps <=80 eV',
        components=['x'], xc='CAM-B3LYP', basis='def2-SVP', ecp='def2-SVP',
        grids=[99, 590], fitting_basis='def2-universal-jkfit',
        source_files=fingerprints, origin_bohr=mol.atom_coords().mean(axis=0).tolist(),
        coordinates_bohr=mol.atom_coords().tolist(), charge=mol.charge)
    provider = PySCFComplexPolarizability.from_response_blocks(
        a, stored_dipole[None], metadata=metadata, components=('x',),
        approximation='tda', max_excitations=len(a))
    n = len(a)
    print(metal, 'evaluating interface damped linear response', n, 'configurations', flush=True)
    polarizability = provider.tensor(laser_nm=514.5, damping_hartree=GAMMA)[0, 0]
    reference = json.loads(summary.read_text())['tda']
    target_alpha = complex(*reference['alpha_au'])
    relative_alpha_error = float(abs(polarizability-target_alpha)/abs(target_alpha))
    print(metal, 'alpha', polarizability, 'relative error', relative_alpha_error, flush=True)
    np.testing.assert_allclose(polarizability, target_alpha, rtol=1e-7, atol=1e-7)
    with np.load(curves) as archive:
        grid, target_spectrum = archive['grid_ev'], archive['tda']
    print(metal, 'evaluating spectrum in the unchanged saved space', flush=True)
    spectrum, spectral_alpha, minimum = solve_tda(
        np.asfortranarray(provider.data.a.reshape(n, n)),
        provider.data.dipole_ov.reshape(1, n).T, grid, component_factor=4)
    difference = spectrum - target_spectrum
    relative_spectrum_error = float(np.linalg.norm(difference)/np.linalg.norm(target_spectrum))
    np.testing.assert_allclose(spectrum, target_spectrum, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(spectral_alpha, target_alpha, rtol=1e-9, atol=1e-8)
    final_fingerprints = {str(p): digest(p) for p in (matrices, checkpoint, curves, summary)}
    if final_fingerprints != fingerprints:
        raise AssertionError('A source record changed during the replay')
    result = dict(metal=metal, host=platform.node(), system=platform.platform(),
        pyscf_version=pyscf.__version__, configurations=n,
        alpha_interface_bohr3=[polarizability.real, polarizability.imag],
        alpha_reference_bohr3=reference['alpha_au'], relative_alpha_error=relative_alpha_error,
        alpha_spectral_bohr3=[spectral_alpha.real, spectral_alpha.imag],
        relative_spectrum_l2_error=relative_spectrum_error,
        max_absolute_spectrum_error=float(np.max(np.abs(difference))),
        reference_peak_ev=reference['peak_ev'],
        interface_peak_ev=float(grid[np.argmax(spectrum)]), minimum_root_ev=float(minimum),
        gap_error_hartree=gap_error, dipole_magnitude_error_au=dipole_error,
        degenerate_gap_dipole_norm_squared_error=grouped_error,
        cartesian_dipole_norms=np.linalg.norm(dipoles.reshape(3, -1), axis=1).tolist(),
        laser_nm=514.5, damping_hartree=GAMMA, spectrum_sigma_ev=.1,
        reference_photon_hartree=LASER_EV/HARTREE_EV,
        interface_photon_hartree=45.5633525/514.5,
        spectrum_evaluation='existing solve_tda using imported A and unchanged dipoles',
        tensor_coverage='x component; isotropic by the established tetrahedral symmetry',
        source_sha256=fingerprints, source_files_unchanged=True,
        no_scf=True, elapsed_s=time.monotonic()-started, passed=True)
    np.savetxt(folder/'spectrum.csv', np.column_stack((grid,target_spectrum,spectrum,difference)),
               delimiter=',', header='energy_eV,reference,interface,difference', comments='')
    (folder/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metal', choices=['Ag', 'Au'])
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=24):
        run(args.root, args.output, args.metal)

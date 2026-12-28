"""Reconstruct a declared fast-mode GVPT2 IR block from archived derivatives.

This is a reduced vibrational comparison, not a complete coupled LAM/fast-mode
spectrum. The complete source tensors are saved before the fast block is
selected. DVR bands are assembled separately with their own scope.
"""
import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import pickle
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('log', 'fchk', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--minimum-frequency', type=float, default=500.)
    parser.add_argument('--exclude-modes', type=int, nargs='*', default=[])
    parser.add_argument('--maximum-transition', type=float, default=4200.)
    parser.add_argument('--harmonic-reference', type=Path,
        help='JSON rows in source-mode order, with harmonic_cm and revDSD_harmonic_cm; fixed source eigenvectors')
    a = parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified remote compute host required')
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gaussian.anharmonic_dipole import read_gaussian_anharmonic_dipole
    from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
    from matrix_gaussian.anharmonic_samples import read_gaussian_anharmonic_samples
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_trinity.curvilinear_vpt2 import (
        SonicVPT2Input, rectilinear_coriolis_metric_second, solve_sonic_gvpt2)
    from matrix_trinity.gvpt2_spectroscopy import (
        SonicPropertyDerivatives, sonic_gvpt2_spectrum, IR_TRANSITION_FACTOR)
    a.output.mkdir(parents=True, exist_ok=True)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    request = dict(log_sha256=sha(a.log), fchk_sha256=sha(a.fchk),
        driver_sha256=sha(__file__), minimum_frequency_cm=a.minimum_frequency,
        excluded_modes_1based=a.exclude_modes, maximum_transition_cm=a.maximum_transition,
        host=os.uname().nodename, new_QM=0,
        force_and_property_source_modes_retained=True,
        scope='Reduced fast-mode GVPT2 with analytic Watson Coriolis metric; no mixed DVR/fast transitions')
    if a.harmonic_reference:
        request.update(harmonic_reference_sha256=sha(a.harmonic_reference),
            harmonic_replacement='Fixed source mass-weighted eigenvectors; physical QMW F3/F4, metric and dipole derivatives unchanged')
    rp = a.output/'request.json'
    if rp.exists() and json.loads(rp.read_text()) != request:
        raise ValueError('Immutable IR request changed')
    rp.write_text(json.dumps(request, indent=2)+'\n')
    if (a.output/'spectrum.json').exists():
        print('Completed spectrum preserved', flush=True);return
    data = read_gaussian_fchk(a.fchk)
    prop = read_gaussian_anharmonic_dipole(a.fchk)
    qff = read_gaussian_reduced_normal_qff(a.log)
    w = prop['frequencies_cm']; n = len(w)
    if np.max(abs(w-qff.harmonic_frequencies_cm)) > 1e-3:
        raise ValueError('Log and FCHK harmonic references differ')
    gamma = np.sqrt(w*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    cubic = np.zeros((n,)*3); quartic = np.zeros((n,)*4)
    for tensor, sparse in ((cubic, qff.cubic_cm), (quartic, qff.quartic_cm)):
        for indices, value in sparse.items():
            for arrangement in set(permutations(indices)):
                tensor[arrangement] = value
    # The QFF and property arrays must share the same signed displacement gauge.
    # FCHK Cartesian coordinates are rounded to eight significant decimals.
    # Their nuclear-repulsion offset can be several 1e-8 Eh even when the
    # complete paired stencil agrees to much higher relative precision.
    samples, sample_provenance = read_gaussian_anharmonic_samples(
        a.log, a.fchk, nuclear_tolerance_hartree=1e-7)
    v = prop['displacements_qmw']
    step = sample_provenance['common_displacement_step_bohr']
    from_hessian = np.empty_like(cubic)
    for k in range(n):
        up, down = [next(s for s in samples if s['mode'] == k+1 and s['direction'] == d)
                    for d in ('up', 'down')]
        diff = (up['hessian_hartree_per_bohr2']-down['hessian_hartree_per_bohr2'])/(2*step)
        from_hessian[:, :, k] = v@diff@v.T
    from_hessian *= CM_PER_HARTREE/np.einsum('i,j,k->ijk', gamma, gamma, gamma)
    acquired = abs(cubic) > .01
    gauge_relative = float(np.linalg.norm((from_hessian-cubic)[acquired])/max(np.linalg.norm(cubic[acquired]), 1e-30))
    if gauge_relative > .02:
        raise ValueError(f'Printed force/property displacement gauge or scale mismatch: {gauge_relative}')
    d1 = prop['first_qmw']/gamma[None, :]
    d2 = prop['second_qmw']/np.einsum('i,j->ij', gamma, gamma)[None]
    d3 = prop['third_qmw']/np.einsum('i,j,k->ijk', gamma, gamma, gamma)[None]
    harmonic_intensity = IR_TRANSITION_FACTOR*w*np.sum(d1*d1, axis=0)/2
    harmonic_error = float(np.max(abs(harmonic_intensity-data.ir_intensities_km_mol)))
    if harmonic_error > .01:
        raise ValueError('Absolute IR unit conversion does not reproduce harmonic source intensities')
    g2 = rectilinear_coriolis_metric_second(
        data.cartesian_coordinates_bohr, data.masses_amu, v.T)
    np.savez_compressed(a.output/'complete_source.npz', frequencies_cm=w,
        cubic_cm=cubic, quartic_cm=quartic, D1=d1, D2=d2, D3=d3,
        D3_acquired_mask=prop['third_acquired_mask'], metric_second_qmw=g2)
    keep = np.array([i for i in range(n) if w[i] >= a.minimum_frequency
                     and i+1 not in a.exclude_modes], int)
    if not len(keep):raise ValueError('Empty fast block')
    target = w.copy()
    if a.harmonic_reference:
        rows = json.loads(a.harmonic_reference.read_text())['rows']
        target = np.array([row['harmonic_cm'] for row in rows])
        source = np.array([row['revDSD_harmonic_cm'] for row in rows])
        if (target.shape != w.shape or np.any(target <= 0)
                or not np.all(np.isfinite(target)) or np.max(abs(source-w)) > .001):
            raise ValueError('Harmonic replacement requires positive targets in the verified source-mode order')
        # Preserve all physical QMW jets; only dimensionless property scaling changes.
        new_gamma = np.sqrt(target*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
        ratio = gamma/new_gamma
        d1 = d1*ratio[None, :]
        d2 = d2*np.einsum('i,j->ij', ratio, ratio)[None]
        d3 = d3*np.einsum('i,j,k->ijk', ratio, ratio, ratio)[None]
    freq = target[keep]; g = gamma[keep]; m = len(keep)
    f3 = cubic[np.ix_(keep, keep, keep)]
    f4 = quartic[np.ix_(keep, keep, keep, keep)]
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((freq/HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=f3*np.einsum('i,j,k->ijk', g, g, g)/CM_PER_HARTREE,
        quartic_sonic=f4*np.einsum('i,j,k,l->ijkl', g, g, g, g)/CM_PER_HARTREE,
        metric_sonic=np.eye(m), metric_first_sonic=np.zeros((m,)*3),
        metric_second_sonic=g2[np.ix_(keep, keep, keep, keep)],
        pseudopotential_cm=0., quartic_coverage='semidiagonal')
    # Ground -> at most two-quanta transitions through PT2 require only D3[i,j,j].
    # Fully distinct D3 cannot connect the zero-order ground to these states.
    p3 = np.nan_to_num(d3[:, keep][:, :, keep][:, :, :, keep], nan=0.)
    dipole = SonicPropertyDerivatives(d1[:, keep], d2[:, keep][:, :, keep], p3)
    metadata = dict(request=request, source_modes=n, fast_modes_1based=(keep+1).tolist(),
        source_harmonic_frequencies_cm=w.tolist(), harmonic_frequencies_cm=target.tolist(),
        harmonic_intensity_closure_km_mol=harmonic_error,
        force_property_gauge_relative_error=gauge_relative,
        dipole_provenance=prop['provenance'], displacement_provenance=sample_provenance,
        property_coverage='Full D1/D2 and semidiagonal D3; ground-to-one/two-quanta PT2 selection',
        limitations=['Fast-mode block excludes couplings to the complementary LAM block',
            'No three-quanta target bands or mixed DVR/fast bands',
            'Semidiagonal quartic: unavailable four-distinct DD edges are not acquired',
            'Gas-phase calculation; matrix shifts are not fitted'])
    (a.output/'qualification.json').write_text(json.dumps(metadata, indent=2)+'\n')
    checkpoint = a.output/'gvpt2.pickle'
    if checkpoint.exists():
        with checkpoint.open('rb') as fh: result = pickle.load(fh)
    else:
        print('Solving fast-mode GVPT2', m, flush=True)
        result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy='auto')
        with checkpoint.open('wb') as fh:pickle.dump(result, fh)
        (a.output/'gvpt2_report.txt').write_text(result.report)
    selected = tuple(state for state in result.states if 0 < np.dot(state, freq) <= a.maximum_transition)
    print('Contracting second-order IR moments', len(selected), flush=True)
    spectrum = sonic_gvpt2_spectrum(result, dipole=dipole, field=field,
        transition_order='second', transition_states=selected)
    lines = []
    for state, energy, intensity in zip(spectrum.states, spectrum.transition_energies_cm,
                                        spectrum.ir_intensities_km_mol):
        if state not in selected:continue
        if not (np.isfinite(energy) and np.isfinite(intensity)):
            raise ValueError('Nonfinite IR prediction')
        lines.append(dict(state=list(state), frequency_cm=float(energy), intensity_km_mol=float(intensity),
            source_mode_quanta={str(int(keep[i]+1)):int(q) for i, q in enumerate(state) if q},
            positive=bool(energy > 0 and intensity >= 0)))
    metadata.update(lines=lines, fundamental_frequencies_cm=np.asarray(result.fundamentals_cm).tolist(),
        negative_intensity_count=sum(row['intensity_km_mol'] < 0 for row in lines))
    (a.output/'spectrum.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Completed', len(lines), 'bands', flush=True)


if __name__ == '__main__':main()

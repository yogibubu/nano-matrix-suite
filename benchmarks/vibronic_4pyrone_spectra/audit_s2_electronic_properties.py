"""Audit the five frozen TDA points and saved low-band FC/HT amplitudes."""
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_apoc.state import electronic_state_from_gaussian_fchk
from matrix_apoc.dyson_tracking import reorient_electronic_state, cross_ao_overlap
from matrix_apoc.transition_tracking import configuration_transition_overlaps
from matrix_gaussian.electronic import gaussian_state_fingerprint_data
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data
from matrix_trinity.optical_interference_audit import optical_interference_audit

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    tick = perf_counter()
    request = json.loads((ROOT/'request.json').read_text())
    source = Path(request['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != request['source_sha256']:
        raise ValueError('Frozen reference changed')
    path = np.load(ROOT/'path.npz')
    displacement = path['displacement_angstrom'].ravel()/.529177210903
    points = sorted([dict(name='reference', t=1.)]+request['jobs'], key=lambda r:r['t'])
    states, configurations, properties, report, hashes = [], [], [], [], {}
    for point in points:
        directory = ROOT/point['name']
        fchk = source if point['name']=='reference' else directory/'point.fchk'
        log = source.with_suffix('.log') if point['name']=='reference' else directory/'gauin.log'
        raw = _read_fchk_blocks(fchk)
        data = read_gaussian_vibronic_data(fchk)
        intended = (path['planar_projection_angstrom']+point['t']*path['displacement_angstrom'])/.529177210903
        data = align_gaussian_vibronic_data(data, dict(data, coordinates_bohr=intended))
        electronic = data['electronic']
        energies = electronic['states'][:, 0]-float(raw['SCF Energy'])
        ids, rounded, vectors, representation = gaussian_state_fingerprint_data(log,
            excitation_energies_hartree=energies)
        if list(ids) != list(range(1, len(energies)+1)) or electronic['target_state'] != 2:
            raise ValueError('Complete manifold with target root 2 required')
        state = electronic_state_from_gaussian_fchk(fchk)
        state, frame = reorient_electronic_state(state, intended)
        n = state.nao
        # Gaussian fingerprints retain a zero row/column for 1-based MO indices.
        side = int(np.sqrt(vectors.shape[1]))
        fingerprint = np.zeros((len(ids), n, n))
        if side*side != vectors.shape[1] or side > n+1:
            raise ValueError('Incompatible Gaussian orbital fingerprint space')
        fingerprint[:, :side-1, :side-1] = vectors.reshape(len(ids), side, side)[:, 1:, 1:]
        configurations.append(fingerprint)
        states.append(state)
        derivative = electronic['electric_gradient_cartesian']
        properties.append((electronic['transition_dipole_au'], derivative@displacement))
        report.append(dict(point, excitation_energies_eV=(energies*27.211386245988).tolist(),
            root2_nearest_gap_eV=float(min(abs(energies[1]-energies[[0, 2]]))*27.211386245988),
            target_root=electronic['target_state'],
            target_configuration_norm_squared=float(np.sum(configurations[-1][1]**2)),
            maximum_MO_orthonormality_error=float(np.max(abs(state.mo_coefficients[0].T@
                state.overlap_ao@state.mo_coefficients[0]-np.eye(n)))),
            frame_error_bohr=frame.maximum_geometry_error_bohr,
            complete_target_derivative=not np.any(np.all(derivative==0, axis=0))))
        for p in (fchk, log): hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    tracking = []
    phases = [1.]
    for k in range(len(states)-1):
        overlap = cross_ao_overlap(states[k], states[k+1])
        mo_overlap = states[k].mo_coefficients[0].T@overlap@states[k+1].mo_coefficients[0]
        score = configuration_transition_overlaps(configurations[k], configurations[k+1], mo_overlap)
        best = int(np.argmax(abs(score[1])))
        phases.append(phases[-1]*(-1 if score[1, 1].real < 0 else 1))
        tracking.append(dict(left=points[k]['name'], right=points[k+1]['name'],
            overlaps=score.real.tolist(), best_root_for_previous_root2=best+1,
            root2_overlap=float(score[1, 1].real),
            root2_ambiguity_margin=float(abs(score[1, 1])-max(abs(score[1, [0, 2]])))))
    mu = np.array([p[0] for p in properties])*np.array(phases)[:, None]
    slope = np.array([p[1] for p in properties])*np.array(phases)[:, None]
    # Central/one-sided finite secants diagnose finite-path nonlinearity, not
    # an infinitesimal derivative accuracy test or a new fitted property model.
    secants = []
    for k in range(len(points)-1):
        dt = points[k+1]['t']-points[k]['t']
        secants.append(dict(left=points[k]['name'], right=points[k+1]['name'],
            dipole_secant_au_per_t=((mu[k+1]-mu[k])/dt).tolist(),
            average_analytic_derivative_au_per_t=((slope[k]+slope[k+1])/2).tolist()))
    fit = ROOT/'complete-conditional-bath-v4'
    moments = fit/'optical-bath6-basis-weighted-q6-E4000-v1/active24-bath6-moments.npz'
    with np.load(moments) as z: audit = optical_interference_audit(z['FC'], z['HT'])
    hashes[str(moments)] = hashlib.sha256(moments.read_bytes()).hexdigest()
    result = dict(host=socket.getfqdn(), new_electronic_points=0, new_nuclear_eigensolves=0,
        electronic_points=report, adjacent_transition_fingerprints=tracking,
        root2_continuity_passed=all(r['best_root_for_previous_root2']==2 and
            abs(r['root2_overlap'])>.9 and r['root2_ambiguity_margin']>.1 for r in tracking),
        fingerprint_scope='AO-transported printed single-excitation transition densities; thresholded configurations, not full many-electron overlaps',
        path_phase_factors=phases, phase_matched_dipoles_au=mu.tolist(),
        phase_matched_path_derivatives_au=slope.tolist(), finite_path_secants=secants,
        derivative_scope='Analytic derivatives of the target root at the five path geometries; finite secants probe nonlinearity. The optical spectrum uses a separate S0 reference property expansion.',
        low_band_optical_audit=audit, source_sha256=hashes, seconds=perf_counter()-tick)
    out = fit/'electronic-property-audit-v1'; out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4): main()

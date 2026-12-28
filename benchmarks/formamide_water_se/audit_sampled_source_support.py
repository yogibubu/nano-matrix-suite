"""Locate frozen electronic checks within a saved nuclear probability measure.

This diagnostic does not turn an energy error into a correction uncertainty.
It reports neighbourhood probabilities, without fitting to the holdouts.
"""
from pathlib import Path
import json, os, sys
import numpy as np

ROOT = Path(os.environ['IA_CAMPAIGN_ROOT'])
sys.path.insert(0, str(ROOT))
import run_normal_parent_active as base
from frozen_angular_basis import replay_case_basis
from matrix_dvr.physical_measure import orthonormalize_physical_measure


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Remote nuclear inspection only')
    folder = ROOT / os.environ['IA_SUPPORT_CASE']
    request = json.loads((folder / 'request.json').read_text())
    fields = np.load(folder / 'fields.npz')
    states = np.load(folder / f"Q{max(request['total_quanta_cutoffs'])}_states.npz")
    basis = replay_case_basis(ROOT, request)
    q = basis['points']
    if not np.allclose(q, fields['q'], rtol=0, atol=1e-13):
        raise ValueError('Saved nuclear quadrature differs')
    center = np.argmin(np.linalg.norm(q, axis=1))
    physical = orthonormalize_physical_measure(
        basis['values'], basis['momenta'],
        np.exp(fields['volume'] - fields['volume'][center]))
    expansion = states['active_expansion']
    coefficients = states['vectors'][:, 0].reshape(expansion.shape[1], -1)
    wave = physical['values'] @ (expansion @ coefficients)
    rho = np.sum(abs(wave)**2, axis=1)
    normalization = float(rho.sum())
    if abs(normalization - 1) > 1e-5:
        raise ValueError(f'Nuclear probability not normalized: {normalization}')
    rho /= normalization
    source = np.load(ROOT / 'global_angular_chart/moving_path_source.npz')
    lengths = np.array([.35, .35, .35, .7])

    def distance(point):
        delta = np.angle(np.exp(1j * (q - point)))
        plus = np.sum((delta / lengths)**2, axis=1)
        delta = np.angle(np.exp(1j * (q + point)))
        return np.sqrt(np.minimum(plus, np.sum((delta / lengths)**2, axis=1)))

    held = []
    for index in np.flatnonzero(source['validation']):
        d = distance(source['q'][index])
        held.append(dict(source_index=int(index),
            angles_degrees=np.degrees(source['q'][index]).tolist(),
            probability_within_scaled_radius_1=float(rho[d < 1].sum()),
            probability_within_scaled_radius_half=float(rho[d < .5].sum())))
    nodes = list(source['q'][~source['validation']])
    archive = ROOT / 'relaxed_response_refinement/response_sources.npz'
    if not archive.exists():
        archive = ROOT / 'relaxed_response_refinement/sources.npz'
    nodes.extend(np.load(archive)['old_q'])
    nearest = np.full(len(q), np.inf)
    for point in nodes:
        nearest = np.minimum(nearest, distance(point))
    report = dict(case=str(folder), probability_normalization=normalization,
        neighbourhood_scales_radian=lengths.tolist(), held_points=held,
        probability_beyond_training_radius_1=float(rho[nearest > 1].sum()),
        probability_beyond_training_radius_2=float(rho[nearest > 2].sum()),
        water_probability_beyond_degrees={str(t):float(rho[abs(q[:, 3]) > np.radians(t)].sum())
            for t in (45, 60, 75, 90, 120)},
        rms_angles_degrees=np.degrees(np.sqrt(rho @ (q*q))).tolist(),
        new_QM=0, holdouts_used_for_training=False,
        neighbourhood_probabilities_are_not_error_bounds=True)
    base.save(folder / 'sampled_source_support.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

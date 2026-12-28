"""Compose the original hybrid endpoint E/G and compare the ten qualified poses."""
import argparse
import json
from pathlib import Path

import numpy as np

from two_molecular_reactions import host_identity


def load(path):
    return json.loads(Path(path).read_text())


def compare(root, archive, out):
    from matrix_architect.capture_refit import BoundedRadialHybrid
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_pyscf.parameter_response import rigid_fragment_interaction, linear_parameter_energy_gradient
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames

    host = host_identity()
    request = load(out/'request.json')
    if request['host'] != host:
        raise ValueError('Run the comparison on the original verified compute host')
    plan = load(archive/'electronic-multistart-replay/plan.json')
    cal_path = Path(plan['frozen_calibration'])
    calibration = load(cal_path)
    hybrid = BoundedRadialHybrid(tuple(calibration['coefficients']), calibration['scale_angstrom'],
                                 calibration['source_sha256'])
    pair = load(cal_path.parent.parent/'request.json')['reference_contact_atoms_zero_based']
    groups = ((0, 1, 2, 3, 4, 5), (6, 7))
    fragment_paths = [archive/f'electronic-multistart-replay/jobs/mc_fragment_{k}/result.json'
                      for k in range(len(groups))]
    fragments = [load(p) for p in fragment_paths]
    subtraction = {endpoint: [
        dict(atom_indices_zero_based=indices, coordinates_angstrom=record['input']['coordinates_angstrom'],
             energy_hartree=record['result'][f'energy_{endpoint}_hartree'],
             gradient_hartree_per_bohr=record['result'][f'gradient_{endpoint}_hartree_per_bohr'])
        for indices, record in zip(groups, fragments, strict=True)] for endpoint in ('pdft', 'casscf')}
    reference_path = Path(load(root/'request.json')['reference'])
    if sha256_file(reference_path) != request['reference_sha256']:
        raise ValueError('Frozen reference PES changed')
    reference = ScanCompletedPairInteraction.from_dict(load(reference_path))
    rows, coordinates, frames, observations = [], [], [], []
    missing = []
    for job in request['jobs']:
        folder = out/job['id']
        if not (folder/'complete.json').exists():
            missing.append(job['id'])
            continue
        evidence = load(folder/'complete.json')
        result_path = folder/'qualified/result.json'
        if not evidence['qualified'] or evidence['electronic_result_sha256'] != sha256_file(result_path):
            raise ValueError('A qualified electronic result changed')
        result = load(result_path)
        x = np.asarray(result['input']['coordinates_angstrom'])
        if np.max(abs(x-np.asarray(job['coordinates_angstrom']))) > 1e-12:
            raise ValueError('Electronic output does not match the authorized geometry')
        e = result['result']
        endpoints = [rigid_fragment_interaction(e[f'energy_{endpoint}_hartree'],
                         e[f'gradient_{endpoint}_hartree_per_bohr'], x, subtraction[endpoint])
                     for endpoint in ('pdft','casscf')]
        delta = x[pair[0]]-x[pair[1]]
        radius = np.linalg.norm(delta)
        mix, slope, _ = hybrid.jets(radius)
        dm = np.zeros_like(x)
        dm[pair[0]] = slope*delta/radius*BOHR_ANGSTROM
        dm[pair[1]] = -dm[pair[0]]
        energy, gradient = linear_parameter_energy_gradient(*endpoints[0], *endpoints[1], mix, dm.ravel())
        frame = relative_rigid_fragment_tangent_frames(x[None], groups)[0]
        ref_energy, ref_gradient = reference.cartesian_energy_gradient(x)
        gradient_error = gradient-ref_gradient.ravel()
        error = energy-ref_energy
        rows.append(dict(id=job['id'], pilot_row=job['pilot_row'], pilot_reference_flux=job['pilot_reference_flux'],
                         result_sha256=sha256_file(result_path), qm_energy_hartree=energy,
                         reference_energy_hartree=ref_energy, energy_error_hartree=error,
                         qm_gradient_hartree_per_bohr=gradient.reshape(x.shape).tolist(),
                         reference_gradient_hartree_per_bohr=ref_gradient.tolist(),
                         projected_gradient_error_hartree_per_bohr=(frame @ gradient_error).tolist(),
                         cartesian_gradient_error_max=float(abs(gradient_error).max()),
                         projected_gradient_error_max=float(abs(frame @ gradient_error).max())))
        coordinates.append(x)
        frames.append(frame)
        observations.append(np.r_[energy, frame @ gradient])
    summary = dict(qualified=len(rows), missing=missing, rows=rows, host=host,
                   reference_sha256=request['reference_sha256'], calibration_sha256=sha256_file(cal_path),
                   fragment_references_sha256={str(path): sha256_file(path) for path in fragment_paths})
    name = 'comparison.json' if not missing else 'comparison_partial.json'
    atomic_json_write(out/name, summary, allow_nan=False)
    if not missing:
        np.savez_compressed(out/'qualified_observations.npz', xyz=np.array(coordinates), frames=np.array(frames),
                            observations=np.array(observations), pilot_rows=[row['pilot_row'] for row in rows])
    print(json.dumps({k:v for k,v in summary.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.root, args.archive, args.output)

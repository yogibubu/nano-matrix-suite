"""Recover completed S1 E/G/H observations after the terminal GDV property error.

This writes finite observations, not an anharmonic field or a spectrum. No
electronic calculation is launched and the original failed job is not changed.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import socket

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--parser-source', type=Path, required=True)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle compute host required')
    spec = importlib.util.spec_from_file_location(
        'matrix_gaussian.anharmonic_samples', args.parser_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from matrix_gaussian.parsers import _parse_last_point_energy, _parse_last_force_block
    from matrix_gaussian.parsers import _parse_cartesian_hessian_block
    job = args.job
    log = job/'4pyrone_S1_TDA_B3LYP_anharm.log'
    fchk = job/'4pyrone_S1_TDA_B3LYP_partial.fchk'
    # The default must still refuse the failed job.
    try:
        module.read_gaussian_anharmonic_samples(log, fchk)
    except ValueError:
        strict_default_refused = True
    else:
        raise RuntimeError('Failed electronic job was silently admitted')
    samples, evidence = module.read_gaussian_anharmonic_samples(
        log, fchk, allow_postprocessing_failure=True)
    prefix = log.read_text().split('D2Numr ... symmetry will not be used.')[0]
    lines = prefix.splitlines()
    start = max(i for i, line in enumerate(lines)
                if 'Force constants in Cartesian coordinates' in line)
    xyz = np.asarray(evidence['reference_coordinates_bohr'])
    reference_hessian = _parse_cartesian_hessian_block(lines[start+1:], size=xyz.size)
    reference_energy = _parse_last_point_energy(prefix)
    reference_forces = _parse_last_force_block(lines)
    if reference_energy is None or reference_forces is None:
        raise ValueError('Complete actual parent E/G/H required')
    arrays = {key: np.asarray([sample[key] for sample in samples]) for key in samples[0]}
    for key in ('coordinates_bohr', 'energy_hartree', 'gradient_hartree_per_bohr',
                'hessian_hartree_per_bohr2'):
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError('Nonfinite recovered observation')
    evidence.update(host=socket.getfqdn(), strict_default_refused_failed_job=strict_default_refused,
                    status='finite observations recovered; analytic field fit pending',
                    reference_gradient_preserved=True)
    out = job/'recovery'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'finite-samples.npz', **arrays)
    np.savez_compressed(out/'reference.npz', coordinates_bohr=xyz,
                        energy_hartree=reference_energy,
                        gradient_hartree_per_bohr=-reference_forces.reshape(-1),
                        hessian_hartree_per_bohr2=reference_hessian)
    (out/'provenance.json').write_text(json.dumps(evidence, indent=2)+'\n')
    print(json.dumps({k: evidence[k] for k in ('sample_count', 'status',
        'maximum_nuclear_repulsion_error_hartree', 'strict_default_refused_failed_job')}, indent=2))


if __name__ == '__main__':
    main()

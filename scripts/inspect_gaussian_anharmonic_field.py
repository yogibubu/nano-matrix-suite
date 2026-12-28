"""Inspect a completed Gaussian anharmonic field in its verified FCHK gauge.

This does not assemble a composite potential or authorize stationary VPT2.
Omitted source quartics remain zero; no new electronic points are generated.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
import numpy as np
from matrix_gaussian.anharmonic_cubic import read_gaussian_anharmonic_normal_cubic
from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff, CM_PER_HARTREE
from matrix_gaussian.normal_field_gauge import align_gaussian_normal_field
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_sparks.execution import require_compute_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    host = require_compute_host()
    if args.output.exists() or args.output.with_suffix('.npz').exists():
        raise FileExistsError(args.output)
    cubic = read_gaussian_anharmonic_normal_cubic(args.log)
    qff = read_gaussian_reduced_normal_qff(args.log)
    frequencies = np.asarray(qff.harmonic_frequencies_cm)
    n = len(frequencies)
    scale = np.sqrt(frequencies*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    f4 = np.zeros((n,)*4)
    for indices, reduced in qff.quartic_cm.items():
        value = reduced*np.prod(scale[list(indices)])/CM_PER_HARTREE
        for permuted in set(permutations(indices)):
            f4[permuted] = value
    tensors, xyz, masses, w, modes, evidence = align_gaussian_normal_field(
        args.log, args.checkpoint,
        {3: cubic.cubic_qmw_hartree_amu32_bohr3, 4: f4},
        anharmonic_to_harmonic=cubic.anharmonic_to_harmonic)
    fchk = read_gaussian_fchk(args.checkpoint)
    gradient = fchk.cartesian_gradient_hartree_per_bohr
    report = dict(host=host, modes=n, minimum_frequency_cm=float(w.min()),
                  printed_cubic_terms=len(qff.cubic_cm), printed_quartic_terms=len(qff.quartic_cm),
                  omitted_source_terms='zero', field_gauge=evidence,
                  status='source field only; composite reference and joint transport still required',
                  gradient_norm_hartree_bohr=float(np.linalg.norm(gradient)))
    np.savez_compressed(args.output.with_suffix('.npz'), frequencies_cm=w, modes_mw=modes,
                        coordinates_angstrom=xyz, masses_amu=masses,
                        gradient_cartesian=gradient, cubic_qmw=tensors[3], quartic_qmw=tensors[4])
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

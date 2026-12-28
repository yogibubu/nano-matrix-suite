"""Two independent spin-channel coefficients and a spin-scalar completion.

This concerns promotion of spin-component weights to a pair Hamiltonian.
It does not prohibit unequal coefficients in scalar correlation functionals.
"""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from scipy.linalg import expm


def main():
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    identity = np.eye(2)
    spins = [np.array([[0, 1], [1, 0]])/2,
             np.array([[0, -1j], [1j, 0]])/2,
             np.diag([1, -1])/2]
    total = [np.kron(s, identity)+np.kron(identity, s) for s in spins]
    dot = sum(np.kron(s, s) for s in spins)
    singlet = np.eye(4)/4-dot
    triplet = 3*np.eye(4)/4+dot
    for projector in [singlet, triplet]:
        np.testing.assert_allclose(projector@projector, projector, rtol=0, atol=1e-14)
    np.testing.assert_allclose(singlet+triplet, np.eye(4), rtol=0, atol=1e-14)
    np.testing.assert_allclose(singlet@triplet, 0, rtol=0, atol=1e-14)
    parallel, antiparallel = .25, .6  # Arbitrary test values, not functional parameters.
    raw = np.diag([parallel, antiparallel, antiparallel, parallel])
    completed = parallel*triplet+(2*antiparallel-parallel)*singlet
    np.testing.assert_allclose(np.diag(completed), np.diag(raw), rtol=0, atol=1e-14)
    np.testing.assert_allclose(completed[1, 2], parallel-antiparallel, rtol=0, atol=1e-14)
    rotation = expm(-.73j*total[0])
    raw_error = float(np.max(abs(rotation.conj().T@raw@rotation-raw)))
    completed_error = float(np.max(abs(rotation.conj().T@completed@rotation-completed)))
    assert raw_error > .01
    assert completed_error < 1e-14
    for s in total:
        np.testing.assert_allclose(completed@s-s@completed, 0, rtol=0, atol=1e-14)
    result = dict(host=platform.node(), driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  test_coefficients=dict(parallel=parallel, antiparallel=antiparallel),
                  raw_diagonal_rotation_error=raw_error,
                  spin_scalar_completion_rotation_error=completed_error,
                  scalar_pair_coefficients=dict(triplet=parallel, singlet=2*antiparallel-parallel),
                  conclusion='Unequal coefficients remain independent. A pair-Hamiltonian interpretation additionally requires spin-flip matrix elements; otherwise different M_S components of a triplet split. This conditional operator test does not constrain scalar energy partitions to have equal coefficients.')
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

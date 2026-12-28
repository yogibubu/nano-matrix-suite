"""Remote molecular check of the full-space iterative/dense response identity."""

import json
from pathlib import Path
import platform
import sys

import numpy as np


def main():
    if platform.node() not in {"oracle.sns.it", "neo.sns.it"}:
        raise RuntimeError("Run this electronic check only on an authorized remote host")
    from pyscf import dft, gto, lib
    from matrix_trinity.pyscf_response import PySCFComplexPolarizability
    from matrix_trinity.pyscf_iterative_response import PySCFIterativePolarizability

    lib.num_threads(4)
    molecule = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587", basis="sto-3g", verbose=0)
    mf = dft.RKS(molecule)
    mf.xc = "CAM-B3LYP"
    mf.grids.level = 3
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("Electronic reference did not converge")
    dense = PySCFComplexPolarizability(mf)
    iterative = PySCFIterativePolarizability(mf, tolerance=1e-10)
    errors = []
    for wavelength in (355.0, 514.5, 1064.0):
        expected = dense.tensor(laser_nm=wavelength, damping_hartree=0.0037)
        actual = iterative.tensor(laser_nm=wavelength, damping_hartree=0.0037)
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-9)
        errors.append(float(np.max(abs(actual - expected))))
    result = dict(
        host=platform.node(),
        method="CAM-B3LYP/STO-3G",
        approximation="singlet TDA",
        same_orbitals=True,
        same_dipoles=True,
        damping_hartree=0.0037,
        wavelengths_nm=[355.0, 514.5, 1064.0],
        maximum_tensor_error_au=max(errors),
        last_response_diagnostics=iterative.diagnostics,
        backend="native PySCF products and existing SciPy GMRES; both frequency branches",
    )
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

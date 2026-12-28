"""Verify parallel analytic Raman response on the authorized reference host."""
import argparse
import json, platform
from pathlib import Path
import numpy as np
from pyscf import dft, gto, lib
from matrix_pyscf.raman_gradient import AnalyticTDAPolarizabilityGradient


def main():
    if platform.node() != "oracle.sns.it":
        raise RuntimeError("Run the electronic implementation control on Oracle only")
    parser = argparse.ArgumentParser()
    parser.add_argument("--xc", choices=("B3LYP", "CAM-B3LYP"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lib.num_threads(2)
    m = gto.M(atom="H 0 0 0; H 0 0 .75", basis="sto-3g", verbose=0)
    mf = dft.RKS(m)
    mf.xc = args.xc
    mf.grids.level = 4
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    a, g = AnalyticTDAPolarizabilityGradient(mf).tensor_and_gradient(
        laser_nm=514.5, damping_hartree=0.0037
    )
    b, h = AnalyticTDAPolarizabilityGradient(mf, workers=2, worker_threads=1).tensor_and_gradient(
        laser_nm=514.5, damping_hartree=0.0037
    )
    error = float(np.max(abs(g - h)))
    result = dict(
        system="H2 numerical implementation control",
        basis="STO-3G",
        xc=args.xc,
        maximum_serial_parallel_error_au=error,
        passed=error < 1e-8,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    assert result["passed"]


if __name__ == "__main__":
    main()

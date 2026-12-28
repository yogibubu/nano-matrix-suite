"""Verify reference-state reuse by analytic Raman response workers."""
import argparse
import json, platform
from pathlib import Path
import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.gto.basis import parse_gaussian
from matrix_pyscf import raman_gradient as owner


def main():
    if platform.node() != "oracle.sns.it":
        raise RuntimeError("Run the reference check on Oracle only")
    parser = argparse.ArgumentParser(
        description="Check transfer of a converged Raman reference; no SCF cycles"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--xc", choices=("B3LYP", "CAM-B3LYP"), required=True)
    parser.add_argument("--zero-gradient", action="store_true")
    args = parser.parse_args()
    if "converged SCF energy" not in (args.checkpoint.parent / "electronic.log").read_text():
        raise RuntimeError("A native SCF convergence record is required")
    lib.num_threads(4)
    root = args.source
    r = json.loads((root / "reference.json").read_text())
    basis = {}
    for block in (root / "jun-cc-pVTZ.gbs").read_text().split("****"):
        if block.strip():
            lines = block.strip().splitlines()
            basis[lines[0].split()[0]] = parse_gaussian.parse("\n".join(lines[1:]))
    mol = gto.M(
        atom=list(zip(r["symbols"], r["coordinates_angstrom"])),
        basis=basis,
        unit="Angstrom",
        verbose=0,
        max_memory=50000,
    )
    mf = dft.RKS(mol)
    mf.xc = args.xc
    mf.grids.level = 4
    mf.small_rho_cutoff = 0
    mf.__dict__.update(scf.chkfile.load(str(args.checkpoint), "scf"))
    mf.converged = True
    mf.grids.build(with_non0tab=True)
    expected = mf.get_fock(dm=mf.make_rdm1())
    state = owner._worker_state(mf)
    owner._initialize_worker(state, np.zeros((mol.natm, 3)), 1e-10, 100, 4)
    restored = owner._worker_gradient.base._scf
    actual = restored.get_fock(dm=restored.make_rdm1())
    error = float(np.max(abs(expected - actual)))
    result = dict(
        scf_cycles=0,
        reference_reused=True,
        xc=mf.xc,
        grid_level=4,
        maximum_fock_difference_hartree=error,
        passed=error < 1e-10,
    )
    if args.zero_gradient:
        from pyscf import tdscf
        shape = (np.count_nonzero(mf.mo_occ), mf.mo_coeff.shape[1] - np.count_nonzero(mf.mo_occ))
        grad = tdscf.TDA(mf).nuc_grad_method()
        original = grad.grad_elec((np.zeros(shape), 0), True)
        worker = owner._worker_gradient.grad_elec((np.zeros(shape), 0), True)
        gradient_error = float(np.max(abs(original - worker)))
        result["maximum_zero_gradient_difference_au"] = gradient_error
        result["native_grid_mask_preserved"] = np.array_equal(
            restored.grids.non0tab, mf.grids.non0tab
        )
        result["passed"] = result["passed"] and gradient_error < 1e-8
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    assert result["passed"]


if __name__ == "__main__":
    main()

"""Independent energy checks for common-orbital reference qualification."""

import numpy as np
import pytest


@pytest.mark.parametrize("open_shell", [False, True])
@pytest.mark.parametrize("metric", ["kinetic", "physical"])
def test_restricted_orbital_curvature_and_exact_spin(open_shell, metric):
    from pyscf import dft, gto, lib
    from benchmarks.oracle_spin.spin_adapted_references import restricted_orbital_stability

    lib.num_threads(1)
    mol = gto.M(
        atom=[("Li" if open_shell else "H", (0, 0, 0)), ("H", (1.6 if open_shell else .74, 0, 0))],
        basis="def2-svp", charge=1 if open_shell else 0,
        spin=1 if open_shell else 0, verbose=0,
    )
    mf = (dft.ROKS(mol) if open_shell else dft.RKS(mol)).density_fit()
    mf.xc, mf.grids.level = "PBE0", 2
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-7
    mf.kernel()
    assert mf.converged
    solver = mf.newton()
    solver.conv_tol, solver.conv_tol_grad = 1e-10, 3e-7
    solver.kernel(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
    assert solver.converged
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = solver.mo_coeff, solver.mo_occ, solver.mo_energy
    report, rotate = restricted_orbital_stability(
        mf, metric=metric,
        positive_preconditioner_floor=.3 if metric == "physical" else None,
    )
    assert report["status"] == "stable"
    step = 1e-3
    energy = mf.energy_tot(dm=mf.make_rdm1())
    shifted = []
    for sign in (1, -1):
        density = np.asarray(mf.make_rdm1(rotate(sign * step), mf.mo_occ))
        shifted.append(mf.energy_tot(dm=density))
        if open_shell:
            s = mf.get_ovlp()
            s2 = .25 + mol.nelectron / 2.0 - np.trace(density[0] @ s @ density[1] @ s)
            assert s2 == pytest.approx(.75, abs=1e-9)
    curvature = (sum(shifted) - 2 * energy) / step**2
    assert curvature > 0
    assert curvature == pytest.approx(report["mode_rayleigh_hartree"], rel=2e-4, abs=2e-5)


def test_reference_promotion_rechecks_physical_diagnostics():
    from copy import deepcopy
    from benchmarks.oracle_spin.validate_frozen_spin_fit import reference_passes

    case = dict(atoms=["H", "H"], charge=0)
    row = dict(reference_qualified=True, selected=dict(
        converged=True, energy_hartree=-1., spin_square=0., channel_electrons=[1., 1.],
        stability=dict(status="stable", orbital_gradient_maximum=1e-8,
                       lowest_preconditioned_curvature=.2, preconditioned_residual=1e-10),
    ))
    assert reference_passes(row, case, 1)
    physical = deepcopy(row)
    physical["selected"]["stability"] = dict(status="stable", metric="physical",
        orbital_gradient_maximum=1e-8, lowest_curvature_hartree=.02, residual_hartree=1e-10)
    assert reference_passes(physical, case, 1)
    physical["selected"]["stability"]["residual_hartree"] = 1e-5
    assert not reference_passes(physical, case, 1)
    for field, value in (("spin_square", .2), ("energy_hartree", np.nan),
                         ("channel_electrons", [2., 0.]), ("converged", False)):
        changed = deepcopy(row)
        changed["selected"][field] = value
        assert not reference_passes(changed, case, 1)
    for field, value in (("status", "inconclusive"), ("orbital_gradient_maximum", 1e-3),
                         ("preconditioned_residual", 1e-3), ("lowest_preconditioned_curvature", -.01)):
        changed = deepcopy(row)
        changed["selected"]["stability"][field] = value
        assert not reference_passes(changed, case, 1)

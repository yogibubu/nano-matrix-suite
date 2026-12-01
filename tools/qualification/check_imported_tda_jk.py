#!/usr/bin/env python3
"""Numerical contracts for independent semiempirical Coulomb/exchange kernels."""
from dataclasses import replace
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-numerics", "matrix-gfn2"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))
import numpy as np
from matrix_gfn2 import (
    GaussianErfInteraction, ImportedTDAReference, ImportedTDASelection,
    ImportedTDAOperator, OhnoTDAParameters, imported_ohno_tda,
)
from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses


def main():
    rng = np.random.default_rng(420)
    c = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    eps = np.array([-.9, -.4, .2, .7])
    ref = ImportedTDAReference("synthetic-JK", np.array([2, 2]),
        np.array([[0., 0., 0.], [3., 0., 0.]]), np.array([0, 0, 1, 1]),
        np.eye(4), (c * eps) @ c.T, c, eps, np.array([2., 2., 0., 0.]))
    selection = ImportedTDASelection(100.)
    pj, pk = GaussianErfInteraction(30., .4), GaussianErfInteraction(30., .67)
    eta = grimme_stda_atomic_hardnesses()[ref.atomic_numbers - 1]
    hardness = (eta[:, None] + eta[None, :]) / 2
    distance = np.linalg.norm(ref.coordinates_bohr[:, None] - ref.coordinates_bohr[None, :], axis=2)
    legacy = 1 / np.sqrt(distance**2 + hardness**-2)
    qoo, qov, qvv = [], [], []
    for a in range(2):
        co, cv = c[ref.ao_atom == a, :2], c[ref.ao_atom == a, 2:]
        qoo.append(co.T @ co); qov.append(co.T @ cv); qvv.append(cv.T @ cv)
    qoo, qov, qvv = map(np.array, (qoo, qov, qvv))
    gaps = (eps[None, 2:] - eps[:2, None]).ravel()
    errors = []
    for j, k, ax in ((None, None, .2), (pj, None, .2), (None, pk, .2),
                     (pj, pk, .2), (pj, pk, 0.)):
        params = OhnoTDAParameters(ax, j, k, extent_exchange_damping=0)
        op = ImportedTDAOperator(ref, parameters=params, selection=selection)
        gj = legacy if j is None else j.evaluate(distance, hardness)
        gk = legacy if k is None else k.evaluate(distance, hardness)
        dense = np.diag(gaps) + 2*np.einsum("Aia,AB,Bjb->iajb", qov, gj, qov).reshape(4, 4)
        dense -= ax*np.einsum("Aij,AB,Bab->iajb", qoo, gk, qvv).reshape(4, 4)
        errors.append(float(np.max(np.abs(op.apply_block(np.eye(4)) - dense))))
        np.testing.assert_allclose(op.diagonal_hartree, np.diag(dense), atol=1e-14)
        np.testing.assert_allclose(op.apply_block(np.eye(4)), dense, atol=1e-14)
        np.testing.assert_allclose(op.coulomb_interaction_hartree, gj, atol=1e-14)
        np.testing.assert_allclose(op.exchange_interaction_hartree, gk, atol=1e-14)
        result = imported_ohno_tda(ref, parameters=params, selection=selection, roots=2,
                                 tolerance_hartree=1e-10, maximum_iterations=1000)
        assert result.converged
        np.testing.assert_allclose(result.excitation_energies_hartree, np.linalg.eigvalsh(dense)[:2], atol=1e-10)
        phase = np.array([-1., 1., -1., 1.])
        phased = replace(ref, coefficients=c*phase)
        other = imported_ohno_tda(phased, parameters=params, selection=selection, roots=2,
                                tolerance_hartree=1e-10, maximum_iterations=1000)
        np.testing.assert_allclose(other.excitation_energies_hartree, result.excitation_energies_hartree, atol=1e-10)
    for profile in (pj, pk, GaussianErfInteraction(1., np.sqrt(np.pi)/2)):
        radius = np.r_[0., np.geomspace(1e-12, 1e6, 1000)]
        values = profile.evaluate(radius, .4)
        assert abs(values[0] - .4) < 1e-15
        assert np.all(values > 0) and np.max(np.diff(values)) < 1e-14
        assert abs(radius[-1]*values[-1]-1) < 1e-12
    for a, b in ((0., .5), (1., 0.), (1., 1.), (float("nan"), .5), (True, .5)):
        try: GaussianErfInteraction(a, b)
        except ValueError: pass
        else: raise AssertionError("Invalid profile accepted")
    for radius, h in ((-1., .4), (1., 0.), (float("inf"), .4)):
        try: pj.evaluate(radius, h)
        except ValueError: pass
        else: raise AssertionError("Invalid radial input accepted")
    report = dict(passed=True, dense_matrix_max_errors_hartree=errors,
        contracts=["independent J/K", "legacy defaults", "zero exchange", "matrix-free action",
                   "diagonal", "eigenvalues and residuals", "MO phase invariance",
                   "onsite limit", "positive monotone profile", "1/R asymptote", "invalid inputs"])
    output = ROOT/"docs/reports/tda_jk_finalization_20261022/numerical_contracts.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

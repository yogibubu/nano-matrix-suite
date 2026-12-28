"""Compare postprocessing with the unchanged complete upstream kernels."""
import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import gto, scf, mcscf, mcpdft, fci
from matrix_trinity.mcpdft_reference import pdft_from_completed_casscf


def test_completed_reference_matches_upstream_multistate_kernels():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.2", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    reference = mcscf.CASSCF(mf, 2, 2)
    reference.fcisolver = fci.direct_spin0.FCI(mol)
    reference = reference.state_average_([1/3]*3).run()
    mo = reference.mo_coeff.copy()
    ci = np.array(reference.ci).copy()
    result = pdft_from_completed_casscf(reference, grids_level=0)
    for label, method in [("CMS-PDFT", "CMS"), ("L-PDFT", "lin")]:
        native = mcpdft.CASSCF(reference, "tPBE", 2, 2, grids_level=0)
        native = native.multi_state([1/3]*3, method=method)
        native.kernel(mo_coeff=mo, ci0=reference.ci)
        np.testing.assert_allclose(result[label].e_states, native.e_states,
                                   atol=1e-8, rtol=0)
    native = mcpdft.CASSCF(reference, "tPBE", 2, 2, grids_level=0)
    native = native.state_average_([1/3]*3)
    native.kernel(mo_coeff=mo, ci0=reference.ci)
    np.testing.assert_allclose(result["MC-PDFT"].e_states, native.e_states,
                               atol=1e-8, rtol=0)
    np.testing.assert_array_equal(reference.mo_coeff, mo)
    np.testing.assert_array_equal(np.array(reference.ci), ci)


def test_unconverged_reference_is_rejected():
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="converged"):
        pdft_from_completed_casscf(SimpleNamespace(converged=False))

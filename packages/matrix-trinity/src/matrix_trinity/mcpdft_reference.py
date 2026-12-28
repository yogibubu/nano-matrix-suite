"""Evaluate multistate PDFT on a completed, unchanged SA-CASSCF reference.

Optional PySCF backend. These are the post-MCSCF steps of the PySCF 2.14
CMS/L-PDFT kernels; orbital optimization is not repeated. Model selection and
molecular accuracy remain the responsibility of the acquisition protocol.
"""
import copy
import numpy as np


def pdft_from_completed_casscf(reference, *, functional="tPBE", grids_level=4):
    """Return state-specific, CMS and linear PDFT sharing one completed SA basis."""
    from pyscf import mcpdft
    if not reference.converged or not hasattr(reference, "weights"):
        raise ValueError("a converged state-averaged CASSCF reference is required")
    weights = np.asarray(reference.weights, float)
    energies = np.asarray(reference.e_states, float).copy()
    if (len(weights) < 2 or not np.allclose(weights, weights[0], atol=1e-12, rtol=0)
            or not np.isclose(weights.sum(), 1.) or len(reference.ci) != len(weights)):
        raise ValueError("this qualified adapter requires an equally weighted common state space")
    if grids_level not in range(10):
        raise ValueError("explicit supported PySCF quadrature level required")

    def prepared(method=None):
        obj = mcpdft.CASSCF(reference, functional, reference.ncas,
                            reference.nelecas, grids_level=grids_level)
        obj = (obj.state_average_(weights) if method is None
               else obj.multi_state(weights, method=method))
        obj.mo_coeff = reference.mo_coeff.copy()
        obj.mo_energy = copy.deepcopy(reference.mo_energy)
        obj.ci = copy.deepcopy(reference.ci)
        obj.e_mcscf = energies.copy()
        obj.e_cas = copy.deepcopy(reference.e_cas)
        obj.fcisolver.e_states = energies.copy()
        obj.converged = True
        return obj

    ss = prepared()
    ss.compute_pdft_energy_(dump_chk=False)

    cms = prepared("CMS")
    diabatic_converged, cms.ci = cms.diabatize(ci=cms.ci,
                                             ci0=copy.deepcopy(reference.ci))
    cms.converged = bool(diabatic_converged)
    cms.heff_mcscf = cms.make_heff_mcscf()
    eigenvalues, cms.si_mcscf = cms._eig_si(cms.heff_mcscf)
    if not np.allclose(eigenvalues, energies, atol=1e-8, rtol=0):
        raise ValueError("CMS rotation failed to preserve the completed CASSCF spectrum")
    cms.hdiag_pdft = cms.compute_pdft_energy_(dump_chk=False)[-1]
    cms.e_states, cms.si_pdft = cms._eig_si(cms.get_heff_pdft())
    cms.e_tot = float(weights @ cms.e_states)

    linear = prepared("lin")
    original_ci = copy.deepcopy(linear.ci)
    linear.lpdft_ham = linear.make_lpdft_ham_()
    linear.e_states, linear.si_pdft = linear._eig_si(linear.lpdft_ham)
    linear.e_tot = float(weights @ linear.e_states)
    linear.ci = linear._get_ci_adiabats(original_ci)
    return {"MC-PDFT": ss, "CMS-PDFT": cms, "L-PDFT": linear}

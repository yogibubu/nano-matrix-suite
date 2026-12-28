"""Reference-consistent local vibronic coefficients from energy-weighted NACs.

The electronic states remain the supplied SA-CASSCF reference states. The MC
functional changes their energies. No CMS-PDFT mixing or analytic derivative
of a different state-interaction model is inferred.
"""
import numpy as np


def reference_nac_lvc(energy_weighted_cartesian, cas_gap_hartree,
                      mc_gap_hartree, cartesian_from_dimensionless_q, *,
                      electronic_state_labels, coordinate_basis_id,
                      source_convention):
    """Use d_ij=<i|d_j/dR>=h_ij/(E_j^CAS-E_i^CAS), then lambda=gap_MC*d.

    ``energy_weighted_cartesian`` must be <i|dH_CAS/dR|j> in Eh/bohr,
    including orbital and CI response. The map has bohr per dimensionless
    normal coordinate and already includes isotope masses and oscillator
    length scales. Raw GDV gradients/forces and electronic phases must be
    resolved by the caller before this conversion.
    """
    weighted=np.asarray(energy_weighted_cartesian,float)
    mapping=np.asarray(cartesian_from_dimensionless_q,float)
    if (weighted.ndim!=2 or weighted.shape[1]!=3 or mapping.ndim!=2
            or mapping.shape[0]!=weighted.size or not mapping.shape[1]
            or not np.isfinite(weighted).all() or not np.isfinite(mapping).all()):
        raise ValueError('finite atom-by-Cartesian coupling and identified coordinate map required')
    gaps=np.array([cas_gap_hartree,mc_gap_hartree],float)
    if not np.isfinite(gaps).all() or abs(gaps[0])<1e-8:
        raise ValueError('finite signed gaps and a nondegenerate CAS reference required')
    labels=list(electronic_state_labels)
    if len(labels)!=2 or len(set(labels))!=2 or not all(labels) or not coordinate_basis_id:
        raise ValueError('two ordered electronic labels and a coordinate identity required')
    if source_convention!='bra_i_dH_CAS_ket_j_Eh_per_bohr':
        raise ValueError('explicit signed energy-weighted bra/ket convention required')
    nac=weighted/gaps[0]
    projected=nac.ravel()@mapping
    return dict(reference_nac_per_bohr=nac,normal_derivative_couplings=projected,
        linear_vibronic_couplings_hartree=gaps[1]*projected,
        energy_weighted_reference_normal_hartree=weighted.ravel()@mapping,
        cas_gap_hartree=float(gaps[0]),mc_gap_hartree=float(gaps[1]),
        electronic_state_labels=labels,coordinate_basis_id=coordinate_basis_id,
        source_convention=source_convention,
        coordinate_units='dimensionless reference oscillator q',
        model='MC energies with unchanged SA-CASSCF electronic states',
        optical_phase_qualification='separate joint electronic/optical gauge evidence required')

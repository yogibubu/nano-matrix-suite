import numpy as np
import pytest
from matrix_trinity.periodic_sam_relaxation import coupled_periodic_reference


def reference(scale=1.):
    H=np.eye(6);H[:4,:4]=[[6.,2.,0.,1.],[2.,5.,0.,2.],[0.,0.,-100.,0.],[1.,2.,0.,4.]]
    A=np.eye(6)[:,:4].copy();A[:,3]*=scale
    return H,A


def test_shared_bath_schur_reduction_preserves_fixed_unstable_coordinate():
    H,A=reference()
    r=coupled_periodic_reference(H,np.zeros(6),A,np.zeros((6,4,4)),[1.,2.],phase_indices=(0,1),sam_indices=(3,))
    np.testing.assert_allclose(r['relaxed_phase_hessian'],[[5.75,1.5],[1.5,4.]])
    np.testing.assert_allclose(r['sam_response'],[[-.25,-.5]])
    assert r['minimum_phase_inertia_amu_A2']>0
    assert r['frozen_reaction_coordinates_preserved']


def test_sam_normalization_does_not_change_adiabatic_surface_or_metric():
    results=[]
    for scale in [1.,3.]:
        H,A=reference(scale)
        results.append(coupled_periodic_reference(H,np.zeros(6),A,np.zeros((6,4,4)),[1.,2.],phase_indices=(0,1),sam_indices=(3,)))
    for key in ['relaxed_phase_hessian','phase_tangents','inertia_amu_A2']:
        np.testing.assert_allclose(results[0][key],results[1][key],atol=1e-14)


def test_unstable_shared_bath_rejected():
    H,A=reference();H[3,3]=-1.
    with pytest.raises(ValueError,match='SAM stiffness'):
        coupled_periodic_reference(H,np.zeros(6),A,np.zeros((6,4,4)),[1.,2.],phase_indices=(0,1),sam_indices=(3,))

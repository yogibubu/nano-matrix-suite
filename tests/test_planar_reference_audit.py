import numpy as np
from matrix_trinity.planar_reference_audit import qualify_planar_minimum


def field():
    return dict(coordinates_bohr=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
        masses_amu=np.array([12.,1.,1.]),gradient_hartree_per_bohr=np.zeros(9),
        hessian_hartree_per_bohr2=np.eye(9)*.1,
        electronic=dict(target_state=3))


def test_planar_minimum_checks_the_actual_state_not_a_filename():
    data=field();data['path']='converged_planar_minimum.fchk'
    data['gradient_hartree_per_bohr'][0]=.05
    check=qualify_planar_minimum(data,maximum_force_hartree_per_bohr=2e-6)
    assert check['status']=='PLANAR_MINIMUM_NOT_QUALIFIED'
    assert check['target_state']==3 and not check['state_identity_inferred']


def test_frozen_normal_force_does_not_replace_planar_stationarity_or_index():
    data=field();data['gradient_hartree_per_bohr'][2]=.02
    check=qualify_planar_minimum(data,maximum_force_hartree_per_bohr=2e-6)
    assert check['status']=='PASS' and check['planar_vibrational_rank']==3
    data['hessian_hartree_per_bohr2']=-np.eye(9)*.1
    assert qualify_planar_minimum(data,maximum_force_hartree_per_bohr=2e-6)['status']=='PLANAR_MINIMUM_NOT_QUALIFIED'

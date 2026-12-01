import numpy as np

from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_trinity.full_metric_weak_form import contract_physical_measure_rovib


def test_physical_measure_coordinate_covariance_and_dipole():
    rule=sine_product_quadrature([[-1.,1.]],[28],[96])
    q=rule['points'][:,0];density=1+.6*q*q
    metric=np.broadcast_to(np.diag([2.,20.,16.,12.]),(len(q),4,4)).copy()
    metric[:,0,0]/=density*density
    result=contract_physical_measure_rovib(rule['values'],rule['momenta'],metric,
        np.zeros(len(q)),density,dipole=np.column_stack((q+.2*q**3,np.zeros((len(q),2)))))
    energies,states=np.linalg.eigh(result['hamiltonian_cm'])
    exact=(np.arange(1,5)*np.pi/2.4)**2
    np.testing.assert_allclose(energies[:4],exact,atol=3e-4,rtol=0)
    assert result['orthogonality_error']<1e-12
    # The physical coordinate spans [-1.2,1.2], hence this box transition
    # is independently known, rather than constructed from the contraction.
    moment=states[:,0].conj()@result['properties'][0]@states[:,1]
    assert abs(abs(moment)-1.2*32/(9*np.pi**2))<1e-5


def test_complete_gauge_metric_keeps_rotor_box_spectrum():
    rule=sine_product_quadrature([[-1.,1.]],[32],[100]);n=len(rule['points'])
    gauge=.12;metric=np.broadcast_to(np.diag([2.,20.,16.,12.]),(n,4,4)).copy()
    metric[:,0,3]=metric[:,3,0]=-2*gauge;metric[:,3,3]+=2*gauge*gauge
    result=contract_physical_measure_rovib(rule['values'],rule['momenta'],metric,np.zeros(n),np.ones(n))
    # Fix J_z=1: an internal phase changes, but all box energies receive
    # exactly the same physical rotational offset 6 cm^-1.
    h=result['hamiltonian_cm']+result['linear_cm'][2]+result['quadratic_cm'][2,2]
    energies=np.linalg.eigvalsh(h)
    np.testing.assert_allclose(energies[:3],(np.arange(1,4)*np.pi/2)**2+6.,atol=2e-4,rtol=0)

import numpy as np
from matrix_trinity.full_metric_weak_form import contract_physical_measure_rovib,contract_internal_axis_parameter_terms


def test_native_parameter_terms_match_direct_positive_metric_deformation():
    rng=np.random.default_rng(41);u=np.linalg.qr(rng.normal(size=(8,2))+1j*rng.normal(size=(8,2)))[0];p=rng.normal(size=(8,2,2))+1j*rng.normal(size=(8,2,2));F=np.array([[2.,.15],[.15,3.]]);C=rng.normal(size=(8,2,3))*.02;R=np.diag([.4,.3,.2])
    def metric(f,r):
        S=np.diag([np.sqrt(f),1.]);ff=S@F@S;cc=C.copy();cc[:,0]*=r
        g=np.empty((8,5,5))
        for k in range(8):g[k]=2*np.block([[ff,ff@cc[k]],[(ff@cc[k]).T,R+cc[k].T@ff@cc[k]]])
        return g
    base=contract_physical_measure_rovib(u,p,metric(1.,1.),np.zeros(8),np.ones(8));terms=contract_internal_axis_parameter_terms(base['values'],base['momenta'],metric(1.,1.))
    f=.96;r=1.02;s=np.sqrt(f);direct=contract_physical_measure_rovib(u,p,metric(f,r),np.zeros(8),np.ones(8))
    np.testing.assert_allclose(direct['hamiltonian_cm'],base['hamiltonian_cm']+(f-1)*terms['kinetic_f']+(s-1)*terms['kinetic_sqrtf'],atol=1e-12)
    np.testing.assert_allclose(direct['linear_cm'],base['linear_cm']+(f*r-1)*terms['linear_fr']+(s-1)*terms['linear_sqrtf']+(s*r-1)*terms['linear_sqrtf_r'],atol=1e-12)
    np.testing.assert_allclose(direct['quadratic_cm'],base['quadratic_cm']+(f*r*r-1)*terms['quadratic_fr2']+(s*r-1)*terms['quadratic_sqrtf_r'],atol=1e-12)

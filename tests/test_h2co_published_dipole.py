"""Independent archived examples and physical vector symmetries; remote only."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from full_metric_benchmark_common import require_compute_host
from h2co_published_dipole import PublishedH2CODipole


def source():
    require_compute_host()
    return ROOT/'benchmarks/pdvci/molecular/h2co_ayty2015_dms'


def test_original_published_output_and_equilibrium():
    dip=PublishedH2CODipole(source());rows=np.loadtxt(source()/'H2CO_DMS_2014.out')
    q=np.column_stack((rows[:,2],rows[:,0],rows[:,1],np.deg2rad(rows[:,3:6])))
    np.testing.assert_allclose(dip.symmetrized(q),rows[:,6:],atol=5.1e-7,rtol=0)
    equilibrium=np.array([1.2033742,1.103774652,1.103774652,*np.deg2rad([121.844,121.844,180])])
    assert abs(abs(dip.symmetrized(equilibrium)[0,0])-2.3778)<1e-4


def test_dipole_is_a_polar_vector_and_exchange_invariant():
    dip=PublishedH2CODipole(source())
    x=np.array([[0.,0.,0.],[0.,0.,1.21],[.93,.04,-.57],[-.91,-.13,-.55]])
    mu=dip.cartesian(x)
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    reflection=np.diag([1.,-1.,1.])
    np.testing.assert_allclose(dip.cartesian(x@rotation),mu@rotation,atol=1e-13)
    np.testing.assert_allclose(dip.cartesian(x@reflection),mu@reflection,atol=1e-13)
    np.testing.assert_allclose(dip.cartesian(x[[0,1,3,2]]),mu,atol=1e-13)
    np.testing.assert_allclose(dip.cartesian(x+[.4,-.7,.3]),mu,atol=1e-13)


def test_nonplanar_symmetry_components_are_not_fixed_cartesian_components():
    dip=PublishedH2CODipole(source())
    x=np.array([[0.,0.,0.],[0.,0.,1.21],[.93,0.,-.57],[-.89,-.24,-.57]])
    mu=dip.cartesian(x)
    assert abs(mu[1])>1e-3
    np.testing.assert_allclose(dip.cartesian(np.stack((x,x)))[0],mu,atol=1e-14)


def test_exact_pair_dipole_control_against_independent_full_tensor():
    from itertools import product
    from scipy.special import roots_legendre
    from matrix_trinity import ContractedQuadratureBlock
    from validate_full_metric_h2co_ir import DipolePairControl
    x,w=roots_legendre(4)
    b=np.sqrt(w[:,None])*np.column_stack((np.ones(4)/np.sqrt(2),x*np.sqrt(3/2),(3*x*x-1)*np.sqrt(5/8)))
    d=np.sqrt(w[:,None])*np.column_stack((np.zeros(4),np.full(4,np.sqrt(3/2)),6*x*np.sqrt(5/8)))
    blocks=tuple(ContractedQuadratureBlock(x[:,None],b,d[:,None,:]) for _ in range(6))
    axes=[(x,w,None)]*6
    rows=np.array([(0,)*6]+[tuple(int(i==j) for i in range(6)) for j in range(6)])
    class Field:
        def dipole_values(self,q):
            return np.column_stack((2+q[:,0]+q[:,1]*q[:,2],q[:,3]**2,q[:,0]*q[:,1]*q[:,2]))
    field=Field();control=DipolePairControl(field,axes,blocks,rows)
    ids=np.array(list(product(range(4),repeat=6)));q=x[ids]
    values=np.ones((len(ids),len(rows)))
    for mode in range(6):values*=b[ids[:,mode,None],rows[None,:,mode]]
    target=field.dipole_values(q);residual=target-control.values(q)
    np.testing.assert_allclose(residual[:,:2],0,atol=2e-15)
    np.testing.assert_allclose(residual[:,2],q[:,0]*q[:,1]*q[:,2],atol=2e-15)
    for a in range(3):
        full=values.T@(target[:,a,None]*values)
        reconstructed=control.matrix[a]+values.T@(residual[:,a,None]*values)
        np.testing.assert_allclose(reconstructed,full,atol=2e-14)


def test_bare_h31_separable_integrals_against_direct_weak_form():
    from itertools import product
    from scipy.special import roots_legendre
    from matrix_trinity import ContractedQuadratureBlock
    from analyze_h2co_ir import h31_operator
    x,w=roots_legendre(6)
    b=np.sqrt(w[:,None])*np.column_stack((np.ones(6)/np.sqrt(2),x*np.sqrt(3/2),(3*x*x-1)*np.sqrt(5/8)))
    d=np.sqrt(w[:,None])*np.column_stack((np.zeros(6),np.full(6,np.sqrt(3/2)),6*x*np.sqrt(5/8)))
    blocks=tuple(ContractedQuadratureBlock(x[:,None],b,d[:,None,:]) for _ in range(2))
    rows=np.array(list(product(range(3),repeat=2)))
    rng=np.random.default_rng(42);g2=rng.normal(size=(2,3,2,2));g2=(g2+g2.swapaxes(-1,-2))/2
    result=h31_operator(blocks,rows,g2)
    q=np.array(list(product(x,repeat=2)));values=np.kron(b,b)
    derivatives=np.stack((np.kron(d,b),np.kron(b,d)),axis=1)
    mixed=.5*np.einsum('iakl,sk,sl->sia',g2,q,q)
    for a in range(3):
        direct=np.zeros((9,9),complex)
        for i in range(2):
            forward=values.T@(mixed[:,i,a,None]*derivatives[:,i])
            backward=derivatives[:,i].T@(mixed[:,i,a,None]*values)
            direct+=.5j*(backward-forward)
        np.testing.assert_allclose(result[a],direct,atol=2e-14)

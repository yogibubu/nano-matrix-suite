from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from local_occupation_continuation import local_energy,local_certificate,choose_local_box
from continued_operators import envelope,moment_orders,read_continuation,energies


def test_boundary_gap_tail_and_continuous_first_derivative():
    L=np.array([100.]);X=np.array([[-1.]]);w=np.array([82.]);on=np.array([10.]);width=np.array([5.])
    f=lambda n:local_energy(np.array([[n]]),L,X,w,on,width)[0]
    np.testing.assert_allclose([f(0),f(5),f(10)],[0,475,900])
    eps=1e-4
    np.testing.assert_allclose([(f(10)-f(10-eps))/eps,(f(10+eps)-f(10))/eps],[80,80],atol=2e-4)
    np.testing.assert_allclose(f(1001)-f(1000),82.,atol=1e-8)


def test_box_certificate_controls_mixed_derivatives_globally():
    L=np.array([100.,150.]);X=np.array([[-1.,-2.],[-2.,-.5]]);w=np.array([80.,130.])
    on,width,_=choose_local_box(L,X,w,np.array([[4,0],[0,3]]))
    assert local_certificate(L,X,w,on,width)['positive_global_gradient_certified']
    rng=np.random.default_rng(17);n=rng.uniform(0,200,(100,2));eps=1e-4
    E=local_energy(n,L,X,w,on,width)
    for i in range(2):
        shifted=n.copy();shifted[:,i]+=eps
        assert np.all((local_energy(shifted,L,X,w,on,width)-E)/eps>0)


def test_high_total_energy_alone_does_not_damp_and_orders_stay_hermitian():
    w=np.array([100.,200.]);on=np.array([10.,10.]);width=np.array([3.,3.])
    a=np.array([[8,8],[50,2]]);b=np.array([[9,9],[51,3]])
    lam=envelope(a,b,w,0,on,width)
    assert lam[0]==1 and 0<lam[1]<1
    raw=np.ones((2,3,1),complex)*(1+2j)
    forward=moment_orders(raw,a,b,w,0,on,width)
    backward=moment_orders(raw.conj(),b,a,w,0,on,width)
    np.testing.assert_allclose(backward,forward.conj())
    np.testing.assert_array_equal(forward[0],raw[0])


def test_local_archive_dispatch_does_not_fall_back_to_radial_model(tmp_path):
    L=np.array([100.]);X=np.array([[-1.]]);w=np.array([82.]);on=np.array([10.]);width=np.array([5.])
    path=tmp_path/'local.npz'
    np.savez(path,model='local_occupation',linear_cm=L,quadratic_cm=X,reference_frequencies_cm=w,radius_cm=0.,
        onset_occupations=on,roll_width_occupations=width)
    continuation=read_continuation(path,L,X)
    assert len(continuation)==4
    np.testing.assert_allclose(energies(np.array([[15.]]),L,X,continuation),local_energy(np.array([[15.]]),L,X,w,on,width))

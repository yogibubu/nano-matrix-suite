"""Small algebraic checks of fixed-P coordinate and internal contact transport."""
import numpy as np
import pytest
from matrix_trinity.normal_polyad_hw import (point_map_contact_generators,
    retained_coordinate_unitary,reduce_retained_taylor_orders)
from matrix_trinity.occupation_operators import (ladder_polynomial_from_qp,
    contact_property_orders)
from matrix_trinity.normal_rovib import contract_normal_operators,contract_normal_product
from matrix_pdvci.effective import retained_unitary_property_orders


def test_point_map_half_density_recovers_independent_inverse_dipole_series():
    a,b=.017,-.0004
    s1,s2=point_map_contact_generators(np.array([[[2*a]]]),np.array([[[[6*b]]]]),coordinate_id='one-dimensional point map')
    q=ladder_polynomial_from_qp(1,[(1.,(('q',0),))],coordinate_id=s1.coordinate_id)
    zero=q.scaled(0)
    actual=contact_property_orders((q,zero,zero),s1,s2)
    expected=(q,ladder_polynomial_from_qp(1,[(-a,(('q',0),)*2)],coordinate_id=q.coordinate_id),
              ladder_polynomial_from_qp(1,[(2*a*a-b,(('q',0),)*3)],coordinate_id=q.coordinate_id))
    for x,y in zip(actual,expected):
        residual=x+y.scaled(-1)
        assert max(map(abs,residual.terms.values()),default=0)<2e-17
    # A projected square would lose the external path out of the last parent.
    states=((0,),(1,),(2,))
    square=contract_normal_product(s1,s1,states)
    padded=contract_normal_operators((s1,),tuple((i,) for i in range(8)))[0]
    np.testing.assert_allclose(square,(padded@padded)[:3,:3],atol=2e-17)
    small=contract_normal_operators((s1,),states)[0]
    assert np.max(abs(square-small@small))>1e-6


def test_projected_coordinate_gauge_unitarity_includes_external_first_waves():
    rng=np.random.default_rng(31)
    s=rng.normal(size=(7,7))*.013;s=s-s.T
    t=rng.normal(size=(7,7))*.001;t=t-t.T
    x=rng.normal(size=(7,2))*.02;x[:2]=0
    b=s[:,:2].copy();b[:2]=0
    y=x-b
    w=retained_coordinate_unitary(s[:2,:2],t[:2,:2],(s@s)[:2,:2],s[:,:2],x,y)
    out=retained_unitary_property_orders((np.eye(2),np.zeros((2,2)),np.zeros((2,2))),w,w)
    np.testing.assert_allclose(out[0],np.eye(2),atol=1e-15)
    np.testing.assert_allclose(out[1:],0,atol=1e-15)
    with pytest.raises(ValueError,match='unitary'):
        retained_unitary_property_orders(out,(w[0],w[1],w[2]+np.eye(2)),w)


def test_internal_nonresonant_contact_has_cubic_remainder_without_growing_P():
    h0=np.diag([10.,13.,18.]);h1=np.array([[0.,.13,.2],[.13,0.,-.17],[.2,-.17,0.]])
    h2=np.array([[.02,.01,-.03],[.01,-.04,.02],[-.03,.02,.01]])
    d=(np.array([[.2,.4,.1]]),np.array([[.02,0.,-.03]]),np.array([[.001,-.002,.001]]))
    lower=(np.array([[0.]]),np.array([[0.]]),np.array([[0.]]))
    _,upper,moment=reduce_retained_taylor_orders(lower,(h0,h1,h2),d,((0,),),((0,1),(2,)))
    errors=[]
    for epsilon in (.2,.1):
        e,v=np.linalg.eigh(h0+epsilon*h1+epsilon**2*h2)
        ep,vp=np.linalg.eigh(upper[0]+epsilon*upper[1]+epsilon**2*upper[2])
        v*=np.sign(np.diag(v))[None];vp*=np.sign(np.diag(vp))[None]
        m=(d[0]+epsilon*d[1]+epsilon**2*d[2])@v
        mp=(moment[0]+epsilon*moment[1]+epsilon**2*moment[2])@vp
        errors.append(max(np.max(abs(e-ep)),np.max(abs(m-mp))))
    assert 6<errors[0]/errors[1]<10
    assert upper[0].shape==(3,3)


def test_retained_rectangular_transport_against_small_exact_unitaries():
    from scipy.linalg import expm
    rng=np.random.default_rng(68)
    def generators(n):
        a=rng.normal(size=(n,n))*.07;a=a-a.T
        b=rng.normal(size=(n,n))*.01;b=b-b.T
        return a,b,(np.eye(n),a,b+.5*a@a)
    a,b,left=generators(2);c,e,right=generators(3)
    d=tuple(rng.normal(size=(2,3)) for _ in range(3))
    transported=retained_unitary_property_orders(d,left,right)
    errors=[]
    for scale in (.06,.03):
        exact=expm(scale*a+scale**2*b).T@(d[0]+scale*d[1]+scale**2*d[2])@expm(scale*c+scale**2*e)
        approx=transported[0]+scale*transported[1]+scale**2*transported[2]
        errors.append(np.max(abs(exact-approx)))
    assert 7<errors[0]/errors[1]<9


def test_unreduced_overtone_cannot_be_normalized_as_a_final_prediction(tmp_path):
    import subprocess,sys,json
    from pathlib import Path
    physical=tmp_path/'physical.json';reference=tmp_path/'reference.json'
    physical.write_text(json.dumps(dict(upper_parents=[[2]],operator_sha256='same')))
    reference.write_text('{}')
    script=Path(__file__).resolve().parents[1]/'scripts'/'normalise_polyad_hw.py'
    result=subprocess.run([sys.executable,str(script),'--physical',str(physical),
        '--reference',str(reference),'--operators',str(tmp_path/'not_needed.npz'),
        '--output',str(tmp_path/'not_produced.json')],capture_output=True,text=True)
    assert result.returncode!=0
    assert 'consistent retained coordinate gauge and internal contact' in result.stderr

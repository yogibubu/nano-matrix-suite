import json
import numpy as np
import pytest
from matrix_dvr.rational_pair import RationalPairInteraction,fit_rational_pair_interaction

TERMS=((2,1,-3.),(1,2,-14.),(3,1,6.),(1,3,7.5),(2,2,10.))
PARAMETERS=(((0,0),.007,-.072),((1,0),.037,-.081),((0,1),.46,-.080),((1,1),-.002,-.069))


def samples():
    q=np.array([[x*r,y*r]for r in (2.25,3.)for x,y in ((-1,-1),(-1,1),(1,-1),(1,1))])
    model=RationalPairInteraction(TERMS,PARAMETERS,9.,1.5)
    return q,model.evaluate(q)


def test_reconstructs_training_and_predicts_unseen_inner_corners():
    q,e=samples();model,audit=fit_rational_pair_interaction(q,e,TERMS)
    assert audit['training_maximum_error']<1e-9
    other=np.array([[-1.5,-1.5],[-1.5,1.5],[1.5,-1.5],[1.5,1.5]])
    exact=RationalPairInteraction(TERMS,PARAMETERS,9.,1.5)
    np.testing.assert_allclose(model.evaluate(other),exact.evaluate(other),atol=1e-9)


def test_axes_and_quartic_jet_remain_unchanged():
    q,e=samples();model,_=fit_rational_pair_interaction(q,e,TERMS)
    x=np.linspace(-15,15,301)
    np.testing.assert_array_equal(model.evaluate(np.column_stack([x,0*x])),0*x)
    np.testing.assert_array_equal(model.evaluate(np.column_stack([0*x,x])),0*x)
    scales=np.array([.08,.04,.02]);points=scales[:,None]*np.array([[.7,-.4]])
    local=sum(c*points[:,0]**i*points[:,1]**j for i,j,c in TERMS)
    difference=model.evaluate(points)-local
    assert abs(difference[-1])<2e-9
    assert abs(difference[0]/difference[1])>30
    assert abs(difference[1]/difference[2])>30


def test_completion_is_finite_and_pole_free_and_round_trips():
    q,e=samples();model,_=fit_rational_pair_interaction(q,e,TERMS)
    copy=RationalPairInteraction.from_dict(json.loads(json.dumps(model.to_dict())))
    x=np.linspace(-20,20,801);points=np.column_stack([x,x])
    values=copy.evaluate(points)
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values,model.evaluate(points),atol=0)
    for _,_,b in model.parameters:assert 1+b*(model.outer_u+model.cap_width)>0
    assert abs(values[-1])<1e-100


def test_rejects_an_inner_pole_instead_of_hiding_it():
    q,_=samples();a,b=q.T;u=(a*a+b*b)/2
    energy=sum(c*a**i*b**j for i,j,c in TERMS)/(1-.15*u)
    with pytest.raises(ValueError,match='pole inside'):
        fit_rational_pair_interaction(q,energy,TERMS)


def test_rejects_missing_or_repeated_training_corners():
    q,e=samples();q[-1]=q[-2]
    with pytest.raises(ValueError,match='distinct signed corners'):
        fit_rational_pair_interaction(q,e,TERMS)
    q,e=samples()
    with pytest.raises(ValueError,match='eight finite'):
        fit_rational_pair_interaction(q[:-1],e[:-1],TERMS)


def test_rejects_invalid_metric_of_the_rational_completion():
    q,e=samples();model,_=fit_rational_pair_interaction(q,e,TERMS)
    data=model.to_dict();data['cap_width']=100.
    with pytest.raises(ValueError,match='pole-free'):
        RationalPairInteraction.from_dict(data)

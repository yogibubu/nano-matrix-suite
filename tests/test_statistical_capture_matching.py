import numpy as np
import pytest
from dataclasses import replace
from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux
from matrix_kinetics.master_equation.capture_matching import match_statistical_capture


def flux(values):
    return ResolvedMicrocanonicalFlux(np.array([10.,20.,10.,20.]),np.array([0.,0.,1.,1.]),
        np.array(values,float),'common zero',('SAM','LAM','rotation'),{})


def test_matches_direct_single_complex_balance_and_zero_channels():
    capture=flux([10,0,6,0]);a=flux([2,3,0,0]);b=flux([3,4,2,0])
    result,qa=match_statistical_capture(capture,{'a':a,'b':b})
    # Direct population balance for arbitrary positive DOS: incoming rate
    # Ncap/h divided by the sum of the reverse and product exit rates.
    density=np.array([3.,7.,2.,9.]);rate=(capture.crp+a.crp+b.crp)/density
    population=np.divide(capture.crp,rate,out=np.zeros(4),where=rate>0)
    np.testing.assert_allclose(result['a'].crp,population*a.crp/density)
    np.testing.assert_allclose(result['b'].crp,population*b.crp/density)
    np.testing.assert_allclose(sum(v.crp for v in result.values())+qa['return_crp'],capture.crp)
    assert qa['association_and_return_share_one_flux']


def test_rejects_incompatible_reference_and_never_thermalizes_before_matching():
    a=flux([10,1,6,2]);b=flux([1,10,2,6])
    with pytest.raises(ValueError):match_statistical_capture(a,{'b':replace(b,reference='other zero')})
    with pytest.raises(ValueError):match_statistical_capture(a,{'b':replace(b,j=np.array([0.,0.,2.,2.]))})
    out,_=match_statistical_capture(a,{'b':b})
    assert not np.isclose(sum(out['b'].crp),sum(a.crp)*sum(b.crp)/(sum(a.crp)+sum(b.crp)))

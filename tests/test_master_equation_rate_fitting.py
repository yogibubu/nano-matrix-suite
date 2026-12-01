import numpy as np
import pytest
from matrix_kinetics.master_equation.rate_fitting import (fit_arrhenius,fit_plog,fit_chebyshev,
    AVOGADRO,CM_TO_CAL_MOL)
from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K


def law(t):
    return 3e-12*(np.asarray(t)/300)**1.4*np.exp(-HC_OVER_KB_CM_K*450/np.asarray(t))


def test_arrhenius_recovers_parameters_and_exports_units():
    t=np.linspace(200,1000,12);v=np.linspace(220,950,17)
    result=fit_arrhenius(t,law(t),reaction_order=2,validation=(v,law(v)))
    assert result.quality.qualified and result.quality.independent_validation
    assert result.activation_cm==pytest.approx(450)
    assert result.exponent==pytest.approx(1.4)
    a,b,e=result.chemkin_parameters()
    assert a==pytest.approx(3e-12/300**1.4*AVOGADRO)
    assert e==pytest.approx(450*CM_TO_CAL_MOL)
    np.testing.assert_allclose(result.evaluate(v),law(v),rtol=2e-13)
    with pytest.raises(ValueError,match='outside'):
        result.evaluate(1200)


def test_plog_pressure_interpolation_and_standard_output():
    t=np.linspace(200,1000,12);p=np.array([1e3,1e5,1e7])
    k=law(t)[:,None]*(p[None,:]/1e5)**.4
    v=np.linspace(220,950,7)[:,None];q=np.geomspace(2e3,5e6,6)[None,:]
    result=fit_plog(t,p,k,reaction_order=2,validation=(v,q,law(v)*(q/1e5)**.4))
    assert result.quality.qualified
    np.testing.assert_allclose(result.evaluate(v,q),law(v)*(q/1e5)**.4,rtol=2e-13)
    assert result.chemkin('A + B => C').count('PLOG /')==3
    assert result.evaluate(300,1e5)==pytest.approx(law(300))
    with pytest.raises(ValueError,match='outside'):
        result.evaluate(300,1)


def test_chebyshev_exact_function_validation_and_molar_export():
    t=np.linspace(200,1000,9);p=np.geomspace(1e3,1e7,6)
    def function(t,p):
        return 10**(-10+200/np.asarray(t)+.2*np.log10(p)+10/np.asarray(t)*np.log10(p))
    k=function(t[:,None],p[None,:]);v=np.linspace(230,940,7)[:,None];q=np.geomspace(2e3,5e6,5)[None,:]
    result=fit_chebyshev(t,p,k,degrees=(1,1),reaction_order=2,validation=(v,q,function(v,q)))
    assert result.quality.qualified and result.quality.independent_validation
    np.testing.assert_allclose(result.evaluate(v,q),function(v,q),rtol=2e-13)
    exported=result.chemkin('A + B => C')
    assert 'TCHEB / 200 1000 /' in exported
    assert 'CHEB / 2 2 /' in exported
    # Parse emitted coefficients independently and verify Avogadro conversion.
    rows=[line.split('/')[1].split() for line in exported.splitlines() if line.strip().startswith('CHEB /')][1:]
    coefficients=np.array(rows,float)
    assert coefficients[0,0]-result.coefficients[0,0]==pytest.approx(np.log10(AVOGADRO))


def test_unqualified_export_and_zero_data_are_rejected():
    t=np.linspace(200,1000,12);k=law(t)*(1+.2*np.sin(t/30))
    fit=fit_arrhenius(t,k,relative_tolerance=.001)
    assert not fit.quality.qualified
    with pytest.raises(ValueError,match='unqualified'):
        fit.chemkin_parameters()
    with pytest.raises(ValueError,match='strictly positive'):
        fit_arrhenius(t,np.zeros_like(t))
    with pytest.raises(ValueError,match='rank deficient'):
        fit_chebyshev([200,500],[1,2],np.ones((2,2)),degrees=(3,3))

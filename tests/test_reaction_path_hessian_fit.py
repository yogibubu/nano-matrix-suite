import numpy as np
import pytest
from matrix_architect.reaction_path_hessian_fit import fit_native_hessian_response


def test_native_hessian_response_practical_tolerance_and_derivatives():
    x=np.linspace(-1.,1.,7);a=np.array([x,x*x]).T
    reference=np.diag([100.,200.]);c=np.array([[[10.,1.],[1.,5.]],[[2.,0.],[0.,3.]]])
    h=reference+np.einsum('nk,kij->nij',a,c)
    result=fit_native_hessian_response(a,h,reference_index=3,tolerance=.1,
        basis_labels=['native','native_squared'],hessian_unit='cm^-1')
    assert result.report['ridge']>0.
    assert np.max(abs(result.evaluate(a)-h))<=.1
    np.testing.assert_array_equal(result.evaluate(a[3]),reference)
    point=.2;step=1e-5
    first=(result.evaluate([point+step,(point+step)**2])-result.evaluate([point-step,(point-step)**2]))/(2*step)
    np.testing.assert_allclose(result.evaluate([1.,2*point],1),first,atol=1e-8)
    np.testing.assert_allclose(result.evaluate([0.,2.],2),2*result.coefficients[1])
    assert not result.report['complete_global_potential_qualified']


def test_inadequate_native_functional_basis_fails_without_using_withheld_data():
    x=np.linspace(-1.,1.,7);h=(100.+20*x*x)[:,None,None]
    with pytest.raises(ValueError,match='does not meet'):
        fit_native_hessian_response(x[:,None],h,reference_index=3,tolerance=.1,
            basis_labels=['linear_native_only'],hessian_unit='cm^-1')


def test_declared_physical_response_scales_and_invalid_normalization():
    x=np.linspace(-1.,1.,7);a=np.array([x,x*x]).T;h=(100.+10*x+2*x*x)[:,None,None]
    result=fit_native_hessian_response(a,h,reference_index=3,tolerance=.1,
        basis_labels=['u','u_squared'],hessian_unit='cm^-1',normalization_scales=[.1,.02])
    assert result.report['normalization']=='supplied_physical_function_scale'
    assert np.max(abs(result.evaluate(a)-h))<=.1
    with pytest.raises(ValueError,match='normalization scale'):
        fit_native_hessian_response(a,h,reference_index=3,tolerance=.1,
            basis_labels=['u','u_squared'],hessian_unit='cm^-1',normalization_scales=[1.])


def test_negative_transverse_frequencies_are_rejected_without_clipping():
    from matrix_architect.reaction_path_hessian_fit import transverse_kernel_spectrum
    frequencies,minimum=transverse_kernel_spectrum(np.diag([100.,200.]),[100.,200.])
    np.testing.assert_allclose(frequencies,[100.,200.]);assert minimum>0
    frequencies,minimum=transverse_kernel_spectrum(np.diag([-1.,200.]),[100.,200.])
    assert frequencies is None and minimum<0
    frequencies,minimum=transverse_kernel_spectrum(np.diag([0.,200.]),[100.,200.])
    assert frequencies is None and minimum==0
    with pytest.raises(ValueError):transverse_kernel_spectrum(np.diag([100.,200.]),[-100.,200.])
def test_positive_native_response_retains_physical_tolerance_without_clipping():
    import numpy as np
    import pytest
    from scipy.linalg import expm
    from matrix_architect.reaction_path_hessian_fit import fit_positive_native_hessian_response
    s=np.linspace(-.5,.5,5);design=np.column_stack((s,s*s))
    half=np.diag([1.,2.]);a=np.array([[.2,.1],[.1,-.3]]);b=np.array([[.1,-.05],[-.05,.2]])
    h=np.array([half@expm(x*a+x*x*b)@half for x in s])
    fit=fit_positive_native_hessian_response(design,h,reference_index=2,tolerance=1e-9,
        basis_labels=['u','u2'],hessian_unit='declared native units')
    for x in np.linspace(-1.,1.,11):
        result=fit.evaluate([x,x*x]);assert np.linalg.eigvalsh(result).min()>0
        np.testing.assert_allclose(result,half@expm(x*a+x*x*b)@half,atol=1e-7)
    np.testing.assert_allclose(fit.evaluate([0.,0.]),h[2],atol=1e-14)
    invalid=h.copy();invalid[0]=-np.eye(2)
    with pytest.raises(ValueError,match='positive'):
        fit_positive_native_hessian_response(design,invalid,reference_index=2,tolerance=1e-9,
            basis_labels=['u','u2'],hessian_unit='declared native units')

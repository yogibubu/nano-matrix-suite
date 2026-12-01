"""Single-system diagnostics must delegate to the shared correlated fit."""
from copy import deepcopy
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib import fit_global_lam_spectra
from matrix_rovib.lam_global_fit import fit_lam_measurements,_backend


def problem():
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    seed=deepcopy(request['observations'][0])
    for i in range(6):
        row=deepcopy(seed);row.update(role='validation',frequency_MHz=seed['frequency_MHz']+.02*np.sin(i/3))
        request['observations'].append(row)
    n=len(request['observations']);c=np.eye(n)*.01**2
    c[0,1]=c[1,0]=.2*.01**2
    request['covariance_MHz2']=c.tolist()
    request['variables'][0]['prior']=dict(value=0.,sigma=10.)
    request['options'].update(loss='linear',max_nfev=30)
    return surface,request


def global_request(surface,request):
    v=_backend(surface,request)['variables'][0]
    return dict(schema='matrix.lock.global_lam_spectral_fit.v1',
        datasets=[dict(system='system',request=request)],variables=[dict(name=v['name'],
            initial=v['initial'],scale=v['scale'],targets=[dict(system='system',path=v['path'])])],
        options=request['options'],**{k:request[k] for k in ('structured_discrepancy','qc_acquisition') if k in request})


@pytest.mark.parametrize('kind',['structured_discrepancy','qc_acquisition','both'])
def test_single_adapter_diagnostics_equal_direct_global_fit(kind):
    surface,request=problem();n=len(request['observations'])
    if kind in ('structured_discrepancy','both'):
        request['structured_discrepancy']=dict(features=np.arange(n)[:,None].tolist(),lengthscales=[3.],
            calibration_indices=[2,3,4],validation_indices=[5,6,7])
    if kind in ('qc_acquisition','both'):
        request['qc_acquisition']=dict(candidates=[dict(id='qc',design=[[1.]],noise_covariance=[[1.]])])
    direct=fit_global_lam_spectra({'system':surface},global_request(surface,request))
    adapted=fit_lam_measurements(surface,request).to_dict()
    assert adapted['success'] and direct['success']
    np.testing.assert_allclose(adapted['covariance'],direct['covariance'],rtol=1.e-12)
    assert adapted['chi_square']==pytest.approx(direct['chi_square'],abs=1.e-10)
    for name in ('structured_discrepancy','qc_acquisition'):
        if name in request:assert adapted[name]==direct[name]


def test_single_adapter_rejects_training_rows_in_discrepancy_calibration():
    surface,request=problem();n=len(request['observations'])
    request['structured_discrepancy']=dict(features=np.arange(n)[:,None].tolist(),lengthscales=[3.],
        calibration_indices=[0,2,3],validation_indices=[5,6,7])
    with pytest.raises(ValueError,match='withheld'):
        fit_lam_measurements(surface,request)


@pytest.mark.parametrize('path,value',[
    ('R.0.0.scale',.81),('potential.scale',.73),('F.scale',1.19),('rho.scale',.79),
])
def test_native_scale_jacobians_use_the_unmodified_parameter_reference(path,value):
    from matrix_rovib.lam_global_fit import _measure
    surface,request=problem()
    # Off-zero rho makes its scale an actual physical observable direction.
    from dataclasses import replace
    rho=np.array(surface.rho,copy=True);rho[...,0,0]=.12
    surface=replace(surface,rho=rho)
    request['lam_states']=7
    request['variables']=[dict(path=path,initial=value,scale=.1)]
    request['options'].update(basis_response_states=20,jacobian_scheme='analytic')
    context=_backend(surface,request);x=context['x0']
    _,analytic,_=_measure(context,x,derivatives=True)
    step=1.e-5
    numerical=(_measure(context,x+step,derivatives=False)[0]-_measure(context,x-step,derivatives=False)[0])/(2*step)
    np.testing.assert_allclose(analytic[:,0],numerical,rtol=2.e-5,atol=2.e-5)

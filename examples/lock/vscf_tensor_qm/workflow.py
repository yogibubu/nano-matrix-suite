"""Analytic n-mode fixture: tensor contraction, accuracy and correlated predicates.

This example is a reproducible algorithm qualification, not a molecular QC claim.
Run from the repository root in the source/package environment.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from matrix_rovib import (LAMRotationSurface,NModeCouplingBlock,build_nmode_lam_surface,
    select_nmode_couplings,propagate_nmode_qm_uncertainty,fit_lam_assigned_spectrum)


def run():
    path=np.linspace(-1.,1.,5);active=np.array([-1.,0.,1.])
    x,z=np.meshgrid(path,active,indexing='ij');shape=x.shape
    frequencies=np.column_stack((40+2*path**2,60+path**2))
    surface=LAMRotationSurface(coordinates=(path,active),
        potential_MHz=(10*x*x+30*z*z+.5*frequencies.sum(axis=1)[:,None])*29979.2458,
        F_MHz=np.broadcast_to(np.diag([50000.,70000.]),shape+(2,2)),
        rho=np.zeros(shape+(3,2)),R_MHz=np.broadcast_to(np.diag([1000.,700.,500.]),shape+(3,3)),
        periodic=(False,False))
    def expansion(values,powers):
        return dict(coefficients=values,active_powers=[[0] for _ in powers],contracted_powers=powers,
            coefficient_frame='reference',reference='absolute')
    r=np.zeros((5,2,3,3));r[:,0]=np.diag([1000.,700.,500.]);r[:,1]=np.diag([2.,1.,.5])
    spec=dict(potential_reference='harmonic-transverse-zpe',active_dimension=1,active_grid=active,
        one_mode_coefficients_cm=[np.zeros((5,1)),np.zeros((5,1))],one_mode_powers=[[(4,)],[(4,)]],
        frequencies_cm=frequencies,maximum_quanta=4,tensor_surfaces={
            'R_MHz':expansion(r,[[0,0],[2,0]]),
            'dipole_au':expansion(np.broadcast_to([[1.,.2,.1],[.1,.2,0.]],(5,2,3)),[[0,0],[2,0]])})
    blocks=[NModeCouplingBlock('active-transverse',active_pairs=((0,np.full((5,1),.1),((2,2),),0,0),)),
        NModeCouplingBlock('tiny',active_pairs=((1,np.full((5,1),1e-10),((2,2),),0,0),))]
    request=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=15,variables=[],
        observations=[dict(label=str(k),lower=dict(J=0,reference_index=0),upper=dict(J=1,reference_index=k),
            frequency_MHz=0.,uncertainty_MHz=.01) for k in (1,18,33)])
    selected=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,
        numerical_policy=dict(maximum_vscf_quanta=10,native=dict(axes=['lam_states'])))
    parameters=[dict(name=name,units='MHz',step=.01,targets=[dict(
        path=['specification','tensor_surfaces','R_MHz','coefficients',p,0,axis,axis]) for p in range(5)])
        for name,axis in (('A reference',0),('B reference',1))]
    contracted=build_nmode_lam_surface(surface,spec,blocks)
    outputs=[]
    for axis in (0,1):
        weights=np.zeros(shape+(3,3));weights[...,axis,axis]=1/np.prod(shape)
        outputs.append(dict(name=f'R offset {axis}',field='R_MHz',weights=weights,
            offset=-float(np.sum(weights*contracted.R_MHz)),fit_path=f'R.offset.{axis}.{axis}'))
    covariance=[[4.,-1.2],[-1.2,1.]]
    uncertainty=propagate_nmode_qm_uncertainty(surface,request,spec,blocks,parameters,covariance,
        contracted_outputs=outputs)
    if not uncertainty['qualified'] or not selected.report['qualified']:
        raise RuntimeError('the example did not qualify')
    fit_request=dict(request,variables=[dict(path=o['fit_path'],initial=0.,scale=1.) for o in outputs],
        predicates=uncertainty['predicates'],predicate_covariance=uncertainty['predicate_covariance'])
    fit_request['observations']=[dict(row,frequency_MHz=value) for row,value in
        zip(request['observations'],uncertainty['frequencies_MHz'],strict=True)]
    fitted=fit_lam_assigned_spectrum(contracted,fit_request).payload
    return dict(schema='matrix.lock.vscf_tensor_qm_example.v1',selection=selected.report,
        uncertainty=uncertainty,correlated_predicates_accepted_by_native_fit=bool(fitted['success']),
        scope='analytic supplied fields; represented-grid/LAM and transverse VSCF checks; no molecular prediction accuracy claim')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=run();args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(qualified=result['selection']['qualified'],
        selected=result['selection']['selected_blocks'],uncertainty_qualified=result['uncertainty']['qualified'],
        fit_success=result['correlated_predicates_accepted_by_native_fit'])))

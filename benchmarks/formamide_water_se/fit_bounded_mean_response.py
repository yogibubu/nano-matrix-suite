"""Fit bounded smooth response to predictions of the frozen local source model.

Actual electronic holdouts are read only for validation. No experimental
constant or desired DVR result enters construction or ranking. The BO surface
and complete parent electronic field remain unchanged.
"""
from pathlib import Path
import os,sys,json,itertools
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.periodic_fields import fit_periodic_vector_field,PeriodicQuadraticBath
from matrix_dvr.response_bath import SaturatingPeriodicVectorField,PeriodicResponseQuadraticBath


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote scientific work only')
    root=ROOT/'cartesian_normal_bath';out=root/'bounded_mean_response';out.mkdir(exist_ok=True)
    original=PeriodicQuadraticBath.from_dict(json.loads((root/'predictive_hermite/model.json').read_text()))
    support=np.load(root/'predictive_hermite/support_predictions.npz');q=support['q'];fields=original.evaluate(q);b=fields['response']
    origin=original.evaluate(np.zeros((1,4)),second=True);H=origin['hessian'][0];H1=origin['hessian_first'][0];b1=origin['response_first'][0]
    mixed=np.einsum('ijs,jt->ist',H1,b1);b2=-np.linalg.solve(H,(origin['force_second'][0]+mixed+mixed.swapaxes(-1,-2)).reshape(17,16)).reshape(17,4,4)
    eye=np.eye(4,dtype=int);powers=list(eye);coefficients=list(b1.T)
    for i in range(4):
        for j in range(i,4):powers.append(eye[i]+eye[j]);coefficients.append(b2[:,i,j]*(.5 if i==j else 1.))
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];scale=np.max(abs(q),axis=0)
    amplitudes=np.maximum(3*np.max(abs(b),axis=0),.02);latent=amplitudes*np.arctanh(b/amplitudes)
    actual=np.load(root/'source.npz');g=(actual['force']-actual['force'][0])*219474.6313632;Ha=actual['hessian']*219474.6313632;target=-np.linalg.solve(Ha,g[...,None])[...,0];targetE=.5*np.einsum('pi,pi->p',g,target);held=actual['validation']
    grid=np.load(root/'parent_anchor.npz')['wide_q'];surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((ROOT/'global_angular_chart/damped_periodic_case9.json').read_text()));BO=surface.evaluate(grid,allow_extrapolation=True)
    rows=[]
    for degree,length,ridge in itertools.product((4,6),(.4,.6),(1e-6,.001)):
        residual=[p for p in itertools.product(range(degree+1),repeat=4) if 3<=sum(p)<=degree]
        fitted,audit=fit_periodic_vector_field(q,latent[None],orders=[np.zeros(4,int)],powers=residual,scales=scale,tail_lengths_radian=np.array([length]*3+[1.5]),anchor_powers=powers,anchor_coefficients=coefficients,component_parity=parity,relative_ridge=ridge,derivative_weights=[1.],envelope_power=1)
        model=PeriodicResponseQuadraticBath(original.reference_cholesky,SaturatingPeriodicVectorField(fitted,amplitudes),original.matrix_log)
        label=f'd{degree}_l{length}_r{ridge}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        source=model.evaluate(q);wide=model.evaluate(grid,derivatives=False);v0=model.evaluate(np.zeros((1,4)),second=True)
        row=dict(label=label,source_prediction_response_max_A=float(abs(source['response']-b).max()),held_response_max_A=float(abs(source['response'][held]-target[held]).max()),held_lowering_errors_cm=(source['energy_lowering'][held]-targetE[held]).tolist(),wide_BO_min_cm=float((BO+wide['energy_lowering']).min()),wide_response_max_A=float(abs(wide['response']).max()),parent_force_first_error=float(abs(v0['force_first']-origin['force_first']).max()),parent_force_second_error=float(abs(v0['force_second']-origin['force_second']).max()),fit_audit=audit,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    base.save(out/'comparison.json',rows)
    np.savez_compressed(out/'source_response.npz',q=q,response=b,response_first_origin=b1,response_second_origin=b2,amplitudes=amplitudes)


if __name__=='__main__':main()

"""Resume the largest spectral matrix with S1 as the accuracy target.

Upper roots are auxiliary regularization data, not nuclear surfaces whose
accuracy must equal S1. Continue from saved coefficients with a fixed
sequence of auxiliary weights; external controls remain unread.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,socket,sys
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.hermitian_spectral_fit import fit_hermitian_spectral_jets
from fit_torsions_spectral_matrix import make_design,matrix_value_and_gradient


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','frozen','fourier_module','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    checkpoint=json.loads(a.checkpoint.read_text());frozen=json.loads(a.frozen.read_text());data=frozen['observations'];q=np.asarray([r['phases'] for r in data]);energy=[];scale=10000.
    for point in data:
        b=_read_fchk_blocks(Path(point['path']));n=int(b['ETran scalars'][0]);energy.append(np.asarray(b['ETran state values'])[:16*n].reshape(n,16)[:3,0])
    e=(np.asarray(energy)-data[0]['energy'])*219474.6313705/scale;g=np.asarray([r['gradient'] for r in data])*219474.6313705/scale
    spec=importlib.util.spec_from_file_location('architect_spectral_refinement',a.fourier_module);owner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=owner;spec.loader.exec_module(owner)
    original=checkpoint['candidates'][-1];description=original['specification'];B,records=make_design(owner,q,description,True);parameters=np.asarray(original['coefficients']);response=np.zeros((len(q),3,3));response[:,0,0]=1.;response[:,0,1:]=.5*np.sin(2*q);response[:,1,1]=np.cos(2*q[:,0]);response[:,2,2]=np.cos(2*q[:,1])
    axis=np.linspace(-np.pi/2,np.pi/2,31,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);GB,_=make_design(owner,grid,description,True)
    result=dict(host=socket.getfqdn(),source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),new_electronic_jobs=0,external_control_values_read=False,energy_scale_cm=scale,selection='First checkpoint continuation passing S1 training energy 50 cm-1 and torque 250 cm-1/rad, full data rank and grid floor -50 cm-1; auxiliary-root weights fixed to 0.1,0.03,0.01',candidates=[],selected=None)
    for weight in (.1,.03,.01):
        parameters,audit=fit_hermitian_spectral_jets(B,e,g,starts=[parameters],derivative_weight=.3,anchor_weight=1.,relative_ridge=1e-5,max_nfev=2000,root_weights=[1.,weight,weight],reference_response=response)
        pred,grad=matrix_value_and_gradient(B,parameters);de=e[0,0]-pred[0,0];dg=g[0]-grad[0];pred+=(de+.5*np.sin(2*q)@dg)[:,None];grad+=np.cos(2*q)*dg
        ge,_=matrix_value_and_gradient(GB,parameters);ge+=(de+.5*np.sin(2*grid)@dg)[:,None];minimum=float(ge[:,0].min()*scale);te=float(abs(pred[:,0]-e[:,0]).max()*scale);tg=float(abs(grad-g).max()*scale);passed=audit['data_jacobian_rank']==len(parameters) and te<=50 and tg<=250 and minimum>=-50
        c=dict(auxiliary_weight=weight,specification=description,parameters=len(parameters),data_rank=audit['data_jacobian_rank'],training_maximum_lower_root_energy_error_cm=te,training_maximum_all_root_energy_error_cm=float(abs(pred-e).max()*scale),training_maximum_lower_gradient_error_cm_per_rad=tg,grid_minimum_cm=minimum,grid_maximum_cm=float(ge[:,0].max()*scale),qualified_training_and_shape=passed,coefficients=parameters.tolist(),anchor_correction=[float(de),*dg.tolist()],optimizer_starts=audit['starts']);result['candidates'].append(c)
        if passed:result['selected']=dict(candidate=c,basis=records,coefficients=parameters.tolist(),anchor_correction=[float(de),*dg.tolist()],specification=description,anchored_centroid=True)
        result['status']='training-selected-awaiting-controls' if passed else 'training-or-shape-not-qualified';result['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();a.output.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in c.items() if k not in ('coefficients','optimizer_starts')},flush=True)
        if passed:break

if __name__=='__main__':main()

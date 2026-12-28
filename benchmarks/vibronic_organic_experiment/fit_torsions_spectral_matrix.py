"""Interpolate existing three-root energies using a gauge-periodic matrix.

A scalar Fourier centroid and a real symmetric traceless 3x3 matrix fit the
three existing total energies and S1 torques. Off-diagonal Fourier parities
make every eigenvalue pi-periodic in both rotors. No external control values
are read during fitting or selection. This auxiliary spectral matrix is not
an electronic diabatization.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,socket,sys
import numpy as np
from scipy.linalg import null_space
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.hermitian_spectral_fit import fit_hermitian_spectral_jets


def make_design(owner,q,specification,anchored_centroid=False):
    columns=[];records=[]
    pa,pm,da,dm=specification
    def waves(a,m):return [(2*k,0) for k in range(1,a+1)]+[(0,2*k) for k in range(1,a+1)]+[(2*k,2*l) for k in range(1,m+1) for l in range(-m,m+1) if l]
    def add(label,ww,matrix,constant=True):
        rows=np.asarray([[owner._fourier_constraint_row(v,ww,d) for d in ((),(0,),(1,))] for v in q])
        basis_transform=None
        if not constant:rows=rows[:,:,1:]
        if label=='centroid' and anchored_centroid:
            reference=np.asarray([owner._fourier_constraint_row(np.zeros(2),ww,d) for d in ((),(0,),(1,))])
            basis_transform=null_space(reference);rows=rows@basis_transform
        columns.append(rows[:,:,:,None,None]*matrix)
        records.append(dict(label=label,waves=ww,constant=constant,matrix=matrix.tolist(),columns=rows.shape[-1],basis_transform=None if basis_transform is None else basis_transform.tolist()))
    add('centroid',waves(pa,pm),np.eye(3));add('diagonal-1',waves(da,dm),np.diag([1.,0.,-1.]));add('diagonal-2',waves(da,dm),np.diag([0.,1.,-1.]))
    for label,ww,i,j in [('link-12',[(1,0),(1,2),(1,-2)],0,1),('link-23',[(0,1),(2,1),(2,-1)],1,2),('link-13',[(1,1),(1,-1)],0,2)]:
        matrix=np.zeros((3,3));matrix[i,j]=matrix[j,i]=1.;add(label,ww,matrix,False)
    return np.concatenate(columns,axis=2),records


def matrix_value_and_gradient(design,parameters):
    H=np.einsum('njpab,p->njab',design,parameters,optimize=True);e,v=np.linalg.eigh(H[:,0]);g=np.einsum('na,njab,nb->nj',v[:,:,0],H[:,1:],v[:,:,0],optimize=True)
    return e,g


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen','fourier_module','output'):p.add_argument(key,type=Path)
    p.add_argument('--anchored-objective',action='store_true');a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    previous_result=json.loads(a.output.read_text()) if a.output.exists() else None
    frozen=json.loads(a.frozen.read_text());data=frozen['observations'];q=np.asarray([r['phases'] for r in data]);energy=[]
    if len(data)!=23 or any(r['purpose']!='fit' for r in data):raise ValueError('Only approved training data allowed')
    for point in data:
        b=_read_fchk_blocks(Path(point['path']));n=int(b['ETran scalars'][0]);energy.append(np.asarray(b['ETran state values'])[:16*n].reshape(n,16)[:3,0])
    scale=10000.;e=(np.asarray(energy)-data[0]['energy'])*219474.6313705/scale;g=np.asarray([r['gradient'] for r in data])*219474.6313705/scale
    spec=importlib.util.spec_from_file_location('architect_spectral_matrix',a.fourier_module);owner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=owner;spec.loader.exec_module(owner)
    result=dict(host=socket.getfqdn(),source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol='dvr-sparse-analytic-fit.v1',new_electronic_jobs=0,external_control_values_read=False,energy_scale_cm=scale,anchored_objective=a.anchored_objective,selection='First full-rank model satisfying S1 training energy gate 50 cm-1, S1 torque gate 250 cm-1/rad and full-period grid minimum >= -50 cm-1; upper roots are weighted spectral constraints; fixed increasing analytic basis catalog',candidates=[],selected=None)
    catalog=[(2,1,1,0),(3,1,1,1),(4,1,2,1),(4,2,2,1),(4,2,3,1)]
    axis=np.linspace(-np.pi/2,np.pi/2,31,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis])
    previous_parameters=None;previous_design=None
    if previous_result:
        if previous_result['source_sha256']!=result['source_sha256'] or previous_result.get('anchored_objective',False)!=a.anchored_objective:
            raise ValueError('Resume must retain exact data and objective')
        result=previous_result
        if result['selected'] is not None:return
    for number,description in enumerate(catalog):
        B,records=make_design(owner,q,description,a.anchored_objective)
        if number<len(result['candidates']):
            previous_parameters=np.asarray(result['candidates'][number]['coefficients']);previous_design=B;continue
        np_=B.shape[2];base=np.zeros(np_);ncentroid=records[0]['columns'];Phi=B[:,0,:ncentroid,0,0];base[:ncentroid]=np.linalg.lstsq(Phi,e.mean(axis=1),rcond=1e-10)[0];offset=ncentroid
        base[offset]=e[0,0]-e[0].mean();offset+=records[1]['columns'];base[offset]=e[0,1]-e[0].mean();offset+=records[2]['columns'];starts=[]
        for amplitude in (.03,.15,.4):
            t=base.copy();t[offset]=amplitude;t[offset+records[3]['columns']]=amplitude;starts.append(t)
        if previous_parameters is not None:
            old_H=np.einsum('njpab,p->njab',previous_design,previous_parameters)
            projected=np.linalg.lstsq(np.moveaxis(B,2,-1).reshape(-1,np_),old_H.ravel(),rcond=1e-10)[0]
            starts.insert(0,projected)
        response=None
        if a.anchored_objective:
            response=np.zeros((len(q),3,3));response[:,0,0]=1.;response[:,0,1:]=.5*np.sin(2*q)
            response[:,1,1]=np.cos(2*q[:,0]);response[:,2,2]=np.cos(2*q[:,1])
        ridge=np.ones(np_);parameters,audit=fit_hermitian_spectral_jets(B,e,g,starts=starts,derivative_weight=.3,anchor_weight=1. if a.anchored_objective else 100.,ridge_weights=ridge,relative_ridge=1e-5,max_nfev=1500,root_weights=[1.,.25,.25] if a.anchored_objective else None,reference_response=response)
        previous_parameters=parameters.copy();previous_design=B
        prediction,gradient=matrix_value_and_gradient(B,parameters);de=float(e[0,0]-prediction[0,0]);dg=g[0]-gradient[0]
        correction=de+.5*np.sin(2*q)@dg;correction_g=np.cos(2*q)*dg
        prediction+=correction[:,None];gradient+=correction_g
        train_all=float(abs(prediction-e).max()*scale);train_e=float(abs(prediction[:,0]-e[:,0]).max()*scale);train_g=float(abs(gradient-g).max()*scale)
        GB,_=make_design(owner,grid,description,a.anchored_objective);ge,_=matrix_value_and_gradient(GB,parameters);ge+=(de+.5*np.sin(2*grid)@dg)[:,None];minimum=float(ge[:,0].min()*scale)
        passed=audit['data_jacobian_rank']==np_ and train_e<=50 and train_g<=250 and minimum>=-50
        candidate=dict(specification=description,parameters=np_,data_rank=audit['data_jacobian_rank'],training_maximum_all_root_energy_error_cm=train_all,training_maximum_lower_root_energy_error_cm=train_e,training_maximum_lower_gradient_error_cm_per_rad=train_g,anchor_correction_energy_cm=de*scale,anchor_correction_gradient_cm_per_rad=(dg*scale).tolist(),grid_minimum_cm=minimum,grid_maximum_cm=float(ge[:,0].max()*scale),qualified_training_and_shape=passed,optimizer_starts=audit['starts'],coefficients=parameters.tolist(),anchor_correction=[de,*dg.tolist()])
        result['candidates'].append(candidate);print(candidate,flush=True)
        if passed:result['selected']=dict(candidate=candidate,basis=records,coefficients=parameters.tolist(),anchor_correction=[de,*dg.tolist()],specification=description,anchored_centroid=a.anchored_objective);result['status']='training-selected-awaiting-controls'
        else:result['status']='training-or-shape-not-qualified'
        result['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();a.output.write_text(json.dumps(result,indent=2)+'\n')
        if passed:break

if __name__=='__main__':main()

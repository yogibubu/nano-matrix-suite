"""Fit a smooth periodic two-root energy pair using existing ETran/force data.

Architect supplies every Fourier value and derivative. The fitted scalar
branches are P +/- sqrt(D**2+C**2+floor**2). P and D are pi periodic;
C changes sign under a pi rotor shift, so both energies stay pi periodic.
This is energy interpolation, not a claim of electronic diabatization.
"""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from matrix_gaussian.fchk import _read_fchk_blocks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','reflection','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    sp=importlib.util.spec_from_file_location('architect_fourier_pair',a.fourier_module);ref=importlib.util.module_from_spec(sp);sys.modules[sp.name]=ref;sp.loader.exec_module(ref)
    source=json.loads(a.observations.read_text());phase=np.asarray(json.loads(a.reflection.read_text())['states']['S1']['reflection_origin_radian']);data=source['states']['S1']['observations']
    q=np.asarray([x['phases'] for x in data]);levels=[]
    for point in data:
        f=_read_fchk_blocks(Path(point['path']));n=int(f['ETran scalars'][0]);levels.append(np.asarray(f['ETran state values'])[:16*n].reshape(n,16)[:2,0])
    e=(np.asarray(levels)-data[0]['energy'])*219474.6313705;y=np.column_stack([e,np.asarray([x['gradient'] for x in data])*219474.6313705]);train=np.asarray([x['purpose']=='fit' for x in data]);amplitude=float(e[0,1]-e[0,0]);floor=1e-5
    result={'host':socket.getfqdn(),'new_electronic_jobs':0,'candidates':[],'selected':None,'phase':phase.tolist(),'gap_floor_cm':floor,'observations':data}
    Cwaves=[(1,1),(1,-1)];Crows=np.asarray([[ref._fourier_constraint_row(v+phase,Cwaves,d)[1:] for d in ((),(0,),(1,))] for v in q])
    accepted=[]
    for axial,mixed in ((3,1),(4,1),(3,2),(4,2)):
        Pwaves=[(2*k,0) for k in range(1,axial+1)]+[(0,2*k) for k in range(1,axial+1)]+[(2*k,2*l) for k in range(1,mixed+1) for l in range(-mixed,mixed+1) if l]
        Prows=np.asarray([[ref._fourier_constraint_row(v,Pwaves,d) for d in ((),(0,),(1,))] for v in q]);Dwaves=[(2,0),(0,2)]
        for diagonal in ('cosine','full','coupled'):
            if diagonal=='coupled':Dwaves=[(2,0),(0,2),(2,2),(2,-2)]
            else:Dwaves=[(2,0),(0,2)]
            Drows=np.asarray([[ref._fourier_constraint_row(v+phase,Dwaves,d) for d in ((),(0,),(1,))] for v in q])
            if diagonal=='cosine':Drows=Drows[:,:,:3]
            nd=Drows.shape[-1];design=Prows[:,[0,0,1,2]]
            for length in (.3,1.):
                weight=np.array([1.,1.,length,length]);scale=np.maximum(np.linalg.norm((design[train]*weight[None,:,None]).reshape(-1,design.shape[-1]),axis=0),1e-25);A=design/scale;constraint=A[0,[0,2,3]];free=null_space(constraint)
                system=(A[train]*weight[None,:,None]).reshape(-1,A.shape[-1]);reduced=system@free;rank=int(np.linalg.matrix_rank(reduced));pinv=np.linalg.pinv(constraint,rcond=1e-12)
                if rank!=free.shape[1]:continue
                def solve(parameters,details=False):
                    D=(Drows@parameters[:nd])*amplitude;C=(Crows@parameters[nd:])*amplitude;gap=np.sqrt(D[:,0]**2+C[:,0]**2+floor**2);dg=(D[:,0,None]*D[:,1:]+C[:,0,None]*C[:,1:])/gap[:,None]
                    offset=np.column_stack([-gap,gap,-dg]);part=pinv@(y-offset)[0,[0,2,3]];rhs=((y-offset)[train]*weight).ravel();coeff=part+free@np.linalg.lstsq(reduced,rhs-system@part,rcond=1e-11)[0]
                    if details:return design@(coeff/scale)+offset,coeff/scale
                    return system@coeff-rhs
                starts=[]
                for sign in (-1.,0.,1.):
                    initial=np.zeros(nd+4);initial[1]=.25;initial[2]=-.25;initial[nd:nd+2]=[.25+sign*.01,.25-sign*.01]
                    starts.append(least_squares(solve,initial,bounds=(-10.,10.),max_nfev=700,ftol=1e-10,xtol=1e-10,gtol=1e-6))
                fit=min(starts,key=lambda r:r.fun@r.fun);prediction,coeff=solve(fit.x,True);err=prediction-y;errors={}
                for purpose,mask in (('fit',train),('validation',~train)):
                    errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,2:]).max()),'maximum_second_root_energy_error_cm':float(abs(err[mask,1]).max())}
                s=np.linalg.svd(fit.jac,compute_uv=False);nonlinear_rank=int(sum(s>s[0]*1e-8));qualified=nonlinear_rank==len(fit.x) and all(v['maximum_energy_error_cm']<=50 and v['maximum_gradient_error_cm_per_rad']<=250 for v in errors.values())
                candidate={'axial_order':axial,'mixed_order':mixed,'diagonal_basis':diagonal,'derivative_length':length,'errors':errors,'linear_rank':rank,'linear_free_parameters':free.shape[1],'nonlinear_rank':nonlinear_rank,'nonlinear_parameters':len(fit.x),'qualified':qualified,
                    'centroid_waves':Pwaves,'centroid_coefficients_cm':coeff.tolist(),'diagonal_waves':Dwaves,'diagonal_coefficients_cm':(fit.x[:nd]*amplitude).tolist(),'coupling_waves':Cwaves,'coupling_coefficients_cm':(fit.x[nd:]*amplitude).tolist()}
                result['candidates'].append(candidate);print(axial,mixed,diagonal,length,errors,nonlinear_rank,len(fit.x),qualified,flush=True)
                if qualified:accepted.append(candidate)
        if accepted:break
    if accepted:
        result.update(status='qualified',selected=min(accepted,key=lambda c:(c['linear_free_parameters']+c['nonlinear_parameters'],c['derivative_length'])))
    else:result['status']='fit-validation-not-passed'
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

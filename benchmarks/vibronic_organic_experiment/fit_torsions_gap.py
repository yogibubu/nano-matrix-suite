"""Use the already computed second root to interpolate a near-degenerate S1.

A smooth Fourier centroid and positive squared splitting interpolate the
two adiabatic energies. No coupled-surface nuclear dynamics is implied.
Only training geometries enter parameter estimation; S1 forces retain
their exact reference constraints. S2 energies come from the same GDV jobs.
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
    spec=importlib.util.spec_from_file_location('architect_gap_fit',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.observations.read_text());phases=json.loads(a.reflection.read_text())
    data=source['states']['S1']['observations'];q=np.asarray([x['phases'] for x in data]);phase=np.asarray(phases['states']['S1']['reflection_origin_radian'])
    levels=[]
    for point in data:
        d=_read_fchk_blocks(Path(point['path']));count=int(d['ETran scalars'][0]);levels.append(np.asarray(d['ETran state values'])[:16*count].reshape(count,16)[:2,0])
    levels=(np.asarray(levels)-data[0]['energy'])*219474.6313705
    y=np.column_stack([levels,np.asarray([x['gradient'] for x in data])*219474.6313705]);train=np.asarray([x['purpose']=='fit' for x in data]);gap0=levels[0,1]-levels[0,0]
    report={'host':socket.getfqdn(),'new_electronic_jobs':0,'held_out_points_used_in_objective':False,'source':'First two total ETran energies and S1 gradients from the same approved force jobs','candidates':[],'phase':phase.tolist()}
    for order in (1,2,3,4):
        for mixed in (False,True):
            waves=[(2*k,0) for k in range(1,order+1)]+[(0,2*k) for k in range(1,order+1)]
            if mixed:waves += [(2,2),(2,-2)]
            angular=np.asarray([[ref._fourier_constraint_row(v,waves,d) for d in ((),(0,),(1,))] for v in q])
            def splitting(parameters):
                d,ratio=np.exp(parameters[:2]);beta=parameters[2];theta=q+phase
                t=np.cos(theta)+beta*np.cos(3*theta);dt=-np.sin(theta)-3*beta*np.sin(3*theta)
                v=t[:,0]**2-t[:,1]**2;u=t[:,0]*t[:,1]
                dv=np.column_stack([2*t[:,0]*dt[:,0],-2*t[:,1]*dt[:,1]]);du=np.column_stack([dt[:,0]*t[:,1],t[:,0]*dt[:,1]])
                f=d*d+v*v+(ratio*u)**2;df=2*v[:,None]*dv+2*ratio**2*u[:,None]*du
                factor=gap0/np.sqrt(f[0]);return factor*np.sqrt(f),factor*df/(2*np.sqrt(f[:,None]))
            for derivative_length in (.3,1.):
                weights=np.asarray([1.,1.,derivative_length,derivative_length])
                def solve(parameters,details=False):
                    gap,dgap=splitting(parameters);offset=np.column_stack([-.5*gap,.5*gap,-.5*dgap])
                    design=angular[:,[0,0,1,2]];scale=np.maximum(np.linalg.norm((design[train]*weights[None,:,None]).reshape(-1,design.shape[-1]),axis=0),1e-25)
                    A=design/scale;C=A[0,[0,2,3]];target=(y-offset)[0,[0,2,3]]
                    part=np.linalg.lstsq(C,target,rcond=1e-12)[0];free=null_space(C)
                    system=(A[train]*weights[None,:,None]).reshape(-1,A.shape[-1]);rhs=((y-offset)[train]*weights).ravel();reduced=system@free
                    coeff=part+free@np.linalg.lstsq(reduced,rhs-system@part,rcond=1e-11)[0]
                    if details:return design@(coeff/scale)+offset,coeff/scale,int(np.linalg.matrix_rank(reduced)),free.shape[1]
                    return system@coeff-rhs
                fits=[least_squares(solve,[np.log(delta),np.log(2.),beta],bounds=([np.log(1e-5),np.log(.1),-.45],[np.log(3.),np.log(10.),.45]),max_nfev=250,ftol=1e-10,xtol=1e-10,gtol=1e-6) for delta,beta in ((.01,0.),(.1,.2),(.03,-.2))]
                fit=min(fits,key=lambda f:f.fun@f.fun);prediction,coeff,rank,nfree=solve(fit.x,True);err=prediction-y;errors={}
                for purpose,mask in (('fit',train),('validation',~train)):
                    errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,2:]).max()),'maximum_second_root_energy_error_cm':float(abs(err[mask,1]).max())}
                candidate={'axial_order':order,'mixed':mixed,'derivative_length_radian':derivative_length,'parameters':fit.x.tolist(),'delta':float(np.exp(fit.x[0])),'ratio':float(np.exp(fit.x[1])),'beta':float(fit.x[2]),'gap0_cm':float(gap0),'waves':waves,'centroid_coefficients_cm':coeff.tolist(),'fit_rank':rank,'free_linear_parameters':nfree,'errors':errors,
                    'qualified':rank==nfree and all(e['maximum_energy_error_cm']<=50 and e['maximum_gradient_error_cm_per_rad']<=250 for e in errors.values())}
                report['candidates'].append(candidate);print(order,mixed,derivative_length,errors,flush=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

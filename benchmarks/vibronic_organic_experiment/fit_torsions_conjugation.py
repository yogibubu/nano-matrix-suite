"""Fit smooth adiabatic conjugation features and a periodic Fourier residual.

The square-root feature is the lower eigenvalue shape of a central site
coupled to two terminal sites with couplings proportional to cos(torsion).
It is used as a scalar energy interpolation, not a nonadiabatic model.
All parameter estimation excludes the four reserved points per surface.
"""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','reflection','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('architect_conjugation_fit',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.observations.read_text());phases=json.loads(a.reflection.read_text())
    report={'host':socket.getfqdn(),'new_electronic_jobs':0,'held_out_points_used_in_objective':False,'states':{}}
    for state,record in source['states'].items():
        data=record['observations'];q=np.asarray([x['phases'] for x in data]);phase=np.asarray(phases['states'][state]['reflection_origin_radian'])
        y=np.column_stack([(np.asarray([x['energy'] for x in data])-data[0]['energy'])*219474.6313705,np.asarray([x['gradient'] for x in data])*219474.6313705])
        train=np.asarray([x['purpose']=='fit' for x in data]);candidates=[]
        for order in (1,2,3,4):
            for mixed in (False,True):
                waves=[(2*k,0) for k in range(1,order+1)]+[(0,2*k) for k in range(1,order+1)]
                if mixed:waves += [(2,2),(2,-2)]
                angular=np.asarray([[ref._fourier_constraint_row(v,waves,d) for d in ((),(0,),(1,))] for v in q])
                for shape in ('collective','separate','both'):
                    def design(logdelta):
                        delta=np.exp(logdelta[0]);theta=q+phase;cos2=np.cos(theta)**2;dc=-np.sin(2*theta)
                        cols=[]
                        if shape in ('collective','both'):
                            f=np.sqrt(delta**2+cos2.sum(1));cols.append(np.column_stack([f,dc/(2*f[:,None])]))
                        if shape in ('separate','both'):
                            f=np.sqrt(delta**2+cos2)
                            for j in range(2):
                                column=np.zeros((len(q),3));column[:,0]=f[:,j];column[:,j+1]=dc[:,j]/(2*f[:,j]);cols.append(column)
                        return np.concatenate([angular,np.stack(cols,axis=-1)],axis=-1)
                    for derivative_length in (.3,1.):
                        weights=np.asarray([1.,derivative_length,derivative_length])
                        def solve(logdelta,details=False):
                            D=design(logdelta);scale=np.maximum(np.linalg.norm((D[train]*weights[None,:,None]).reshape(-1,D.shape[-1]),axis=0),1e-25)
                            A=D/scale;C=A[0];part=np.linalg.lstsq(C,y[0],rcond=1e-12)[0];free=null_space(C)
                            system=(A[train]*weights[None,:,None]).reshape(-1,A.shape[-1]);rhs=(y[train]*weights).ravel();reduced=system@free
                            coeff=part+free@np.linalg.lstsq(reduced,rhs-system@part,rcond=1e-11)[0]
                            if details:return D@(coeff/scale),coeff/scale,int(np.linalg.matrix_rank(reduced)),free.shape[1]
                            return system@coeff-rhs
                        fits=[least_squares(solve,[np.log(x)],bounds=([np.log(.005)],[np.log(3.)]),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-6) for x in (.03,.3,1.)]
                        fit=min(fits,key=lambda f:f.fun@f.fun);prediction,coeff,rank,nfree=solve(fit.x,True);err=prediction-y;errors={}
                        for purpose,mask in (('fit',train),('validation',~train)):
                            errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,1:]).max())}
                        c={'axial_order':order,'mixed':mixed,'shape':shape,'derivative_length_radian':derivative_length,'delta':float(np.exp(fit.x[0])),'waves':waves,'coefficients_cm':coeff.tolist(),'fit_rank':rank,'free_linear_parameters':nfree,'training_cost':float(fit.fun@fit.fun),'errors':errors,
                            'qualified':rank==nfree and all(e['maximum_energy_error_cm']<=50 and e['maximum_gradient_error_cm_per_rad']<=250 for e in errors.values())}
                        candidates.append(c)
                        print(state,order,mixed,shape,derivative_length,c['delta'],errors,flush=True)
        report['states'][state]={'reflection_origin_radian':phase.tolist(),'candidates':candidates}
    a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

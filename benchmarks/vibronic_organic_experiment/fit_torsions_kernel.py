"""Inspect the existing periodic Hermite-kernel fitter on finite torsion data."""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('observations','reflection','kernel_module','output'):p.add_argument(name,type=Path)
    p.add_argument('--without-reflection',action='store_true')
    p.add_argument('--period-radian',type=float,default=np.pi)
    a=p.parse_args()
    if not np.isfinite(a.period_radian) or a.period_radian<=0:raise ValueError('Positive finite rotor period required')
    factor=2*np.pi/a.period_radian
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('existing_periodic_kernel',a.kernel_module);ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    records=json.loads(a.observations.read_text());phases=json.loads(a.reflection.read_text());result={'host':socket.getfqdn(),'new_electronic_jobs':0,'states':{}}
    cov=lambda *args:ref.periodic_hermite_covariance(*args,reflection_even=not a.without_reflection)
    orders=np.array([[0,0],[1,0],[0,1]])
    for state,record in records['states'].items():
        data=record['observations'];phase=np.asarray(phases['states'][state]['reflection_origin_radian']);q=factor*(np.asarray([x['phases'] for x in data])+phase)
        y=np.column_stack([(np.asarray([x['energy'] for x in data])-data[0]['energy'])*219474.6313705,np.asarray([x['gradient'] for x in data])*219474.6313705/factor])
        train=np.array([x['purpose']=='fit' for x in data]);train[0]=False;c=np.repeat(q[:1],3,axis=0);ca=orders
        x=np.repeat(q[train],3,axis=0);o=np.tile(orders,(sum(train),1));values=y[train].ravel();candidates=[]
        for length in (.3,.5,.7,1.,1.5,2.,3.):
            ell=np.array([length,length]);Kcc=cov(c,ca,c,ca,ell);coef=np.linalg.solve(Kcc,y[0]);prior=ref.PeriodicHermiteKernelField(c,ca,coef[:,None],ell,reflection_even=not a.without_reflection)
            base=cov(x,o,c,ca,ell)@coef
            for derivative_length in (.3,1.):
                field,audit=ref.fit_periodic_hermite_kernel(x,o,values-base,lengthscales=ell,weights=np.tile([1.,derivative_length,derivative_length],sum(train)),constraint_points=c,constraint_orders=ca,relative_noise=1e-9,reflection_even=not a.without_reflection)
                prediction=np.column_stack([(prior.evaluate(q,order)+field.evaluate(q,order))[:,0] for order in orders]);err=prediction-y;errors={}
                for purpose,mask in (('fit',np.array([x['purpose']=='fit' for x in data])),('validation',~np.array([x['purpose']=='fit' for x in data]))):
                    errors[purpose]={'maximum_energy_error_cm':float(abs(err[mask,0]).max()),'maximum_gradient_error_cm_per_rad':float(abs(err[mask,1:]).max()*factor)}
                candidate={'lengthscale':length,'derivative_length':derivative_length,'audit':audit,'errors':errors,'prior':prior.to_dict(),'correction':field.to_dict(),'qualified':all(e['maximum_energy_error_cm']<=50 and e['maximum_gradient_error_cm_per_rad']<=250 for e in errors.values())}
                candidates.append(candidate);print(state,length,derivative_length,errors,flush=True)
        result['states'][state]={'phase':phase.tolist(),'period_radian':a.period_radian,'angular_factor':factor,'candidates':candidates}
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

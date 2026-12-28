"""Reference, symmetry and finite-derivative audit of a periodic valley."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_hermite import periodic_surface_from_dict


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
    model=periodic_surface_from_dict(json.loads((ROOT/'relaxed_response_refinement/minimum_measured_valley.json').read_text()))
    q=np.radians([[7.,-4.,2.,37.],[-12.,5.,-6.,61.],[0.,0.,0.,0.]])
    eye=np.eye(4,dtype=int);g=np.stack([model.evaluate(q,e) for e in eye],axis=-1)
    H=np.array([[model.evaluate(q,a+b) for b in eye] for a in eye]).transpose(2,0,1);rows=[]
    for h in (2e-5,1e-5):
        fdg=[];fdH=[]
        for i in range(4):
            step=eye[i]*h;fdg.append((model.evaluate(q+step)-model.evaluate(q-step))/(2*h))
            fdH.append(np.stack([(model.evaluate(q+step,e)-model.evaluate(q-step,e))/(2*h) for e in eye],axis=-1))
        fdg=np.stack(fdg,axis=-1);fdH=np.stack(fdH,axis=-1)
        rows.append(dict(step=h,gradient_maximum_error=float(abs(fdg-g).max()),Hessian_maximum_error=float(abs(fdH-H).max()),
            Hessian_relative_error=float(abs(fdH-H).max()/max(1.,abs(H).max()))))
    report=dict(finite_derivatives=rows,reference_Hessian_error=float(abs(H[-1]-model.reference_hessian).max()),
        reflection_energy_error=float(abs(model.evaluate(q)-model.evaluate(-q)).max()),new_QM=0)
    base.save(ROOT/'relaxed_response_refinement/periodic_valley_derivative_audit.json',report);print(json.dumps(report),flush=True)
    if rows[-1]['Hessian_relative_error']>1e-7 or report['reference_Hessian_error']>1e-5 or report['reflection_energy_error']>1e-6:
        raise ValueError('Periodic valley audit failed')


if __name__=='__main__':main()

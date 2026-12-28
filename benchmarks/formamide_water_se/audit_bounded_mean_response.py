"""Scientific derivative, symmetry and source-jet audit of bounded response."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.periodic_fields import PeriodicQuadraticBath


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical work only')
    root=ROOT/'cartesian_normal_bath/bounded_mean_response';path=root/'d4_l0.4_r0.001.json';model=PeriodicQuadraticBath.from_dict(json.loads(path.read_text()))
    q=np.array([[.02,.04,-.03,.08],[.18,-.11,.05,.31],[.4,-.2,.3,-.7]])
    v=model.evaluate(q,second=True);rows=[]
    for h in (2e-5,1e-5):
        errors={}
        for key in ('response','force'):
            first=[];second=[]
            for i in range(4):
                delta=np.eye(4)[i]*h;plus=model.evaluate(q+delta);minus=model.evaluate(q-delta)
                first.append((plus[key]-minus[key])/(2*h));second.append((plus[key+'_first']-minus[key+'_first'])/(2*h))
            fd1=np.stack(first,axis=-1);fd2=np.stack(second,axis=-1)
            errors[key+'_first_max']=float(abs(fd1-v[key+'_first']).max());errors[key+'_second_max']=float(abs(fd2-v[key+'_second']).max())
        rows.append(dict(step=h,**errors))
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];negative=model.evaluate(-q)
    symmetry=float(abs(negative['response']-v['response']*parity).max());roundtrip=PeriodicQuadraticBath.from_dict(model.to_dict()).evaluate(q)
    result=dict(finite_difference=rows,response_reflection_error_A=symmetry,roundtrip_force_max_error=float(abs(roundtrip['force']-v['force']).max()),source_qualification='BO -41.1635 cm^-1 on broad diagnostic; held-out lowering errors +0.8392,+1.7031 cm^-1 and response max 0.006062 A',new_QM=0,final_DeltaVib_ready=False)
    for key in ('response_first_max','response_second_max','force_first_max','force_second_max'):
        if rows[1][key]>rows[0][key]*.4 and rows[1][key]>1e-7:raise ValueError('Finite difference fails second-order reduction: '+key)
    if symmetry>1e-10 or result['roundtrip_force_max_error']>1e-10:raise ValueError('Symmetry or serialization failure')
    base.save(root/'derivative_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

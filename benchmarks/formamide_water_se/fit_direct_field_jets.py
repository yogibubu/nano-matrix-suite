"""Interpolate acquired field jets directly, retaining a hard planar reference.

No fitted predictor is recycled as an electronic observation. Full acquired
transverse Hessians, forces and mixed Hessians constrain the model directly.
Unmeasured third derivatives use the archived baseline continuation only.
"""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_fields import PeriodicVectorField,PeriodicQuadraticBath
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic jet fit only')
    out=ROOT/'relaxed_response_refinement';actual=np.load(ROOT/'global_angular_chart/moving_path_source.npz');old=np.load(out/'old_relaxed_response_jets.npz')
    meta=json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text());order=np.array(meta['bath_order']);parity=np.array(meta['bath_parity']);a=np.array(meta['active_indices']);natural=np.array([i for i in range(21) if i not in a]);ids=4+np.array([np.flatnonzero(natural==i)[0] for i in order])
    original=base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/'eckart_physical_mean_bath/d4_l0.4_r1e-06.json').read_text()))
    cm=219474.6313632;H=actual['hessian_hartree'][:,ids[:,None],ids[None,:]]*cm;cross=actual['hessian_hartree'][:,ids,:4]*cm
    g=actual['gradient_hartree'][:,ids]*cm;g-=g[0];train=~actual['validation'];q=actual['q'][train]
    baseline=original.evaluate(q,second=True);Hs=H[train].copy();Hs[0]=baseline['hessian'][0]
    L=original.reference_cholesky;Li=np.linalg.inv(L);tri=np.tril_indices(17);hp=parity[tri[0]]*parity[tri[1]];eye=np.eye(4,dtype=int)
    nodes=list(q);matrix=[];A1=[];A2=[]
    for point,h in zip(q,Hs):
        e,U=np.linalg.eigh(Li@h@Li.T)
        if e.min()<=0:raise ValueError('Unstable acquired transverse Hessian')
        matrix.append(((U*np.log(e))@U.T)[tri])
        A1.append(np.stack([original.matrix_log.evaluate(point[None],o)[0] for o in eye],axis=-1))
        A2.append(np.array([[original.matrix_log.evaluate(point[None],o+p)[0] for p in eye] for o in eye]).transpose(2,0,1))
    matrix[0]=np.zeros(len(tri[0]))
    for k in range(1,len(q)):
        nodes.append(-q[k]);matrix.append(matrix[k]*hp);A1.append(-A1[k]*hp[:,None]);A2.append(A2[k]*hp[:,None,None])
    source_count=len(nodes)
    for k in range(1,len(old['q'])):
        point=old['q'][k];e,U=np.linalg.eigh(Li@old['hessian'][k]@Li.T);value=((U*np.log(e))@U.T)[tri]
        first=np.stack([original.matrix_log.evaluate(point[None],o)[0] for o in eye],axis=-1)
        second=np.array([[original.matrix_log.evaluate(point[None],o+p)[0] for p in eye] for o in eye]).transpose(2,0,1)
        nodes.extend([point,-point]);matrix.extend([value,value*hp]);A1.extend([first,-first*hp[:,None]]);A2.extend([second,second*hp[:,None,None]])
    lengths=np.array([.35,.35,.35,.7]);logfield=PeriodicShepardHermiteField(np.array(nodes),np.array(matrix),np.array(A1),np.array(A2),lengths,3)
    zero=PeriodicVectorField(np.zeros((1,4),int),np.zeros((1,17)),np.ones(4),np.ones(4),1)
    provider=PeriodicQuadraticBath(L,zero,logfield);v=provider.evaluate(q,second=True)
    response=-np.linalg.solve(Hs,g[train,...,None])[...,0]
    r1=-np.linalg.solve(Hs,(cross[train]+np.einsum('pijs,pj->pis',v['hessian_first'],response)))
    mixed=np.einsum('pijs,pjt->pist',v['hessian_first'],r1)
    rhs=baseline['force_second']+np.einsum('pijst,pj->pist',v['hessian_second'],response)+mixed+mixed.swapaxes(-1,-2)
    r2=-np.linalg.solve(Hs,rhs.reshape(len(q),17,16)).reshape(len(q),17,4,4)
    response[0]=baseline['response'][0];r1[0]=baseline['response_first'][0];r2[0]=baseline['response_second'][0]
    values=list(response);first=list(r1);second=list(r2)
    for k in range(1,len(q)):
        values.append(response[k]*parity);first.append(-r1[k]*parity[:,None]);second.append(r2[k]*parity[:,None,None])
    for k in range(1,len(old['q'])):
        b=old['response'][k];b1=old['response_first'][k];b2=original.evaluate(old['q'][k:k+1],second=True)['response_second'][0]
        values.extend([b,b*parity]);first.extend([b1,-b1*parity[:,None]]);second.extend([b2,b2*parity[:,None,None]])
    field=PeriodicShepardHermiteField(np.array(nodes),np.array(values),np.array(first),np.array(second),lengths,3)
    model=PeriodicResponseQuadraticBath(L,field,logfield);path=out/'direct_acquired_field_jets.json';path.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    pred=model.evaluate(actual['q']);held=actual['validation'];expected=-np.linalg.solve(H,g[...,None])[...,0];quad=-.5*np.einsum('pi,pi->p',g,expected)
    # quad is the positive relaxation energy, so energy_lowering+quad is its
    # signed mismatch. Report it independently from geometric response error.
    report=dict(training_force_max_error_cm=float(abs(pred['force'][train]-g[train]).max()),
        training_Hbb_max_error_cm=float(abs(pred['hessian'][train]-H[train]).max()),
        training_mixed_Hessian_max_error_cm=float(abs(pred['force_first'][train]-cross[train]).max()),
        held_response_max_native=float(abs(pred['response'][held]-expected[held]).max()),
        held_relaxation_energy_errors_cm=(pred['energy_lowering'][held]+quad[held]).tolist(),
        source_nodes=source_count,constrained_Hessian_nodes=len(nodes)-source_count,new_QM=0,
        electronic_holdouts_used=False,final_DeltaVib_ready=False)
    base.save(out/'direct_field_jet_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()

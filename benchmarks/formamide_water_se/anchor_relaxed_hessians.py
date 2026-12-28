"""Anchor the positive transverse Hessian to archived constrained Hessians.

The natural bath directions hold the constrained torsion fixed. Consequently
the archived Lagrangian Hessian transforms directly to their energy Hessian;
no constraint curvature is counted twice. Existing source jets remain exact.
"""
from pathlib import Path
import os,sys,json,hashlib,numpy as np
from scipy.interpolate import CubicSpline
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import AdditivePeriodicResponseField,PeriodicResponseQuadraticBath


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote field transport only')
    out=ROOT/'relaxed_response_refinement';old=np.load(os.environ['IA_ONE_LAM_ARCHIVE'])
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    order=np.array(json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())['bath_order'])
    original=base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_hermite.json').read_text()))
    source=np.load(ROOT/'global_angular_chart/moving_path_source.npz');parity=np.array([1.]*15+[-1.]*2);tri=np.tril_indices(17);hp=parity[tri[0]]*parity[tri[1]]
    Li=np.linalg.inv(original.reference_cholesky);q=[];target=[];Htarget=[];responses=[];response_first=[]
    for k in range(5):
        x=old[f'xyz_{k}_bohr']*.529177210903;natural=path.tree.values(x);tree_x=path.tree.geometry(natural)
        u,_,vt=np.linalg.svd((x-x.mean(0)).T@(tree_x-tree_x.mean(0)));fix=np.diag([1.,1.,np.linalg.det(u@vt)]);R=u@fix@vt;T=np.kron(np.eye(9),R.T)
        H=T@old[f'lagrangian_hessian_{k}']@T.T/.529177210903**2*219474.6313632
        ids=np.r_[path.active_indices,order];D=path.tree.cartesian_jet(tree_x)['tangent'][:,ids]
        Hnatural=D.T@H@D;Hb=Hnatural[4:,4:]
        ev,V=np.linalg.eigh(Li@Hb@Li.T)
        if ev.min()<=0:raise ValueError('Archived constrained bath is unstable')
        A=(V*np.log(ev))@V.T
        theta=natural[path.active_indices]-path.reference_values[path.active_indices];theta=np.arctan2(np.sin(theta),np.cos(theta))
        delta=natural-path.reference_values
        for j,primitive in enumerate(path.tree.primitives):
            if primitive.kind=='dihedral':delta[j]=np.arctan2(np.sin(delta[j]),np.cos(delta[j]))
        permutation=np.array([np.flatnonzero(path.bath_indices==j)[0] for j in order])
        c=path.path_field.evaluate(theta[None])[0,permutation]
        c1=np.stack([path.path_field.evaluate(theta[None],e)[0,permutation] for e in np.eye(4,dtype=int)],axis=-1)
        responses.append(delta[order]-c)
        response_first.append(-np.linalg.solve(Hb,Hnatural[4:,:4])-c1)
        q.append(theta);target.append(A[tri]);Htarget.append(Hb)
    q=np.array(q);target=np.array(target);target[0]=original.matrix_log.evaluate(q[:1])[0]
    np.savez_compressed(out/'old_relaxed_response_jets.npz',q=q,response=np.array(responses),
        response_first=np.array(response_first),hessian=np.array(Htarget))
    correction=target-original.matrix_log.evaluate(q)
    # The reflected branch is exact symmetry, not an additional observation.
    oq=np.vstack([q,-q[1:]]);residual=np.vstack([correction,correction[1:]*hp]);ids=np.argsort(oq[:,3]);curve=CubicSpline(oq[ids,3],residual[ids],axis=0)
    training=source['q'][~source['validation']];nodes=np.vstack([training,-training[1:],oq[1:]])
    n=len(nodes);width=len(tri[0]);value=np.zeros((n,width));first=np.zeros((n,width,4));second=np.zeros((n,width,4,4));start=2*len(training)-1
    value[start:]=residual[1:];first[start:,:,3]=curve(oq[1:,3],1);second[start:,:,3,3]=curve(oq[1:,3],2)
    field=PeriodicShepardHermiteField(nodes,value,first,second,np.array([.35,.35,.35,.7]),3)
    model=PeriodicResponseQuadraticBath(original.reference_cholesky,original.response_field,AdditivePeriodicResponseField((original.matrix_log,field)))
    pathout=out/'response_and_hessian_hermite.json';pathout.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    replay=base.PeriodicQuadraticBath.from_dict(json.loads(pathout.read_text()));pred=replay.evaluate(q,derivatives=False)['hessian']
    errors=[float(abs(a-b).max()) for a,b in zip(pred[1:],Htarget[1:])]
    origin=original.evaluate(np.zeros((1,4)),second=True);new=replay.evaluate(np.zeros((1,4)),second=True)
    report=dict(archived_Hbb_maximum_errors_cm=errors,origin_H_error=float(abs(new['hessian']-origin['hessian']).max()),
        origin_H_first_error=float(abs(new['hessian_first']-origin['hessian_first']).max()),
        source_archive_sha256=hashlib.sha256(Path(os.environ['IA_ONE_LAM_ARCHIVE']).read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256(pathout.read_bytes()).hexdigest(),new_QM=0,electronic_holdouts_used=False,final_DeltaVib_ready=False)
    base.save(out/'hessian_anchor_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()

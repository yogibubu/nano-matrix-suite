"""Bounded periodic local-Hermite comparison on unchanged electronic sources."""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.periodic_fields import PeriodicQuadraticBath
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific fit only')
    root=ROOT/'cartesian_normal_bath';out=root/'local_hermite';out.mkdir(exist_ok=True)
    z=np.load(root/'source.npz');anchor=np.load(root/'parent_anchor.npz');q=z['q'];cm=219474.6313632
    g=(z['force']-z['force'][0])*cm;dg=z['force_first']*cm;H=z['hessian']*cm
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];tri=np.tril_indices(17)
    L=np.linalg.cholesky(H[0]);Li=np.linalg.inv(L);W=Li@H@Li.T;e,V=np.linalg.eigh(W)
    logs=np.einsum('nij,nj,nkj->nik',V,np.log(e),V);hv=logs[:,tri[0],tri[1]]
    h1=np.einsum('ab,bci,dc->adi',Li,anchor['hessian_first_cm_per_A2'],Li)[tri[0],tri[1]]
    g2=np.zeros((13,17,4,4));g2[0]=anchor['force_quadratic_cm_per_A']
    firstH=np.zeros((13,len(tri[0]),4));firstH[0]=h1
    train=~z['validation'];held=z['validation'];ids=np.flatnonzero(train);nonzero=ids[ids!=0]
    nodes=np.vstack([q[ids],-q[nonzero]]);hp=parity[tri[0]]*parity[tri[1]]
    def mirror(value,sign,order):return np.concatenate([value[ids],value[nonzero]*((sign*(-1)**order).reshape((1,-1)+(1,)*order))])
    gv=mirror(g,parity,0);g1=mirror(dg,parity,1);gg2=mirror(g2,parity,2)
    hh=mirror(hv,hp,0);hh1=mirror(firstH,hp,1);hh2=np.zeros((len(nodes),len(tri[0]),4,4))
    actual=-np.linalg.solve(H,g[...,None])[...,0];lower=.5*np.einsum('ni,ni->n',g,actual)
    scale=np.max(abs(q[train]),axis=0);rows=[];models=[]
    for factor,power in itertools.product((.75,1.5,3.),(2,3)):
        lengths=scale*factor
        force=PeriodicShepardHermiteField(nodes,gv,g1,gg2,lengths,power)
        matrix=PeriodicShepardHermiteField(nodes,hh,hh1,hh2,lengths,power)
        model=PeriodicQuadraticBath(L,force,matrix);v=model.evaluate(q,derivatives=False)
        err=v['response']-actual;de=v['energy_lowering']-lower;dh=np.linalg.norm(v['hessian']-H,axis=(1,2))/np.linalg.norm(H,axis=(1,2))
        score=max(float(abs(de[held]).max())/2.,float(abs(err[held]).max())/.005,float(dh[held].max())/.05)
        row=dict(length_factor=factor,power=power,held_response_max_A=float(abs(err[held]).max()),
            held_lowering_errors_cm=de[held].tolist(),held_H_relative_max=float(dh[held].max()),score=score,
            train_force_error_cm_per_A=float(abs(v['force'][train]-g[train]).max()),
            train_H_error_cm_per_A2=float(abs(v['hessian'][train]-H[train]).max()))
        rows.append(row);models.append(model);print('CANDIDATE',json.dumps(row),flush=True)
    selected=int(np.argmin([r['score'] for r in rows]));model=models[selected]
    audit=[]
    points=np.array([q[0],q[11],np.radians([20.,-30.,10.,80.])]);eye=np.eye(4,dtype=int)
    for name,field in (('force',model.force),('matrix_log',model.matrix_log)):
        for h in (1e-4,5e-5):
            first=second=0.
            for i in range(4):
                plus=field.evaluate(points+h*eye[i]);minus=field.evaluate(points-h*eye[i])
                first=max(first,float(abs((plus-minus)/(2*h)-field.evaluate(points,eye[i])).max()))
                for j in range(4):
                    plus=field.evaluate(points+h*eye[i],eye[j]);minus=field.evaluate(points-h*eye[i],eye[j])
                    second=max(second,float(abs((plus-minus)/(2*h)-field.evaluate(points,eye[i]+eye[j])).max()))
            audit.append(dict(field=name,step=h,first_error=first,second_error=second))
    grid=anchor['wide_q'];v=model.evaluate(grid,derivatives=False)
    potential=DampedPeriodicHermiteSurface.from_dict(json.loads((ROOT/'global_angular_chart/damped_periodic_case9.json').read_text()))
    E=potential.evaluate(grid,allow_extrapolation=True)+v['energy_lowering'];k=int(np.argmin(E))
    report=dict(schema='matrix.benchmark.local_normal_bath_fit.v1',source_count=13,training_count=11,holdout_count=2,
        new_QM=0,candidates=rows,selected_index=selected,selected=rows[selected],derivative_audit=audit,
        minimum_wide_BO_cm=float(E[k]),minimum_wide_theta_degrees=np.degrees(grid[k]).tolist(),
        maximum_wide_response_A=float(abs(v['response']).max()),minimum_wide_H_eigenvalue_cm_per_A2=float(np.linalg.eigvalsh(v['hessian']).min()),
        source_qualified=bool(rows[selected]['score']<=1),physical_continuation_qualified=False,final_DeltaVib_ready=False)
    (out/'model.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(out/'wide_diagnostic.npz',q=grid,BO_cm=E,response_A=v['response'])
    print('RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()

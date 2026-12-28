"""Fit positive observed transverse force/kinetic matrices for adiabatic DVR.

All 17 bath coordinates are retained. Full parent cubic and metric first jets
supply declared origin jets; the two reserved geometries remain outside the fit.
"""
import argparse,hashlib,itertools,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','chart','reference','parent-field','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.affine_positive_matrix import fit_affine_positive_matrix
    from matrix_gaussian import read_gaussian_fchk
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    z=np.load(a.source);cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])));order=z['coordinate_order'];active=order[:4];bath=order[4:]
    mass=np.array(read_gaussian_fchk(a.reference).masses_amu);q=z['q'];held=z['validation'];train=~held&~z['reference'];cm=219474.6313632
    K=z['hessian_hartree']*cm;Hb=K[:,4:,4:];P=np.vstack([np.eye(4),-np.linalg.solve(Hb[0],K[0,4:,:4])]);G=[];Gfirst=None
    for i,x in enumerate(z['geometry_A']):
        jet=tree.cartesian_jet(x);D=jet['tangent'][:,order].reshape(len(mass),3,21);DD=jet['second'][:,order][:,:,order].reshape(len(mass),3,21,21) if i==0 else None
        metric=cartesian_internal_rotation_metric(x,mass,D,DD);G.append(metric['kinetic_cm'][4:21,4:21])
        if i==0:Gfirst=np.einsum('ijk,ka->ija',metric['kinetic_first_cm'][4:21,4:21],P)
    G=np.array(G);parent=np.load(a.parent_field);cubic=parent['native_cubic_hartree']*cm;target=parent['relaxed_active_cubic_cm'];errors=[]
    for C in [cubic,cubic[np.ix_(order,order,order)]]:
        errors.append(float(abs(np.einsum('ijk,ia,jb,kc->abc',C,P,P,P)-target).max()))
    choice=int(np.argmin(errors))
    if errors[choice]>1e-5:raise ValueError('Parent cubic coordinate order cannot be verified against its archived Schur contraction')
    if choice:cubic=cubic[np.ix_(order,order,order)]
    Hfirst=np.einsum('ijk,ka->ija',cubic[4:,4:,:],P)
    parities=np.array([-1 if tree.primitives[i].kind=='dihedral' else 1 for i in bath]);offset=-2*z['reference_values'][active];scales=np.max(abs(q[train]),axis=0)
    def zpe(g,h):
        L=np.linalg.cholesky(g);return .5*np.sqrt(np.linalg.eigvalsh(L.swapaxes(-1,-2)@h@L)).sum(axis=-1)
    observed=zpe(G,Hb);np.savez_compressed(out/'observed_source.npz',q=q,H=Hb,G=G,Hfirst=Hfirst,Gfirst=Gfirst,transverse_ZPE_cm=observed,validation=held,reference=z['reference'])
    rows=[];models=[]
    for degree,ridge,first_weight in itertools.product((2,4,6),(1e-6,.001),(0.,.01,.05)):
        powers=[v for v in itertools.product(range(degree+1),repeat=4) if sum(v)<=degree];common=dict(powers=powers,scales=scales,offset=offset,parities=parities,sample_budget=12,ridge=ridge,reference_first_weight=first_weight)
        try:
            h,ha=fit_affine_positive_matrix(q[train],Hb[train],Hb[0],Hfirst,**common);g,ga=fit_affine_positive_matrix(q[train],G[train],G[0],Gfirst,**common)
            hp=h.evaluate(q);gp=g.evaluate(q);pred=zpe(gp,hp);err=pred-observed
        except (ValueError,np.linalg.LinAlgError) as exc:
            print(json.dumps(dict(degree=degree,ridge=ridge,reference_first_weight=first_weight,rejected=str(exc))),flush=True);continue
        hrel=np.linalg.norm(hp-Hb,axis=(1,2))/np.linalg.norm(Hb,axis=(1,2));grel=np.linalg.norm(gp-G,axis=(1,2))/np.linalg.norm(G,axis=(1,2))
        row=dict(degree=degree,ridge=ridge,reference_first_weight=first_weight,validation_ZPE_errors_cm=err[held].tolist(),validation_ZPE_max_cm=float(abs(err[held]).max()),validation_H_relative_max=float(hrel[held].max()),validation_G_relative_max=float(grel[held].max()),training_ZPE_RMS_cm=float(np.sqrt(np.mean(err[train]**2))),H_fit=ha,G_fit=ga)
        rows.append(row);models.append((h,g));print(json.dumps({k:v for k,v in row.items() if k not in ('H_fit','G_fit')}),flush=True)
    if not rows:raise ValueError('No finite positive transverse fit; no DVR launched')
    best=min(range(len(rows)),key=lambda i:max(rows[i]['validation_ZPE_max_cm']/5,rows[i]['validation_H_relative_max']/.05,rows[i]['validation_G_relative_max']/.05));h,g=models[best]
    ready=rows[best]['validation_ZPE_max_cm']<=5 and rows[best]['validation_H_relative_max']<=.05 and rows[best]['validation_G_relative_max']<=.05
    report=dict(new_QM=0,excluded_source_points=['p002'],selected_index=best,selected=rows[best],candidates=rows,ready_for_adiabatic_pilot=bool(ready),parent_cubic_order_verification_errors_cm=errors,
        scope='Harmonic 17-mode adiabatic ZPE from positive matrix fields, not a full coupled 21-mode Hamiltonian or final rotational DeltaVib',
        source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [('source',a.source),('chart',a.chart),('parent_field',a.parent_field),('reference',a.reference),('driver',Path(__file__))]})
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'force_model.json').write_text(json.dumps(h.to_dict(),indent=2)+'\n');(out/'kinetic_model.json').write_text(json.dumps(g.to_dict(),indent=2)+'\n')
    print('SELECTED',json.dumps(rows[best]),flush=True)


if __name__=='__main__':main()

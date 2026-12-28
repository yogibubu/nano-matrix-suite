"""Continue the already fitted local model in a Cartesian normal bundle.

Support locations include held-out GEOMETRIES, but their electronic values
are never used for construction: every support jet is an analytic prediction
of the original ten-point-trained bath and frozen-path surface. Actual held-
out electronic jets are read only after construction, for the source audit.
"""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.periodic_fields import PeriodicVectorField,PeriodicQuadraticBath
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical work only')
    root=ROOT/'cartesian_normal_bath';out=root/'predictive_hermite';out.mkdir(exist_ok=True)
    angular=ROOT/'global_angular_chart';actual=np.load(root/'source.npz');q=actual['q'];anchor=np.load(root/'parent_anchor.npz')
    chart=RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    replay=np.load(angular/'analytic_transport_samples.npz');base=HermiteQuadraticBath.from_dict(json.loads((ROOT/'analytic_4D/hermite_bath_model_positions.json').read_text()))
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads((angular/'active_argument_degree10.json').read_text())),PeriodicEnvelopeMap(np.max(abs(replay['q']),axis=0),.1))
    bath=ReparameterizedBath(SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,.1)),argument)
    v=bath.evaluate(q,allow_extrapolation=True);surface=DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    eye=np.eye(4,dtype=int);gp=[];hp=[];g1=[]
    for k,theta in enumerate(q):
        jet=chart.internal_jet(theta);T=jet['first'];U=jet['second'];ti=np.linalg.inv(T)
        g=np.r_[[surface.evaluate(theta[None],e,allow_extrapolation=True)[0] for e in eye],v['force'][k]]
        H=np.zeros((21,21));H[4:,4:]=v['hessian'][k];H[4:,:4]=v['force_first'][k];H[:4,4:]=H[4:,:4].T
        H[:4,:4]=np.array([[surface.evaluate(theta[None],e+f,allow_extrapolation=True)[0] for f in eye] for e in eye])
        gn=ti.T@g;Hn=ti.T@(H-np.einsum('a,aij->ij',gn,U))@ti
        geometry=chart.geometry(theta);native=chart.path.tree.coordinate_jet(geometry);B=native['first']
        cg=B.T@gn;ch=B.T@Hn@B+np.einsum('a,aij->ij',gn,native['second'])
        Q=actual['frame'][k].reshape(27,17);Q1=actual['frame_first'][k].reshape(27,17,4);X=actual['path_first'][k].reshape(27,4)
        gp.append(Q.T@cg);hp.append(Q.T@ch@Q);g1.append(np.einsum('abi,a->bi',Q1,cg)+Q.T@ch@X)
    gp=np.array(gp);hp=np.array(hp);g1=np.array(g1);gp[0]=0.
    if np.linalg.eigvalsh(hp).min()<=0:raise ValueError('Transformed predictive source loses Cartesian transverse stability')
    L=np.linalg.cholesky(hp[0]);Li=np.linalg.inv(L);e,U=np.linalg.eigh(Li@hp@Li.T)
    logs=np.einsum('nij,nj,nkj->nik',U,np.log(e),U);tri=np.tril_indices(17);hv=logs[:,tri[0],tri[1]]
    hfirst=np.zeros((13,len(tri[0]),4));hfirst[0]=np.einsum('ab,bci,dc->adi',Li,anchor['hessian_first_cm_per_A2'],Li)[tri[0],tri[1]]
    second=np.zeros((13,17,4,4));second[0]=anchor['force_quadratic_cm_per_A']
    parity=np.load(ROOT/'analytic_4D/bath_source_polynomial.npz')['bath_parity'];hparity=parity[tri[0]]*parity[tri[1]]
    nodes=np.vstack([q,-q[1:]])
    def mirror(value,sign,order):return np.concatenate([value,value[1:]*((sign*(-1)**order).reshape((1,-1)+(1,)*order))])
    gv=mirror(gp,parity,0);gg1=mirror(g1,parity,1);gg2=mirror(second,parity,2)
    hh=mirror(hv,hparity,0);hh1=mirror(hfirst,hparity,1);hh2=np.zeros((len(nodes),len(tri[0]),4,4))
    cm=219474.6313632;actualg=(actual['force']-actual['force'][0])*cm;actualH=actual['hessian']*cm
    target=-np.linalg.solve(actualH,actualg[...,None])[...,0];targetlower=.5*np.einsum('ni,ni->n',actualg,target)
    predicted=-np.linalg.solve(hp,gp[...,None])[...,0];predlower=.5*np.einsum('ni,ni->n',gp,predicted)
    held=actual['validation'];scale=np.max(abs(q),axis=0);rows=[];grid=anchor['wide_q']
    for factor,power in itertools.product((.75,1.5,3.),(2,3)):
        model=PeriodicQuadraticBath(L,PeriodicShepardHermiteField(nodes,gv,gg1,gg2,scale*factor,power),
            PeriodicShepardHermiteField(nodes,hh,hh1,hh2,scale*factor,power))
        fields=model.evaluate(grid,derivatives=False);E=surface.evaluate(grid,allow_extrapolation=True)+fields['energy_lowering'];k=int(np.argmin(E))
        label=f'length{factor}_power{power}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        row=dict(label=label,length_factor=factor,power=power,minimum_wide_BO_cm=float(E[k]),
            minimum_wide_degrees=np.degrees(grid[k]).tolist(),maximum_wide_response_A=float(abs(fields['response']).max()),
            minimum_wide_H_eigenvalue_cm_per_A2=float(np.linalg.eigvalsh(fields['hessian']).min()))
        rows.append(row);print('CASE',json.dumps(row),flush=True)
        if factor==1.5 and power==3:
            (out/'model.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
            np.savez_compressed(out/'wide.npz',q=grid,BO_cm=E,response_A=fields['response'])
    report=dict(schema='matrix.benchmark.predictive_normal_bath_continuation.v1',new_QM=0,
        source_support_count=13,electronic_training_count=10,electronic_holdout_count=2,
        support_values='Predictions of previously trained scalar local model; no held-out electronic value enters continuation',
        reference_choice='Fixed before validation: length factor 1.5, inverse-distance power 3',cases=rows,
        held_response_errors_A=(predicted-target)[held].tolist(),held_response_max_A=float(abs((predicted-target)[held]).max()),
        held_lowering_errors_cm=(predlower-targetlower)[held].tolist(),
        held_H_relative_max=float((np.linalg.norm(hp-actualH,axis=(1,2))/np.linalg.norm(actualH,axis=(1,2)))[held].max()),
        original_native_response_tolerance=0.0232778542,original_tolerance_is_not_relabelled_in_cartesian_units=True,
        physical_continuation_qualified=False,final_DeltaVib_ready=False)
    np.savez_compressed(out/'support_predictions.npz',q=q,force_cm_per_A=gp,hessian_cm_per_A2=hp,force_first_cm_per_A=g1)
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()

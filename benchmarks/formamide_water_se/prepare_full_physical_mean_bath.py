"""Physical-valence bath replay of the already trained complete scalar jet.

All source predictions use the ten-point-trained archived field. Two actual
held-out electronic jets enter validation only. Full parent cubic/quartic
archives remain intact; no new QM source or spectrum fitting occurs.
"""
from pathlib import Path
import os,sys,json,itertools
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.periodic_fields import PeriodicVectorField,fit_periodic_vector_field
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import SaturatingPeriodicVectorField,PeriodicResponseQuadraticBath


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote scalar-field replay only')
    angular=ROOT/'global_angular_chart';out=ROOT/'full_physical_mean_bath';out.mkdir(exist_ok=True)
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    actual=np.load(angular/'moving_path_source.npz');q=actual['q'];a=path.active_indices;oldb=path.bath_indices
    parity=np.array([-1 if int(k) in (14,20) else 1 for k in oldb]);order=oldb[np.argsort(parity,kind='stable')[::-1]]
    # Preserve ascending natural order within each reflection-parity group.
    order=np.r_[oldb[parity>0],oldb[parity<0]];parity=np.r_[np.ones(15),-np.ones(2)];permutation=np.array([np.flatnonzero(oldb==k)[0] for k in order])
    replay=np.load(angular/'analytic_transport_samples.npz');old=HermiteQuadraticBath.from_dict(json.loads((ROOT/'analytic_4D/hermite_bath_model_positions.json').read_text()))
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads((angular/'active_argument_degree10.json').read_text())),PeriodicEnvelopeMap(np.max(abs(replay['q']),axis=0),.1))
    oldfield=ReparameterizedBath(SmoothEnvelopeBath(old,SmoothEnvelopeMap(old.scale,.1)),argument);v=oldfield.evaluate(q,allow_extrapolation=True)
    surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()));eye=np.eye(4,dtype=int);predg=[];predH=[]
    for k,theta in enumerate(q):
        jet=chart.internal_jet(theta);T=jet['first'];U=jet['second'];Ti=np.linalg.inv(T)
        g=np.r_[[surface.evaluate(theta[None],e,allow_extrapolation=True)[0] for e in eye],v['force'][k]]
        H=np.zeros((21,21));H[4:,4:]=v['hessian'][k];H[4:,:4]=v['force_first'][k];H[:4,4:]=H[4:,:4].T
        H[:4,:4]=np.array([[surface.evaluate(theta[None],e+f,allow_extrapolation=True)[0] for f in eye] for e in eye])
        gn=Ti.T@g;Hn=Ti.T@(H-np.einsum('a,aij->ij',gn,U))@Ti
        predg.append(gn[order]);predH.append(Hn[np.ix_(order,order)])
    g=np.array(predg);g-=g[0];H=np.array(predH)
    if np.linalg.eigvalsh(H).min()<=0:raise ValueError('Predictive physical-valence bath is not positive')
    cm=219474.6313632
    reference=np.load(ROOT/'physical_mean_bath/full_minimum_reference.npz')
    Hfull=reference['reference_H_full'];C=reference['reference_C_full'];H[0]=Hfull[4:,4:]
    b1=reference['reference_response_first'];b2=reference['reference_response_second'];H1=reference['reference_Hbb_first'];H2=reference['reference_Hbb_second']
    response=-np.linalg.solve(H,g[...,None])[...,0]
    L=np.linalg.cholesky(H[0]);Li=np.linalg.inv(L);e,V=np.linalg.eigh(Li@H@Li.T);logs=np.einsum('nij,nj,nkj->nik',V,np.log(e),V);tri=np.tril_indices(17)
    hp=parity[tri[0]]*parity[tri[1]];hv=logs[:,tri[0],tri[1]];h1=np.zeros((13,len(tri[0]),4));h1[0]=np.einsum('ab,bci,dc->adi',Li,H1,Li)[tri[0],tri[1]]
    B1=np.einsum('ab,bci,dc->adi',Li,H1,Li);B2=np.einsum('ab,bcij,dc->adij',Li,H2,Li)
    A2=B2-.5*(np.einsum('abs,bct->acst',B1,B1)+np.einsum('abt,bcs->acst',B1,B1));h2=np.zeros((25,len(tri[0]),4,4));h2[0]=A2[tri[0],tri[1]]
    nodes=np.vstack([q,-q[1:]]);values=np.vstack([hv,hv[1:]*hp]);first=np.concatenate([h1,-h1[1:]*hp[None,:,None]])
    matrix=PeriodicShepardHermiteField(nodes,values,first,h2,np.max(abs(q),axis=0)*1.5,3)
    amplitude=np.maximum(3*np.max(abs(response),axis=0),.001);latent=amplitude*np.arctanh(response/amplitude)
    ap=list(eye);ac=list(b1.T)
    for i in range(4):
        for j in range(i,4):ap.append(eye[i]+eye[j]);ac.append(b2[:,i,j]*(.5 if i==j else 1.))
    actualg=actual['gradient_hartree'][:,4+permutation]*cm;actualg-=actualg[0];actualH=actual['hessian_hartree'][:,4+permutation[:,None],4+permutation[None,:]]*cm
    target=-np.linalg.solve(actualH,actualg[...,None])[...,0];targetE=.5*np.einsum('pi,pi->p',actualg,target);held=actual['validation']
    wide=np.load(ROOT/'cartesian_normal_bath/parent_anchor.npz')['wide_q'];BO=surface.evaluate(wide,allow_extrapolation=True);rows=[]
    for degree,ell,ridge in itertools.product((4,6),(.4,.6),(1e-6,.001)):
        powers=[p for p in itertools.product(range(degree+1),repeat=4) if 3<=sum(p)<=degree]
        fitted,audit=fit_periodic_vector_field(q,latent[None],orders=[np.zeros(4,int)],powers=powers,scales=np.max(abs(q),axis=0),tail_lengths_radian=np.array([ell]*3+[1.5]),anchor_powers=ap,anchor_coefficients=ac,component_parity=parity,relative_ridge=ridge,derivative_weights=[1.],envelope_power=1)
        model=PeriodicResponseQuadraticBath(L,SaturatingPeriodicVectorField(fitted,amplitude),matrix);label=f'd{degree}_l{ell}_r{ridge}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        src=model.evaluate(q,derivatives=False);w=model.evaluate(wide,derivatives=False)
        row=dict(label=label,source_prediction_response_error_native=float(abs(src['response']-response).max()),held_response_error_native=float(abs(src['response'][held]-target[held]).max()),held_lowering_errors_cm=(src['energy_lowering'][held]-targetE[held]).tolist(),wide_BO_min_cm=float((BO+w['energy_lowering']).min()),response_bounds_native=amplitude.tolist(),new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    base.save(out/'comparison.json',rows);base.save(out/'coordinates.json',dict(bath_order=order.tolist(),bath_parity=parity.tolist(),active_indices=a.tolist(),scope='Exact physical-valence nuclear tree; MORPHEUS fitting coordinates are unchanged'))
    np.savez_compressed(out/'source.npz',q=q,predicted_force=g,predicted_hessian=H,response=response,reference_H=Hfull,reference_C=C,reference_response_first=b1,reference_response_second=b2,masses_amu=actual['masses_amu'],validation=held,bath_order=order)


if __name__=='__main__':main()

"""Replay local relaxed-energy jets before separately continuing bath response.

Full native scalar jets are transformed together. Differentiation samples
only archived analytic functions, never electronic calculations. This avoids
using derivatives of a newly continued response as electronic observations.
"""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.periodic_fields import PeriodicVectorField


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote analytic source replay only')
    angular=ROOT/'global_angular_chart';root=ROOT/'physical_mean_bath';out=root/'original_minimum_jets';out.mkdir(exist_ok=True)
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()));order=np.array(json.loads((root/'coordinates.json').read_text())['bath_order'])
    old=HermiteQuadraticBath.from_dict(json.loads((ROOT/'analytic_4D/hermite_bath_model_positions.json').read_text()));replay=np.load(angular/'analytic_transport_samples.npz')
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads((angular/'active_argument_degree10.json').read_text())),PeriodicEnvelopeMap(np.max(abs(replay['q']),axis=0),.1))
    field=ReparameterizedBath(SmoothEnvelopeBath(old,SmoothEnvelopeMap(old.scale,.1)),argument);surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()));eye=np.eye(4,dtype=int)
    def scalar(points):
        jets=chart.internal_jets(points);v=field.evaluate(points,allow_extrapolation=True);N=len(points)
        E=surface.evaluate(points,allow_extrapolation=True);G=np.stack([surface.evaluate(points,e,allow_extrapolation=True) for e in eye],axis=-1)
        Hqq=np.stack([np.stack([surface.evaluate(points,e+f,allow_extrapolation=True) for f in eye],axis=-1) for e in eye],axis=-2)
        results=[]
        for k in range(N):
            Ti=np.linalg.inv(jets['first'][k]);g=np.r_[G[k],v['force'][k]];H=np.zeros((21,21));H[:4,:4]=Hqq[k];H[4:,4:]=v['hessian'][k];H[4:,:4]=v['force_first'][k];H[:4,4:]=H[4:,:4].T
            gn=Ti.T@g;Hn=Ti.T@(H-np.einsum('a,aij->ij',gn,jets['second'][k]))@Ti
            gb=gn[order]-offset;Hb=Hn[np.ix_(order,order)]
            if np.linalg.eigvalsh(Hb).min()<=0:raise ValueError('Local physical curvature lost stability')
            response=-np.linalg.solve(Hb,gb);results.append(E[k]+.5*gb@response)
        return np.array(results)
    zero=np.zeros((1,4));jets=chart.internal_jets(zero);v=field.evaluate(zero,allow_extrapolation=True);g0=np.r_[[surface.evaluate(zero,e,allow_extrapolation=True)[0] for e in eye],v['force'][0]];offset=(np.linalg.inv(jets['first'][0]).T@g0)[order]
    source=np.load(root/'source.npz');q=source['q'];E=scalar(q);pairs=[(i,j) for i in range(4) for j in range(i+1,4)];[];data=[]
    for step in (1e-4,5e-5):
        shifts=[np.zeros(4),*[sign*np.eye(4)[i]*step for i in range(4) for sign in (-1,1)],*[step*(si*np.eye(4)[i]+sj*np.eye(4)[j]) for i,j in pairs for si in (-1,1) for sj in (-1,1)]]
        values=scalar((q[:,None,:]+np.array(shifts)[None,:,:]).reshape(-1,4)).reshape(len(q),len(shifts));G=np.zeros((13,4));H=np.zeros((13,4,4))
        for i in range(4):
            minus=values[:,1+2*i];plus=values[:,2+2*i];G[:,i]=(plus-minus)/(2*step);H[:,i,i]=(plus-2*values[:,0]+minus)/step**2
        for k,(i,j) in enumerate(pairs):
            v=values[:,9+4*k:13+4*k];H[:,i,j]=H[:,j,i]=(v[:,0]-v[:,1]-v[:,2]+v[:,3])/(4*step**2)
        data.append((G,H));print('STEP',step,float(abs(G).max()),float(abs(H).max()),flush=True)
    difference=dict(gradient_step_change_cm=float(abs(data[1][0]-data[0][0]).max()),hessian_step_change_cm=float(abs(data[1][1]-data[0][1]).max()),new_QM=0)
    G,H=data[-1];ref=source['reference_H'];anchored=ref[:4,:4]-ref[:4,4:]@np.linalg.solve(ref[4:,4:],ref[4:,:4]);difference['parent_Hessian_before_anchor_max_error_cm']=float(abs(H[0]-anchored).max());H[0]=anchored;G[0]=0.;E[0]=0.
    np.savez_compressed(out/'source_minimum.npz',q=q,energy=E,gradient=G,hessian=H,held=source['validation'])
    base.save(out/'finite_source_jet_audit.json',difference);print(json.dumps(difference),flush=True)


if __name__=='__main__':main()

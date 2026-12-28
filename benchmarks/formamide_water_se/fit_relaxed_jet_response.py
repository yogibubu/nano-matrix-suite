"""Use measured mixed Hessians to constrain transverse responses off a valley.

At a constrained transverse stationary point, b'=-Hbb^-1 Hba. The derivative
of the archived moving coordinate origin is subtracted explicitly. Thus the
off-valley slopes come from existing electronic Hessians, not a geometrical
guess or a spectral fit. Unmeasured second response derivatives retain the
baseline model and are labelled as such.
"""
from pathlib import Path
import os,sys,json,numpy as np
from scipy.interpolate import CubicSpline
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath,AdditivePeriodicResponseField


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic response fit only')
    out=ROOT/'relaxed_response_refinement';data=np.load(out/'response_sources.npz');jets=np.load(out/'old_relaxed_response_jets.npz')
    source=np.load(ROOT/'global_angular_chart/moving_path_source.npz');meta=json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text());parity=np.array(meta['bath_parity'])
    original=base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/'eckart_physical_mean_bath/d4_l0.4_r1e-06.json').read_text()))
    anchored=base.PeriodicQuadraticBath.from_dict(json.loads((out/'response_and_hessian_hermite.json').read_text()))
    sourceq=source['q'][~source['validation']];nodes=list(sourceq)+list(-sourceq[1:]);n=len(nodes)
    values=[np.zeros(17) for _ in range(n)];first=[np.zeros((17,4)) for _ in range(n)];second=[np.zeros((17,4,4)) for _ in range(n)]
    hq=jets['q'][1:];old=original.evaluate(hq)
    for k in range(len(hq)):
        dv=jets['response'][k+1]-old['response'][k]
        d1=jets['response_first'][k+1]-old['response_first'][k]
        nodes.extend([hq[k],-hq[k]]);values.extend([dv,dv*parity]);first.extend([d1,-d1*parity[:,None]])
        second.extend([np.zeros((17,4,4)),np.zeros((17,4,4))])
    oldq=data['old_q'];order=np.argsort(oldq[:,3]);curve=CubicSpline(oldq[order,3],data['old_target'][order],axis=0)
    activecurve=CubicSpline(oldq[order,3],oldq[order,:3],axis=0)
    # No Hessians were acquired beyond sixty degrees. Their mixed slopes are
    # continued from the nearest measured endpoint; the geometry and its
    # derivative along the existing relaxed path constrain the water slope.
    for k in np.flatnonzero(abs(oldq[:,3])>np.radians(70)):
        q=oldq[k];nearest=np.argmin(abs(abs(hq[:,3])-abs(q[3])));index=nearest+1
        d1=jets['response_first'][index].copy()
        if q[3]*hq[nearest,3]<0:d1=-d1*parity[:,None]
        d1[:,3]=curve(q[3],1)-d1[:,:3]@activecurve(q[3],1)
        v=original.evaluate(q[None]);nodes.append(q);values.append(data['old_target'][k]-v['response'][0]);first.append(d1-v['response_first'][0]);second.append(np.zeros((17,4,4)))
    field=PeriodicShepardHermiteField(np.array(nodes),np.array(values),np.array(first),np.array(second),np.array([.35,.35,.35,.7]),3)
    model=PeriodicResponseQuadraticBath(original.reference_cholesky,
        AdditivePeriodicResponseField((original.response_field,field)),anchored.matrix_log)
    path=out/'response_measured_mixed_jets.json';path.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
    model=base.PeriodicQuadraticBath.from_dict(json.loads(path.read_text()))
    pred=model.evaluate(source['q'],derivatives=False)['response'];held=source['validation'];p=model.evaluate(hq)
    origin=model.evaluate(np.zeros((1,4)),second=True);ref=original.evaluate(np.zeros((1,4)),second=True)
    report=dict(held_response_max_native=float(abs(pred[held]-data['source_target'][held]).max()),
        old_stationary_response_error=float(abs(p['response']-jets['response'][1:]).max()),
        old_measured_mixed_jet_error=float(abs(p['response_first']-jets['response_first'][1:]).max()),
        reference_first_error=float(abs(origin['response_first']-ref['response_first']).max()),
        reference_second_error=float(abs(origin['response_second']-ref['response_second']).max()),
        mixed_jets_source='Algebraic implicit response from already archived constrained Cartesian Hessians',
        unmeasured_second_response_policy='Unchanged baseline local second jet',new_QM=0,final_DeltaVib_ready=False)
    base.save(out/'measured_mixed_jet_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()

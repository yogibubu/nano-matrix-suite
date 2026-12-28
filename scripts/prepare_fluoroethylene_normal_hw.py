"""Freeze matched R/C Taylor jets from the existing 117-geometry field.

Uses the registered inverse-map pullback and value-only full metric owner.
No electronic jobs and no independent fit in the second coordinate chart.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import ResidentFluoroethyleneField
from rovib_polynomial_control import native_polynomials


def metric_jet(field, step):
    n=len(field.record['frequencies_cm']); eye=np.eye(n); zero=np.zeros((1,n))
    center=field(zero); g0=center.metric_cm[0]
    g1=np.zeros(g0.shape+(n,)); g2=np.zeros(g0.shape+(n,n)); ell1=np.zeros((n,n))
    for i in range(n):
        pair=field(step*np.array([eye[i],-eye[i]]))
        g1[...,i]=(pair.metric_cm[0]-pair.metric_cm[1])/(2*step)
        g2[...,i,i]=(pair.metric_cm[0]+pair.metric_cm[1]-2*g0)/step**2
        ell1[:,i]=(pair.log_density_gradient[0]-pair.log_density_gradient[1])/(2*step)
        for j in range(i):
            vals=field(step*np.array([eye[i]+eye[j],eye[i]-eye[j],-eye[i]+eye[j],-eye[i]-eye[j]])).metric_cm
            g2[...,i,j]=g2[...,j,i]=(vals[0]-vals[1]-vals[2]+vals[3])/(4*step**2)
    return g0,g1,g2,center.log_density_gradient[0],ell1


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--label',default='curvilinear_fit_derivative_only_tracecal4')
    a=ap.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    inputs={name:hashlib.sha256((a.campaign/name).read_bytes()).hexdigest()
            for name in ('reference.json',f'field_{a.label}.npz')}
    identity=dict(inputs=inputs,driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    receipt=a.output/'identity.json'
    if receipt.exists() and json.loads(receipt.read_text())!=identity:
        raise ValueError('frozen normal-coordinate plan changed; preserve completed artifacts')
    receipt.write_text(json.dumps(identity,indent=2)+'\n')
    for name in inputs:
        target=a.output/name
        if not target.exists():os.symlink((a.campaign/name).resolve(),target)
    source=np.load(a.campaign/f'field_{a.label}.npz')
    records=[]
    for chart in ('curvilinear','rectilinear'):
        target=a.output/f'operators_{chart}.npz'
        if target.exists():
            print('RESUME',target,flush=True);continue
        field=ResidentFluoroethyleneField(a.campaign,a.label,chart)
        native_polynomials(a.output,field,a.label)
        if chart=='curvilinear':
            force=[source[f'force{i}_cm'] for i in range(1,5)]
            dipole=[source[f'dipole{i}_debye'] for i in range(4)]
        else:
            pulled=np.load(a.output/'rectilinear_taylor_control.npz')
            force=[pulled[f'F{i}'] for i in range(1,5)]
            dipole=[pulled[f'D{i}'] for i in range(4)]
        coarse=metric_jet(field,.004);fine=metric_jet(field,.002)
        jet=tuple((4*f-c)/3 for f,c in zip(fine,coarse))
        g0,g1,g2,ell,ell1=jet;n=len(ell)
        # Angular momenta are axial: reflection in the molecular plane has
        # signs (-,-,+), unlike the polar Cartesian dipole (+,+,-).
        chars=np.r_[field.record['mode_reflection_characters'],[-1,-1,1]]
        qchars=chars[:n]
        removed=[]
        for degree,g in enumerate((g0,g1,g2)):
            sign=chars[:,None]*chars[None,:]
            for _ in range(degree):sign=sign[...,None]*qchars
            removed.append(float(np.max(abs(g[sign==-1]),initial=0)))
            if removed[-1]>1e-5:
                raise ValueError(('metric symmetry check failed',chart,degree,removed[-1]))
            g[sign==-1]=0
        for g in (g0,g1,g2):g[:]=.5*(g+g.swapaxes(0,1))
        g2[:]=.5*(g2+g2.swapaxes(-1,-2));ell1=.5*(ell1+ell1.T)
        scalar=.25*(np.einsum('iji,j->',g1[:n,:n],ell)+np.einsum('ij,ij->',g0[:n,:n],ell1))+.125*ell@g0[:n,:n]@ell
        np.savez_compressed(target,w=np.array(field.record['frequencies_cm']),
            **{f'F{i+1}':v for i,v in enumerate(force)},
            **{f'd{i}':v for i,v in enumerate(dipole)},G0=g0,G1=g1,G2=g2,
            podolsky=scalar,ell0=ell,ell1=ell1,
            kind='curvilinear-normal' if chart=='curvilinear' else 'rectilinear-watson',
            provenance=f'117 acquired geometries; {a.label}; common-field pullback, F1 retained')
        record=dict(host=host,chart=chart,metric_difference_h002_h004_cm=[float(np.max(abs(f-c))) for f,c in zip(fine[:3],coarse[:3])],
            forbidden_metric_roundoff_cm=removed,podolsky_cm=float(scalar),
            force1_max_cm=float(np.max(abs(force[0]))),force2_normal_residual_cm=float(np.max(abs(force[1]-np.diag(field.record['frequencies_cm'])))),
            output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),electronic_evaluations=0)
        (target.with_suffix('.json')).write_text(json.dumps(record,indent=2)+'\n')
        records.append(record);print(json.dumps(record),flush=True)


if __name__=='__main__':main()

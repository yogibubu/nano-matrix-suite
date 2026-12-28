"""Evaluate an accepted multidimensional PES on an archived exchange path.

The path remains a declared approximation. Permutation projection is performed
on actual Cartesian-equivalent nodes, never by guessing an angular translation
in the integration chart. No electronic acquisition is available here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('surface','chart','path','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--permutation',required=True,help='JSON atom permutation, zero based')
    args=parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified remote compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    cfg=json.loads(args.chart.read_text())
    tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    model=periodic_surface_from_dict(json.loads(args.surface.read_text()))
    active=np.array(cfg['active_indices']);q0=np.array(cfg['reference_values'])
    permutation=np.array(json.loads(args.permutation),int)
    z=np.load(args.path);phi=z['phi_rad'];xyz=z['coordinates_A']
    if (sorted(permutation.tolist())!=list(range(xyz.shape[1])) or len(phi)%2!=1
            or not np.allclose(phi,np.linspace(phi[0],phi[0]+2*np.pi,len(phi)),atol=1e-12)
            or np.max(abs(xyz[-1]-xyz[0]))>1e-9):
        raise ValueError('Uniform closed even-node exchange path and atom permutation required')
    x=xyz[:-1];n=len(x);geometry_error=float(abs(np.roll(x,n//2,axis=0)-x[:,permutation]).max())
    if geometry_error>1e-8:raise ValueError('Half-period shift is not the declared Cartesian permutation')
    q=np.angle(np.exp(1j*(np.array([tree.values(xx)[active] for xx in x])-q0[active])))
    raw=model.evaluate(q,allow_extrapolation=True)
    projected=.5*(raw+np.roll(raw,n//2));shift=float(projected.min());v=projected-shift
    # All nodes below sample the accepted analytic function; none are QM points.
    modes=n//4-1
    A=np.column_stack([np.ones(n),*[np.cos(2*k*phi[:-1]) for k in range(1,modes+1)],
                      *[np.sin(2*k*phi[:-1]) for k in range(1,modes+1)]])
    coef=np.linalg.lstsq(A,v,rcond=1e-12)[0];replay=float(abs(A@coef-v).max())
    if replay>1e-7:raise ValueError('Periodic analytic path representation is unresolved')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    hashes={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in
            [('surface',args.surface),('chart',args.chart),('path',args.path),('driver',Path(__file__))]}
    audit=dict(new_QM=0,diagnostic_only=True,final_DeltaVib_ready=False,
        hydrogen_exchange_closure_A=geometry_error,permutation_zero_based=permutation.tolist(),
        unprojected_exchange_energy_error_cm=float(abs(raw-np.roll(raw,n//2)).max()),
        maximum_projection_change_cm=float(abs(projected-raw).max()),reference_shift_cm=shift,
        Fourier_replay_error_cm=replay,barrier_cm=float(v.max()),source_sha256=hashes,
        scope='Accepted relaxed scalar PES on a prescribed archived Cartesian path. Intrinsic-H quantum averaging and a relaxed coupled metric are not included.')
    np.savez_compressed(out/'torsion_path.npz',**{k:z[k] for k in z.files})
    np.savez_compressed(out/'analytic_potential_samples.npz',q=q,phi_rad=phi[:-1],raw_cm=raw,projected_cm=v)
    (out/'torsion_potential_fit.json').write_text(json.dumps(dict(coefficients_cm1=coef.tolist(),
        source='User-accepted multidimensional analytic PES, Cartesian permutation projected on the archived path',
        new_QM=0,source_sha256=hashes,diagnostic_only=True),indent=2)+'\n')
    (out/'torsion_path_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':main()

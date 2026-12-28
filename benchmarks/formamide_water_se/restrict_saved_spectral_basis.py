"""Nested active-basis controls from saved physical weak-form contractions."""
import argparse,itertools,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--degree',type=int,required=True);p.add_argument('--fourier',type=int,required=True);a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.active_metric_galerkin import ActiveMetricGalerkin
    z=np.load(a.source/'BO_contraction.npz');powers=[v for v in itertools.product(range(a.degree+1),repeat=3) if sum(v)<=a.degree];labels=np.array([(*v,k) for v in powers for k in range(-a.fourier,a.fourier+1)])
    if len(labels)!=len(z['sectors']):raise ValueError('Declared primitive labels do not match saved contraction')
    rows=[]
    for tag in ('short','central','long'):
        H=np.load(a.source/(tag+'_contraction.npz'))['hamiltonian_cm'];base=ActiveMetricGalerkin(H,z['linear_cm'],z['quadratic_cm'],z['transform'],z['sectors'],0.)
        for degree,cutoff in [(a.degree-1,a.fourier-2),(a.degree,a.fourier-2)]:
            ids=np.flatnonzero((labels[:,:3].sum(axis=1)<=degree)&(abs(labels[:,3])<=cutoff));model=base.restrict_primitive_space(ids);result=model.isolated_band_rotational_tensors();rows.append(dict(tag=tag,degree=degree,fourier=cutoff,basis=len(ids),**result));print(tag,degree,cutoff,result['sector_difference_B_plus_C_MHz'],flush=True)
    (a.source/'nested_basis_controls.json').write_text(json.dumps(dict(new_QM=0,reused_completed_contractions=True,source_BO_sha256=hashlib.sha256((a.source/'BO_contraction.npz').read_bytes()).hexdigest(),results=rows),indent=2)+'\n')


if __name__=='__main__':main()

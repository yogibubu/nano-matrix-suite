"""Fit a fixed sensitivity set to all observed collective-transverse ZPEs."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.periodic_kernel_field import fit_periodic_kernel_field
    z=np.load(a.source);q=z['q'].copy();q[:,3]=2*np.angle(np.exp(1j*(z['collective_angle']-z['collective_angle'][0])));use=~z['reference'];y=z['collective_ZPE_cm']-z['collective_ZPE_cm'][0]
    a.output.mkdir(parents=True,exist_ok=True);rows=[]
    for tag,h,w in [('short',.75,3.),('central',1.5,3.),('long',3.,3.)]:
        model,audit=fit_periodic_kernel_field(q[use],y[use],lengths=[h,h,h,w],sample_budget=12)
        path=a.output/(tag+'.json');path.write_text(json.dumps(model.to_dict(),indent=2)+'\n');rows.append(dict(tag=tag,hydrogen_length=h,water_length=w,**audit))
    report=dict(new_QM=0,excluded_source_points=['p002'],used_completed_points=int(sum(use)),reference_ZPE_cm=float(z['collective_ZPE_cm'][0]),
        source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),candidates=rows,
        scope='All eleven observed ZPE values interpolate a fixed function set. No claim of 5 cm-1 independent validation; the original two geometries now enter these transverse functions. Electronic PES unchanged.')
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(rows),flush=True)


if __name__=='__main__':main()

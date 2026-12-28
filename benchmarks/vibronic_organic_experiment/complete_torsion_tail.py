"""Lift outer torsional minima without changing protected electronic data."""
from pathlib import Path
import argparse,hashlib,json,socket
import numpy as np
from scipy.optimize import minimize
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_dvr.periodic_floor_completion import PeriodicRadialFloor,SmoothFloorCompletion


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('frozen','minima','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    f=json.loads(a.frozen.read_text());c=f['candidates'][48];audit=json.loads(a.minima.read_text());minima=next(row['minima'] for row in audit['candidates'] if row['index']==48);low=[m for m in minima if m['energy_cm']<0]
    if len(low)!=2:raise ValueError('Exactly two audited physical low wells expected for this finite case')
    center=np.mean([m['relative_angles_radian'] for m in low],axis=0);base=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']))
    q=np.asarray([row['phases'] for row in f['observations']]);energy=base.evaluate(q)[0];r=(np.sin(q-center)**2).sum(axis=1);offset=-500.;margin=50.;width=20.;coefficient=.95*float(((energy-offset-margin)/(r*r)).min())
    floor=PeriodicRadialFloor(center,coefficient,offset);surface=SmoothFloorCompletion(base,floor,width);e,g,h=surface.evaluate(q);be,bg,bh=base.evaluate(q)
    result=dict(host=socket.getfqdn(),new_electronic_jobs=0,global_fit_still_unqualified=True,source_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),protected_training_points=len(q),maximum_protected_energy_change_cm=float(abs(e-be).max()),maximum_protected_gradient_change_cm_per_rad=float(abs(g-bg).max()),maximum_protected_hessian_change_cm_per_rad2=float(abs(h-bh).max()),model=surface.to_dict(),minima=[])
    for x in np.linspace(-np.pi/2,np.pi/2,11,endpoint=False):
        for y in np.linspace(-np.pi/2,np.pi/2,11,endpoint=False):
            opt=minimize(lambda v:surface.evaluate(v)[:2],[x,y],jac=True,method='BFGS',options=dict(gtol=1e-6,maxiter=300));v=(opt.x+np.pi/2)%np.pi-np.pi/2;ve,vg,vh=surface.evaluate(v);eig=np.linalg.eigvalsh(vh)
            if np.linalg.norm(vg)>1e-2 or eig.min()<=0:continue
            if any(np.linalg.norm((v-np.asarray(m['relative_angles_radian'])+np.pi/2)%np.pi-np.pi/2)<1e-4 for m in result['minima']):continue
            result['minima'].append(dict(relative_angles_radian=v.tolist(),energy_cm=float(ve),curvature_eigenvalues_cm_per_rad2=eig.tolist()))
    result['minima'].sort(key=lambda m:m['energy_cm']);axis=np.linspace(-np.pi/2,np.pi/2,121,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);values=surface.evaluate(grid)[0];result['grid_minimum_cm']=float(values.min());result['grid_maximum_cm']=float(values.max());result['status']='outer-minima-removed' if len(result['minima'])==2 else 'outer-minima-remain';a.output.write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='model'})

if __name__=='__main__':main()

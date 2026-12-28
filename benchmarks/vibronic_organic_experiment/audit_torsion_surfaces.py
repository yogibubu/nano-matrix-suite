"""Audit qualified finite-source torsional Fourier surfaces on Oracle."""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np
from scipy.optimize import minimize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','reflection','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('architect_torsion_audit',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.fit.read_text());phases=json.loads(a.reflection.read_text());result={'host':socket.getfqdn(),'new_electronic_jobs':0,'states':{}}
    for state,record in source['states'].items():
        if record.get('status')!='qualified':result['states'][state]={'status':'awaiting-qualified-fit'};continue
        selected=next(c for c in record['candidates'] if c['name']==record['selected'])
        surface=ref.MultiMinimumFourierSurface.from_dict(selected['surface']);phase=np.asarray(phases['states'][state]['reflection_origin_radian'])
        def value(q):
            e,g,h=surface.derivatives(q);return e*219474.6313705,g*219474.6313705
        minima=[]
        for x in np.linspace(0,np.pi,9,endpoint=False):
            for y in np.linspace(0,np.pi,9,endpoint=False):
                fit=minimize(value,[x,y],jac=True,method='BFGS',options={'gtol':1e-6,'maxiter':300})
                q=(fit.x+np.pi/2)%np.pi-np.pi/2;e,g,h=surface.derivatives(q);eig=np.linalg.eigvalsh(h)*219474.6313705
                if np.linalg.norm(g)*219474.6313705>1e-3 or eig.min()<=0:continue
                if any(np.linalg.norm((q-np.asarray(r['relative_angles_radian'])+np.pi/2)%np.pi-np.pi/2)<1e-4 for r in minima):continue
                absolute=(q+phase+np.pi/2)%np.pi-np.pi/2
                minima.append({'relative_angles_radian':q.tolist(),'plane_angles_degree':np.rad2deg(absolute).tolist(),'energy_cm':e*219474.6313705,'curvature_eigenvalues_cm_per_rad2':eig.tolist()})
        minima.sort(key=lambda r:r['energy_cm'])
        grid=np.linspace(-np.pi/2,np.pi/2,81,endpoint=False);pts=np.asarray([(x,y) for x in grid for y in grid]);energies=np.asarray([value(q)[0] for q in pts])
        closure=max(abs(value(q)[0]-value(q+np.array([np.pi,0]))[0]) for q in pts[::100])
        closure=max(closure,max(abs(value(q)[0]-value(q+np.array([0,np.pi]))[0]) for q in pts[::100]))
        heldout=[]
        for point in record['observations']:
            if point['purpose']!='validation':continue
            heldout.append({'angles_degree':np.rad2deg(point['phases']).tolist(),'qm_energy_cm':(point['energy']-record['observations'][0]['energy'])*219474.6313705,'fitted_energy_cm':value(point['phases'])[0]})
        result['states'][state]={'status':'audited','selected':record['selected'],'minima':minima,'grid_minimum_cm':float(energies.min()),'grid_maximum_cm':float(energies.max()),'periodicity_error_cm':closure,'heldout':heldout,'errors':selected['errors']}
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

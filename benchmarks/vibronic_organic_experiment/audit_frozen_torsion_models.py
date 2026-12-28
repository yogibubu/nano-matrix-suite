"""Audit the periodic domains of already frozen torsional interpolants."""
from pathlib import Path
import argparse,hashlib,json,socket
import numpy as np
from scipy.optimize import minimize
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField as Field


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('frozen',type=Path);p.add_argument('output',type=Path);p.add_argument('--validation',type=Path);p.add_argument('--candidate-index',type=int,action='append');a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    frozen=json.loads(a.frozen.read_text());indices=[i for i,c in enumerate(frozen['candidates']) if c['training_passed']]
    if a.validation:indices=json.loads(a.validation.read_text())['energy_gradient_passing_indices']
    if a.candidate_index is not None:indices=a.candidate_index
    axis=np.linspace(-np.pi/2,np.pi/2,81,endpoint=False);grid=np.array([(x,y) for x in axis for y in axis]);result=dict(host=socket.getfqdn(),frozen_sha256=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),new_electronic_jobs=0,candidates=[])
    for index in indices:
        c=frozen['candidates'][index];fields=[Field.from_dict(c[k]) for k in ('residual_reference','residual_correction')];gap=None if c['gap_model'] is None else LocalAdiabaticPair.from_dict(c['gap_model'])
        def evaluate(q,gradient=False,hessian=False):
            q=np.asarray(q);scalar=q.ndim==1;pts=q.reshape(-1,2);e=np.zeros(len(pts));g=np.zeros((len(pts),2));h=np.zeros((len(pts),2,2))
            if gap is not None:
                splitting,sg,sh=gap.periodic_splitting(pts);e=-.5*(splitting-c['reference_gap']);g=-.5*sg;h=-.5*sh
            for field in fields:
                e+=field.evaluate(2*pts)[:,0]
                if gradient or hessian:
                    for j in range(2):
                        order=np.eye(2,dtype=int)[j];g[:,j]+=2*field.evaluate(2*pts,order)[:,0]
                        if hessian:
                            for k in range(2):h[:,j,k]+=4*field.evaluate(2*pts,order+np.eye(2,dtype=int)[k])[:,0]
            if scalar:e,g,h=e[0],g[0],h[0]
            return (e,g,h) if hessian else (e,g) if gradient else e
        energies=evaluate(grid);closure=float(np.max(abs(evaluate(grid[::200]+[np.pi,0])-energies[::200])))
        row=dict(index=index,family=c['family'],lengthscale=c['lengthscale'],relative_noise=c['relative_noise'],grid_minimum_cm=float(energies.min()),grid_maximum_cm=float(energies.max()),periodicity_error_cm=closure)
        if a.validation or a.candidate_index is not None:
            minima=[]
            for x in np.linspace(-np.pi/2,np.pi/2,9,endpoint=False):
                for y in np.linspace(-np.pi/2,np.pi/2,9,endpoint=False):
                    opt=minimize(lambda v:evaluate(v,True),[x,y],jac=True,method='BFGS',options=dict(gtol=1e-5,maxiter=300));q=(opt.x+np.pi/2)%np.pi-np.pi/2;e,g,h=evaluate(q,True,True);eig=np.linalg.eigvalsh(h)
                    if np.linalg.norm(g)>1e-2 or eig.min()<=0:continue
                    if any(np.linalg.norm((q-np.asarray(m['relative_angles_radian'])+np.pi/2)%np.pi-np.pi/2)<1e-4 for m in minima):continue
                    minima.append(dict(relative_angles_radian=q.tolist(),energy_cm=float(e),curvature_eigenvalues_cm_per_rad2=eig.tolist()))
            row['minima']=sorted(minima,key=lambda m:m['energy_cm'])
        result['candidates'].append(row);print(row,flush=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()

"""Audit minima of the frozen and response-corrected finite torsional models."""
from pathlib import Path
import argparse,importlib.util,json,socket,sys
import numpy as np
from scipy.optimize import minimize
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_trinity.periodic_bath_response import adiabatic_bath_response


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cumulative-fraction',type=float);p.add_argument('root',type=Path);p.add_argument('fourier_module',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    f=json.loads((a.root/'torsion-frozen-44.json').read_text());fit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text())['states']['S0'];plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text());co=np.load(a.root/'torsion-bath-response-44/force-models.npz');spec=importlib.util.spec_from_file_location('fourier_minimum_audit',a.fourier_module);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);lower=m.MultiMinimumFourierSurface.from_dict(next(c for c in fit['candidates'] if c['name']==fit['selected'])['surface']);c=f['candidates'][48];upper=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']));offset=np.deg2rad([8.673265-37.07872,-8.670543+37.07931]);bound=np.deg2rad(75.);report=dict(host=socket.getfqdn(),new_electronic_jobs=0,domain_degree=75.,states={})
    ranking=json.loads((a.root/'torsion-bath-response-44/force-ranking.json').read_text())
    for state in (0,1):
        nmodes=88 if a.cumulative_fraction is None else next(k+1 for k,row in enumerate(ranking['states'][f'S{state}']['ranked_modes']) if row['cumulative_fraction']>=a.cumulative_fraction)
        selected=co[f'order{state}'][:nmodes]
        observation=fit['observations'][0] if state==0 else f['observations'][0];b=_read_fchk_blocks(Path(observation['path']));rotor=RigidRotorMetric(np.array(b['Current cartesian coordinates']).reshape(-1,3),np.array(b['Real atomic weights'])*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']));result={}
        for response in (False,True):
            def value(q):
                actual=np.array(q)+(offset if state==0 else 0);v=lower.derivatives(actual)[0]*219474.6313705 if state==0 else upper.evaluate(actual[None,:])[0][0]
                if response:v+=adiabatic_bath_response(actual[None,:],co[f'coefficients{state}'],co[f'frequencies{state}'],selected_modes=selected,kinetic_cm=rotor.fields(actual[None,:])[0],temperature_K=298.15)['total_cm'][0]
                return float(v)
            minima=[]
            for q0 in np.array(np.meshgrid(*[np.deg2rad([-65,-32,0,32,65])]*2,indexing='ij')).reshape(2,-1).T:
                opt=minimize(value,q0,method='L-BFGS-B',bounds=[(-bound,bound)]*2,options=dict(ftol=1e-12,gtol=1e-6,maxiter=150));q=opt.x
                if any(np.linalg.norm(q-np.array(v['q_radian']))<1e-4 for v in minima):continue
                h=1e-4;axes=np.eye(2)*h;H=np.empty((2,2))
                for i in range(2):
                    for j in range(2):H[i,j]=(value(q+axes[i]+axes[j])-value(q+axes[i]-axes[j])-value(q-axes[i]+axes[j])+value(q-axes[i]-axes[j]))/(4*h*h)
                eigen=np.linalg.eigvalsh(H)
                if min(eigen)<=0:continue
                minima.append(dict(q_radian=q.tolist(),absolute_angle_degree=np.rad2deg(q+np.deg2rad([8.673265,-8.670543])).tolist(),energy_cm=value(q),curvature_eigenvalues_cm=eigen.tolist(),boundary=bool(np.any(abs(q)>bound-1e-4))))
            result['response' if response else 'frozen']=sorted(minima,key=lambda x:x['energy_cm'])
        result['additional_interior_minima']=max(0,sum(not v['boundary'] for v in result['response'])-sum(not v['boundary'] for v in result['frozen']));report['states'][f'S{state}']=result;print('state',state,result,flush=True)
    (a.root/'torsion-bath-response-44'/('minimum-audit.json' if a.cumulative_fraction is None else f'minimum-audit-fraction{round(1000*a.cumulative_fraction)}.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

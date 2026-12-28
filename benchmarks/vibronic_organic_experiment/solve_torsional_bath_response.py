"""Controlled leading adiabatic bath response on the two existing torsional PES.

The electronic acquisition is unchanged. This computes a specified response
model, not a full torsion/bath VCI or a refit to experimental fluorescence.
"""
from pathlib import Path
import argparse,importlib.util,json,socket,sys,time
import numpy as np
from scipy.linalg import eigh
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_trinity.periodic_bath_response import adiabatic_bath_response


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output','fourier_module'):p.add_argument(key,type=Path)
    p.add_argument('--cumulative-fraction',type=float);p.add_argument('--basis-counts',type=int,nargs='+',default=[41,51]);p.add_argument('--mode-counts',type=int,nargs='+',default=[3,6,88]);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    a.output.mkdir(exist_ok=True);f=json.loads((a.root/'torsion-frozen-44.json').read_text());fit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text())['states']['S0'];candidate=next(c for c in fit['candidates'] if c['name']==fit['selected']);plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text());forces=np.load(a.root/'torsion-bath-response-44/force-models.npz');c=f['candidates'][48];upper=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']));spec=importlib.util.spec_from_file_location('fourier_response_reference',a.fourier_module);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);lower=module.MultiMinimumFourierSurface.from_dict(candidate['surface']);offset=np.deg2rad([8.673265-37.07872,-8.670543+37.07931]);report=dict(host=socket.getfqdn(),new_electronic_jobs=0,temperature_K=298.15,model='adiabatic harmonic bath completion plus thermal diagonal Born-Huang displacement response; fixed reference bath FC/HT trace',full_coupled_VCI=False,cases=[])
    ranking=json.loads((a.root/'torsion-bath-response-44/force-ranking.json').read_text())
    for state in (0,1):
        reference=fit['observations'][0] if state==0 else f['observations'][0];blocks=_read_fchk_blocks(Path(reference['path']));rotor=RigidRotorMetric(np.asarray(blocks['Current cartesian coordinates']).reshape(-1,3),np.asarray(blocks['Real atomic weights'])*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']))
        for count in a.basis_counts:
            bound=np.deg2rad(75.);cache={}
            def metric(q):
                if not cache:cache['fields']=rotor.fields(q+(offset if state==0 else 0))
                return cache['fields']
            def potential(q):return np.array([lower.derivatives(x+offset)[0]*219474.6313705 for x in q]) if state==0 else upper.evaluate(q)[0]
            op=CurvilinearSineDVR([[-bound,bound]]*2,[count]*2,[2*count+1]*2,lambda q:metric(q)[0],lambda q:metric(q)[1],potential);size=count*count;unit=np.eye(size).reshape(count,count,size);A=op._transform(unit).reshape(-1,size);D=[op._transform(unit,j).reshape(-1,size)-op.connection[...,j].reshape(-1,1)*A for j in range(2)];G=op.metric.reshape(-1,2,2);H=A.T@(op.potential.ravel()[:,None]*A)
            for i in range(2):H+=.5*D[i].T@sum(G[:,i,j,None]*D[j] for j in range(2))
            H=(H+H.T)/2;del D,unit
            q=op.points+(offset if state==0 else 0);coef=forces[f'coefficients{state}'];freq=forces[f'frequencies{state}'];order=forces[f'order{state}']
            requests=[(str(n),n) for n in a.mode_counts] if a.cumulative_fraction is None else [(f'fraction{round(1000*a.cumulative_fraction)}',next(k+1 for k,row in enumerate(ranking['states'][f'S{state}']['ranked_modes']) if row['cumulative_fraction']>=a.cumulative_fraction))]
            for label,nmodes in requests:
                target=a.output/f'S{state}-modes{label}-basis{count}.npz'
                if target.exists():continue
                started=time.monotonic();response=adiabatic_bath_response(q,coef,freq,selected_modes=order[:nmodes],kinetic_cm=G,temperature_K=298.15);change=response['total_cm'];delta=A.T@(change[:,None]*A);h=H+delta;e,vec=eigh((h+h.T)/2,check_finite=False,driver='evd');np.savez(target,energies_cm=e,sine_coefficients=vec,basis_count=count,bounds=np.array([[-bound,bound]]*2),mode_count=nmodes,selected_modes=order[:nmodes],response_model=report['model']);row=dict(state=f'S{state}',basis_per_rotor=count,bath_modes=nmodes,selection_label=label,lowest_energy_cm=float(e[0]),minimum_potential_with_response_cm=float(np.min(op.potential.ravel()+change)),maximum_relaxation_magnitude_cm=float(-response['relaxation_cm'].min()),maximum_born_huang_cm=float(response['born_huang_cm'].max()),elapsed_seconds=time.monotonic()-started);report['cases'].append(row);(a.output/'response-qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)
            del A,H,op

if __name__=='__main__':main()

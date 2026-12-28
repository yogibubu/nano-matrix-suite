"""Finite active-rotor DVR with the complete complementary harmonic bath.

This ablation restores excluded rotor directions to the harmonic bath; no
molecular vibration is deleted. All dense DVR values use existing fitted PES.
"""
import argparse,hashlib,json,socket
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,null_space
from matrix_architect.multiminimum import MultiMinimumFourierSurface
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair,PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_smith import build_vibronic_esalc_chart,build_gic_b_matrix,evaluate_gic_values
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data,align_gaussian_vibronic_data,gaussian_force_field_in_esalc
from matrix_trinity.vibronic_harmonic import harmonic_vibronic_from_esalc,PHASE_PER_CM_FS
from matrix_trinity.vibronic_subspace import project_esalc_harmonic_state
from matrix_trinity.vibronic_observables import harmonic_operator_spectrum
from matrix_trinity.vibronic_product_trace import project_sine_linear_operators,active_dipole_traces,product_dipole_correlation,broadened_trace
from qualify_torsional_emission import rotor_tangent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','organic','output','executable'):p.add_argument(key,type=Path)
    p.add_argument('--active-indices',nargs='+',type=int,required=True)
    p.add_argument('--phases-s0-deg',nargs='+',type=float,required=True)
    p.add_argument('--phases-s1-deg',nargs='+',type=float,required=True)
    p.add_argument('--basis-counts',nargs='+',type=int,default=[61,81])
    p.add_argument('--expected-host',required=True)
    p.add_argument('--surface-overrides',type=Path,help='Explicit Fourier fields in cm-1: S0/S1 with operation replace or add')
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    active_ids=np.asarray(a.active_indices,int);d=len(active_ids)
    plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text())
    nrotors=len(plan['central_bonds']);phase0=np.deg2rad(a.phases_s0_deg);phase1=np.deg2rad(a.phases_s1_deg);offset=phase1-phase0
    if len(set(active_ids))!=d or d<1 or min(active_ids)<0 or max(active_ids)>=nrotors or phase0.shape!=(nrotors,) or phase1.shape!=(nrotors,):raise ValueError('Valid rotor subset and all reference phases required')
    manifest=dict(active_indices=active_ids.tolist(),phase0=phase0.tolist(),phase1=phase1.tolist(),basis_counts=a.basis_counts,
        source_sha256=hashlib.sha256((a.root/'torsion-frozen-44.json').read_bytes()).hexdigest(),
        surface_override_sha256=None if a.surface_overrides is None else hashlib.sha256(a.surface_overrides.read_bytes()).hexdigest())
    identity=a.output/'identity.json'
    if identity.exists() and json.loads(identity.read_text())!=manifest:raise ValueError('Preserve existing ablation identity')
    identity.write_text(json.dumps(manifest,indent=2)+'\n')
    chart=build_vibronic_esalc_chart(a.organic/'inputs/p-terphenyl.xyzin');states=[];data=[];backs=[]
    for label in ('S0','S1'):
        value=read_gaussian_vibronic_data(next((a.organic/'inputs/inputs').glob('p-terphenyl*'+label+'-f.fchk')))
        value=align_gaussian_vibronic_data(value,data[0] if data else dict(value,coordinates_bohr=np.asarray(chart.reference_coordinates_angstrom)/.529177210903))
        state,back,_=gaussian_force_field_in_esalc(value,chart);states.append(state);data.append(value);backs.append(back)
    B=np.asarray(build_gic_b_matrix(chart,coordinates_angstrom=data[1]['coordinates_bohr']*.529177210903).rows)*.529177210903
    tangent=rotor_tangent(data[1]['coordinates_bohr'],plan)[:,active_ids]
    active=np.linalg.qr(B@tangent)[0];bath=null_space(active.T)
    rotated=data[1]['coordinates_bohr'].copy()
    for j in active_ids:
        left,right=plan['central_bonds'][j];ids=plan['rotating_atom_indices_zero_based'][j]
        axis=rotated[right-1]-rotated[left-1];axis/=np.linalg.norm(axis);angle=-offset[j]
        r=rotated[ids]-rotated[left-1]
        rotated[ids]=rotated[left-1]+r*np.cos(angle)+np.cross(axis,r)*np.sin(angle)+(r@axis)[:,None]*axis*(1-np.cos(angle))
    references=[states[0].reference_esalc,evaluate_gic_values(chart,coordinates_angstrom=rotated*.529177210903)]
    projected=[project_esalc_harmonic_state(s,bath,reference_esalc=r) for s,r in zip(states,references)]
    electronic=data[1]['electronic'];mu=electronic['transition_dipole_au'];gradient=electronic['electric_gradient_cartesian']
    model=harmonic_vibronic_from_esalc(*projected,electronic_gap_cm=(data[1]['energy_hartree']-data[0]['energy_hartree'])*219474.6313705,
        transition_dipole_au=mu,transition_gradient_esalc_au=gradient@backs[1]@bath,transition_reference_esalc=bath.T@references[1])
    times=np.arange(2049)*.25
    bank_path=a.output/'bath-bank.npz'
    if bank_path.exists():
        z=np.load(bank_path);bank=z['correlations'];origin=float(z['origin'])
    else:
        constants=np.r_[1.,model.transition_dipole_au-mu];derivatives=np.vstack([np.zeros((1,bath.shape[1])),model.transition_gradient_dimensionless_au])
        forms=np.zeros((5,4,4));forms[0,0,0]=1;forms[1,1:,1:]=np.eye(3)
        for j in range(3):forms[j+2,0,j+1]=forms[j+2,j+1,0]=1
        z=harmonic_operator_spectrum(model,constants,forms,gradients=derivatives,method='TD',kind='emission',temperature_K=298.15,time_step_fs=.25,time_points=len(times),gaussian_sigma_cm=100.,backend='cpp',native_executable=a.executable)
        bank=z['correlations']*np.exp(1j*z['origin_cm']*PHASE_PER_CM_FS*times);origin=z['origin_cm']
        np.savez(bank_path,correlations=bank,origin=origin,times=times)
    frozen=json.loads((a.root/'torsion-frozen-44.json').read_text());c=frozen['candidates'][48]
    upper=PeriodicGapResidualSurface(LocalAdiabaticPair.from_dict(c['gap_model']),c['reference_gap'],PeriodicHermiteKernelField.from_dict(c['residual_reference']),PeriodicHermiteKernelField.from_dict(c['residual_correction']))
    lowerfit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text())['states']['S0'];candidate=next(c for c in lowerfit['candidates'] if c['name']==lowerfit['selected'])
    lower=MultiMinimumFourierSurface.from_dict(candidate['surface'])
    overrides={} if a.surface_overrides is None else json.loads(a.surface_overrides.read_text())
    override_fields={key:MultiMinimumFourierSurface.from_dict(row['surface_cm']) for key,row in overrides.items()}
    if any(row['operation'] not in ('replace','add') for row in overrides.values()):raise ValueError('Explicit add/replace potential operation required')
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,active_rotors=active_ids.tolist(),harmonic_bath_modes=bath.shape[1],total_modes=bath.shape[1]+d,
        temperature_K=298.15,sigma_cm=100.,full_FCHT=True,bath_response=False,
        scope='One or more explicit rigid-rotor DVR coordinates; every excluded rotor restored to the harmonic bath. Matched baseline before adiabatic/displaced-bath response.',cases=[])
    for count in a.basis_counts:
        spectra=[];bounds=np.array([[-np.deg2rad(75.),np.deg2rad(75.)]]*d)
        for state in (0,1):
            target=a.output/f'S{state}-basis{count}.npz'
            if target.exists():
                z=np.load(target);spectra.append((z['energies_cm'],z['sine_coefficients']));continue
            rotor=RigidRotorMetric(data[state]['coordinates_bohr'],data[state]['masses_amu']*1822.888486209,
                tuple(tuple(v-1 for v in plan['central_bonds'][j]) for j in active_ids),tuple(tuple(plan['rotating_atom_indices_zero_based'][j]) for j in active_ids))
            cache={}
            def metric(q):
                if not cache:cache['fields']=rotor.fields(q+(offset[active_ids] if state==0 else 0))
                return cache['fields']
            def potential(q):
                full=np.zeros((len(q),nrotors));full[:,active_ids]=q+(offset[active_ids] if state==0 else 0)
                values=np.array([lower.derivatives(x)[0]*219474.6313705 for x in full]) if state==0 else upper.evaluate(full)[0]
                key=f'S{state}'
                if key in override_fields:
                    change=np.array([override_fields[key].derivatives(x)[0] for x in full])
                    values=change if overrides[key]['operation']=='replace' else values+change
                return values
            op=CurvilinearSineDVR(bounds,[count]*d,[2*count+1]*d,lambda q:metric(q)[0],lambda q:metric(q)[1],potential)
            size=count**d;unit=np.eye(size).reshape((count,)*d+(size,));A=op._transform(unit).reshape(-1,size)
            D=[op._transform(unit,j).reshape(-1,size)-op.connection[...,j].reshape(-1,1)*A for j in range(d)];G=op.metric.reshape(-1,d,d)
            H=A.T@(op.potential.ravel()[:,None]*A)
            for j in range(d):H+=.5*D[j].T@sum(G[:,j,k,None]*D[k] for k in range(d))
            e,v=eigh((H+H.T)/2,check_finite=False);spectra.append((e,v));np.savez(target,energies_cm=e,sine_coefficients=v)
        e0,v0=spectra[0];e1,v1=spectra[1];pop=np.exp(-(e1-e1[0])/(.6950348004861274*298.15));pop/=pop.sum();keep=min(len(pop),int(np.searchsorted(np.cumsum(pop),1-1e-9)+1))
        overlap,dipole=project_sine_linear_operators(v1[:,:keep],v0,[count]*d,bounds,mu,gradient@tangent)
        active_traces,diag=active_dipole_traces(e1[:keep],e0,overlap,dipole,pop[:keep],times)
        corr=sum(product_dipole_correlation(active_traces,bank).values());x,y=broadened_trace(corr,times,origin,fft_padding_factor=4);live=(x>14000)&(x<52000)
        path=a.output/f'emission-basis{count}.tsv';np.savetxt(path,np.c_[x[live],y[live]],header='photon_cm dipole_strength_density')
        row=dict(basis_per_active_coordinate=count,profile=str(path),retained_initial_states=keep,discarded_initial_population=float(pop[keep:].sum()),active_sum_rule=diag,first_excitation_S0_cm=float(e0[1]-e0[0]),first_excitation_S1_cm=float(e1[1]-e1[0]))
        report['cases'].append(row);(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(row,flush=True)


if __name__=='__main__':main()

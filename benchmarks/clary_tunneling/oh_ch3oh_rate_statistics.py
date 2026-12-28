"""Statistical sectors for the two OH + methanol channels, on verified Oracle.

Existing HDC, frozen Wang--Landau, matched reservoirs, DVR spectra and quantum
rotor owners are used. This module does not assert pressure-dependent kinetics.
"""
from pathlib import Path
import argparse,json,pickle
from dataclasses import replace
from acquire_oh_ch3oh_internal_fields import save
from oh_ch3oh_periodic_geometry import configure_dvr

T=(200.,250.,298.,350.,400.,500.,600.)


def bound_statistics(job,model,folder):
    import numpy as np
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
    beta=1.4387768775039338/np.array(T)
    identity=__import__('hashlib').sha256(pickle.dumps(model)).hexdigest()
    target=folder/'statistics.json'
    if target.exists():
        result=json.loads(target.read_text())
        if result['model_sha256']!=identity:raise ValueError('statistical source changed')
        return result
    certified,_=_certified_polynomial_cutoff(model.fundamentals_cm,model.x_matrix_cm,None,7)
    cutoff=min(6,certified)
    if cutoff<2:raise ValueError('HDC domain cannot support a two-shell convergence test')
    matched={}
    for shell in (cutoff-1,cutoff):
        matched[shell]=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=shell,max_partition_states=150000)
    checkpoint=folder/'WL_checkpoint.pickle'
    controls=dict(max_total_quanta=cutoff,energy_bins=96,window_bins=None,ladders=8,
        adaptation_steps=1000000,measurement_steps=1500000,burn_in_steps=50000,
        target_log_modification_factor=.001,partition_relative_standard_error=.01,seed=307301,
        energy_max_cm=_certified_polynomial_cutoff(model.fundamentals_cm,model.x_matrix_cm,None,cutoff)[1])
    if checkpoint.exists():controls['resume']=pickle.loads(checkpoint.read_bytes())
    sample=sample_hdc_windowed_wang_landau(model,temperatures_K=T,**controls)
    wl=sample['sampling'];checkpoint.write_bytes(pickle.dumps(wl.checkpoint))
    m=matched[cutoff]
    with np.errstate(divide='ignore'):
        finite=m['log_partition']+np.log1p(-m['tail_fraction'])
        tail=m['log_partition']+np.log(m['tail_fraction'])
    complete=np.logaddexp(sample['log_partition_vibrational'],tail)
    error=np.expm1(sample['log_partition_vibrational']-finite)
    shell_error=np.expm1(matched[cutoff-1]['log_partition']-m['log_partition'])
    result=dict(model_sha256=identity,temperatures_K=T,complete_log_partition=complete,
        WL_finite_relative_error=error,WL_relative_standard_error=wl.partition_standard_error/wl.partition_sums,
        tail_shell_relative_change=shell_error,tail_fraction=m['tail_fraction'],shell=cutoff,
        sampling_converged=sample['converged'],qualified=bool(sample['converged'] and max(abs(error))<.02 and max(abs(shell_error))<.01),
        diagnostics=wl.diagnostics,zero_point_cm=model.zero_point_cm)
    np.savez_compressed(folder/'WL_DOS.npz',energy_bin_edges_cm=wl.energy_bin_edges_cm,density_of_states=wl.density_of_states)
    save(target,result);print(folder.name,'statistics',result['qualified'],'WL error',max(abs(error)),'tail change',max(abs(shell_error)),flush=True)
    return result


def rotor(job,name,xyz,masses,sigma=1.):
    import numpy as np
    from scipy.special import logsumexp,erfc
    from scipy.constants import hbar,h,c,atomic_mass
    from matrix_rovib.native_rotor import NativeRotorParameters,rotational_hamiltonian,rotational_energy_levels,centrifugal_distortion_operators,angular_momentum_operators
    folder=job/'output/rate_assembly'/name;folder.mkdir(exist_ok=True)
    path=folder/'quantum_rotor.npz'
    if path.exists():return dict(np.load(path))
    x=xyz-np.average(xyz,axis=0,weights=masses)
    tensor=np.eye(3)*np.sum(masses[:,None]*x*x)-np.einsum('a,ai,aj->ij',masses,x,x)
    moments=np.linalg.eigvalsh(tensor);beta=1.4387768775039338/np.array(T)
    if moments[0]<1.e-9:
        B=hbar*hbar/(2*moments[-1]*atomic_mass*1e-20)/(h*c*100)
        maximum=int(np.ceil(np.sqrt(40/(min(beta)*B))));J=np.arange(maximum+1)
        energies=B*J*(J+1);weights=(2*J+1)/sigma
        # A conservative common (2J+1)^2 envelope also bounds a linear rotor.
        smallest=B;constants=np.array([np.nan,B*29979.2458,B*29979.2458])
    else:
        constants=hbar*hbar/(2*moments*atomic_mass*1e-20)/h/1e6
        pars=NativeRotorParameters(*constants);smallest=constants[-1]/29979.2458
        maximum=int(np.ceil(np.sqrt(40/(min(beta)*smallest))))
        energies=[];weights=[]
        for J in range(maximum+1):
            values=rotational_energy_levels(pars,J)/29979.2458
            energies.extend(values);weights.extend(np.full(len(values),(2*J+1)/sigma))
            rotational_hamiltonian.cache_clear();centrifugal_distortion_operators.cache_clear();angular_momentum_operators.cache_clear()
        energies=np.array(energies);weights=np.array(weights)
    logq=logsumexp(np.log(weights)[None,:]-beta[:,None]*energies,axis=1)
    a=beta*smallest;z=maximum+1.;y=z+.5
    bound=((2*z+1)**2*np.exp(-a*z*(z+1))+np.exp(a/4)*(2*y*np.exp(-a*y*y)/a+np.sqrt(np.pi)*erfc(np.sqrt(a)*y)/a**1.5))/sigma
    result=dict(energies_cm=energies,weights=weights,log_partition=logq,maximum_J=np.array(maximum),
        relative_infinite_J_tail_bound=bound/np.exp(logq),constants_MHz=constants)
    np.savez_compressed(path,**result);print(name,'quantum rotor J',maximum,flush=True)
    return result


def oh_model(job):
    import numpy as np
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    from qualify_oh_ch3oh_stationary import Surface,MASS
    folder=job/'output/rate_assembly/OH';folder.mkdir(exist_ok=True)
    target=folder/'HDC_model.pickle'
    if target.exists():return pickle.loads(target.read_bytes())
    ref=json.loads((job/'output/reactant_asymptote.json').read_text());xyz=np.array(ref['methanol_xyz_A']);r=ref['OH_bond_A'];pes=Surface(job/'runtime/optimized.so')
    derivatives=[]
    for step in [.002,.003]:
        u=np.arange(-3,4,dtype=float)
        E=np.array([pes(np.vstack((xyz,[40.,.17,.23],[40.,.17+r+q*step,.23]))) for q in u])
        co=np.polynomial.polynomial.polyfit(u,E-E[3],6)
        derivatives.append(np.array([2*co[2]/step**2,6*co[3]/step**3,24*co[4]/step**4]))
    f2,f3,f4=derivatives[0];mu=MASS[-2:].prod()/MASS[-2:].sum();omega=np.sqrt(f2/mu)*5140.4871437158*.529177210903
    scale=np.sqrt(5140.4871437158**2*.529177210903**2/(219474.6313705*omega*mu))
    F2=np.array([[f2*scale**2]]);F3=np.array([[[f3*scale**3]]]);F4=np.array([[[[f4*scale**4]]]])
    G=np.array([[.529177210903**2/(mu*scale**2)]]);G1=np.zeros((1,)*3);G2=np.zeros((1,)*4)
    field=SonicVPT2Input(F2,F3,F4,G,G1,G2,0.,'complete')
    model=sam_hdc_polynomial_energy(SAMVPT2Field(np.array([omega]),F3*219474.6313705,F4*219474.6313705,G1,G2,0.,'complete','OH radial'))
    ground=anharmonic_zero_point_energy(field);model=replace(model,zero_point_cm=ground['zero_point_cm'])
    target.write_bytes(pickle.dumps(model));save(folder/'field_summary.json',dict(frequency_cm=omega,zero_point=ground,derivatives=derivatives,
        radial_step_frequency_change_cm=(np.sqrt(derivatives[1][0]/mu)-np.sqrt(f2/mu))*5140.4871437158*.529177210903,
        source_PES_evaluations=14,new_angular_samples=0,radial_coordinate='bond distance; reduced radial wavefunction'))
    return model


def run(job):
    configure_dvr(job)
    import numpy as np
    root=job/'output/rate_assembly'
    from qualify_oh_ch3oh_stationary import MASS
    meth=pickle.loads((root/'methanol/HDC_model.pickle').read_bytes())
    ground=json.loads((root/'methanol/field_summary.json').read_text())['resonance_free_ground']['zero_point_cm']
    meth=replace(meth,zero_point_cm=ground);(root/'methanol/production_HDC_model.pickle').write_bytes(pickle.dumps(meth))
    bound_statistics(job,meth,root/'methanol')
    oh=oh_model(job);bound_statistics(job,oh,root/'OH')
    ref=json.loads((job/'output/reactant_asymptote.json').read_text())
    rotor(job,'methanol',np.array(ref['methanol_xyz_A']),MASS[:6])
    rotor(job,'OH',np.array([[0.,0.,0.],[0.,ref['OH_bond_A'],0.]]),MASS[-2:])
    for name in ['R1_TS_1','R2_TS_1']:
        source=np.load(job/'output'/(name+'_hessian.npz'))
        rotor(job,name,source['xyz_A'],MASS)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);run(p.parse_args().job)

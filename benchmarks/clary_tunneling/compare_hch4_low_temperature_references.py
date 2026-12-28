"""Compare archived finite-path CRPs with same-CBE instanton references.

Only canonical reweighting of archived spectra; no PES calls or new sampling.
"""
import argparse,json,subprocess
from pathlib import Path


def run(inputs, output):
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    import numpy as np
    from scipy.constants import h,k,atomic_mass
    from scipy.special import logsumexp
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_rovib.native_rotor import NativeRotorParameters,rotational_hamiltonian
    from matrix_kinetics.advanced_tunneling import rates_from_cumulative_probability
    from matrix_kinetics.rates import HC_OVER_KB_CM_K
    import matrix_rovib.native_rotor as rotor_owner
    output.mkdir(parents=True,exist_ok=True)
    data=json.loads((inputs/'inputs.json').read_text());p=np.load(inputs/'spectra.npz')
    T=np.array([150.,*data['baseline']['temperatures_K']]);beta=HC_OVER_KB_CM_K/T
    r=data['reactant_field'];model=HDCPolynomialEnergy(r['zero_point_cm'],r['fundamentals_cm'],r['x_matrix_cm'])
    q=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=8,max_partition_states=30000)
    rotation=data['reactant_rotation'];pars=NativeRotorParameters(*rotation['constants_MHz'])
    re=[];rw=[]
    for J in range(rotation['maximum_J']+1):
        if hasattr(rotor_owner,'rotational_energy_levels'):
            levels=rotor_owner.rotational_energy_levels(pars,J)
        else:levels=np.linalg.eigvalsh(rotational_hamiltonian(pars,J))
        re.extend(levels/29979.2458);rw.extend(np.full(len(levels),(2*J+1)/12))
    logr=logsumexp(np.log(rw)[None,:]-beta[:,None]*np.array(re),axis=1)
    logts=logsumexp(np.log(p['TS_rotation_weights'])[None,:]-beta[:,None]*p['TS_rotation_energies_cm'],axis=1)
    mh=1.00782503223;mr=12+4*mh;mu=mh*mr/(mh+mr)*atomic_mass
    logvol=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)
    logden=np.array(q['log_partition'])+logr-logts-logvol
    results=[];coarse=[]
    for curve in p['cumulative_probability']:
        results.append(rates_from_cumulative_probability(p['energy_cm'],curve,temperatures_K=T,
            log_reactant_partition=logden)['rates_s1'])
        coarse.append(rates_from_cumulative_probability(p['energy_cm'][::2],curve[::2],temperatures_K=T,
            log_reactant_partition=logden)['rates_s1'])
    rates=np.array(results);coarse=np.array(coarse)
    baseline=np.array(data['baseline']['rates']);replay=rates[:,1:]/baseline-1
    # Different quadrature and exact finite reactant sum are checked explicitly.
    if np.max(abs(replay[:,:3]))>.01:raise ValueError('archived low-T replay differs by more than 1%')
    refs={150.:4.6e-25,200.:5.7e-23,250.:4.2e-21,300.:1.8e-19}
    rows=[]
    for t,ref in refs.items():
        i=int(np.flatnonzero(T==t)[0]);values={n:float(rates[j,i]) for j,n in enumerate(data['baseline']['names'])}
        rows.append(dict(T_K=t,instanton_CBE=ref,rates=values,
            deviation_percent={n:100*(v/ref-1) for n,v in values.items()}))
    record=dict(rows=rows,temperatures_K=T.tolist(),rates=rates.tolist(),
        archived_replay_relative_difference=replay.tolist(),
        energy_step_10_to_20_relative_change=(coarse/rates-1).tolist(),
        reactant_partition_owner='matched_occupation_partition: full finite HDC sum and disjoint positive cones',
        reactant_rotation_owner='matrix_rovib.native_rotor',CRP_from_frozen_Wang_Landau=True,
        new_source_evaluations=0,new_statistical_samples=0,source_sha256=data['source_sha256'],
        compute_host='Mac Studio di Vincenzo',
        reference=dict(doi='10.1063/1.4996339',table='V',method='SCI/CBE',exact_quantum=False),
        scope='same archived finite-path model, unchanged mass and switch; 150 K does not extend source path support')
    (output/'comparison.json').write_text(json.dumps(record,indent=2)+'\n')
    lines=[r'\begin{tabular}{rrrrrrr}',r'\toprule',r'$T$/K & Scale & SCT & SCTST & +Wagner & +SCT & Instanton\\',r'\midrule']
    for row,power in zip(rows,[-25,-23,-21,-19]):
        lines.append(f"{row['T_K']:.0f} & $10^{{{power}}}$ & "+' & '.join(f'{v/10.**power:.3f}' for v in [*row['rates'].values(),row['instanton_CBE']])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);(output/'rates_table.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'rows':rows,'max_replay_200_300':float(np.max(abs(replay[:,:3]))),
        'max_step_change_150_300':float(np.max(abs(coarse[:,:4]/rates[:,:4]-1)))},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();run(a.inputs,a.output)

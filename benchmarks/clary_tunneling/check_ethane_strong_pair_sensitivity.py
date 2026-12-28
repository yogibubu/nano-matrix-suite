"""Rate sensitivity to the failed strongest-pair PES control.

The observed potential discrepancy sets an explicit stress scale for X14;
it is not interpreted as a confidence interval or a certified coefficient
error. No withheld datum is fitted and no new source potential is sampled.
"""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,inspect,json,subprocess
import numpy as np
import propagate_ethane_full_occupation as full


def initialize(delta):
    full.initialize_worker(256,4,.25,'full');w=full._W;m=w['d']['model']
    x=m.x_matrix_cm.copy();x[0,3]+=delta;x[3,0]+=delta
    w['d']['model']=replace(m,x_matrix_cm=x)
    for row in w['rows']:
        if float(row['arc'])==0.:
            x=row['x_matrix_cm'].copy();x[0,3]+=delta;x[3,0]+=delta
            row['x_matrix_cm']=x


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    source=full.OUT;out=source/'strong_pair_sensitivity';out.mkdir(exist_ok=True)
    inputs=[source/'complete_kinetic_trace.npz',source/'control_exact-band_q256/thermal.npz',
        full.ROOT/'ethane_kinetic_source/prepared_inputs.pickle',
        full.ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM/path_levels_b121_g4096.npz',
        full.ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM/model_b121_g4096.json',
        *sorted((full.ROOT/'docs/reports/ethane_local_torsion_rates_20261026/path_fields').glob('node_*.npz'))]
    hashes={str(p.relative_to(full.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in inputs}
    kernel=hashlib.sha256(Path(full.__file__).read_bytes()+inspect.getsource(initialize).encode()).hexdigest()
    a=np.load(source/'complete_kinetic_trace.npz');states=a['states'];thermal=a['thermal'];weights=a['weights_by_ladder']
    low=np.load(source/'control_exact-band_q256/thermal.npz');lookup={tuple(n):i for i,n in enumerate(states)}
    extra=[];extra_thermal=[]
    for n,value in zip(low['states'],low['thermal']):
        if tuple(n)in lookup:
            i=lookup[tuple(n)];weights[i]=1.;thermal[i]=value
        else:extra.append(n);extra_thermal.append(value)
    if extra:
        states=np.vstack([states,extra]);thermal=np.concatenate([thermal,extra_thermal]);weights=np.vstack([weights,np.ones((len(extra),4))])
    active=np.flatnonzero((states[:,0]>0)&(states[:,3]>0));baseline=np.einsum('sl,smt->lmt',weights,thermal)
    scale=30.42556444;variants=[]
    for delta in [-scale,scale]:
        folder=out/('minus'if delta<0 else 'plus');folder.mkdir(exist_ok=True)
        identity=dict(delta_X14_cm=delta,numerical_kernel_sha256=kernel,input_sha256=hashes)
        marker=folder/'identity.json'
        if marker.exists() and json.loads(marker.read_text())!=identity:
            raise ValueError('Sensitivity inputs or numerical kernel changed; preserve completed caches')
        marker.write_text(json.dumps(identity,indent=2)+'\n')
        jobs=[(int(i),states[i],str(folder))for i in active if not(folder/f'{i:07d}.npz').exists()]
        print('VARIANT',delta,'active',len(active),'pending',len(jobs),flush=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(delta,))as pool:
            for k,i in enumerate(pool.map(full.one_state,jobs,chunksize=8)):
                if k%512==0:print('COMPLETE',delta,k+1,'/',len(jobs),flush=True)
        changed=np.array([np.load(folder/f'{i:07d}.npz')['thermal']for i in active])
        difference=np.einsum('sl,smt->lmt',weights[active],changed-thermal[active])
        variants.append(dict(delta_X14_cm=delta,relative_rate_change=(difference.mean(axis=0)/baseline.mean(axis=0)).tolist(),
            paired_standard_error=(difference.std(axis=0,ddof=1)/2/baseline.mean(axis=0)).tolist()))
    main=json.loads((source/'rates.json').read_text())
    result=dict(temperatures_K=main['temperatures_K'],methods=['SCT','SCTST+SCT'],pair_modes_one_based=[1,4],
        original_withheld_max_error_cm=scale,variants=variants,affected_sampled_occupations=len(active),
        maximum_hybrid_rate_change=max(abs(x)for v in variants for x in v['relative_rate_change'][1]),
        finite_low_band_and_complete_frozen_WL_measure_reused=True,
        scope='signed coefficient stress test at the saddle normal form and saddle path field; all other acquired path nodes and reactant statistics unchanged',
        not_a_statistical_confidence_interval=True,not_independent_spectral_validation=True,
        fixed_source_occupation_domain=True,source_energy_ceiling_cm=45000.,
        host='Mac Studio di Vincenzo',numerical_kernel_sha256=kernel,input_sha256=hashes,
        missing_states_do_not_acquire_zero_weight=True,new_PES_points=0,new_electronic_jobs=0,
        caution='a withheld potential error is not a measured uncertainty of an occupation constant; the same numerical scale is a declared sensitivity probe')
    (out/'sensitivity.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

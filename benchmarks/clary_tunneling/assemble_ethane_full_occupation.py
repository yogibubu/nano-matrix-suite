"""Assemble the all-mode frozen-WL kinetic trace and its paired controls."""
from pathlib import Path
import argparse,hashlib,json,pickle,subprocess,sys,csv
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in(ROOT/'packages').glob('*/src')]
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
OUT=ROOT/'docs/reports/ethane_full_occupation_20261102'


def collect(order):
    p=OUT/f'full_eta0.25_q{order}_s4';measure=np.load(p/'occupation_measure.npz');states=measure['states'];weights=measure['weights_by_ladder'].copy()
    anchor=np.load(OUT/'eta_0p25/exact_normalization_anchor.npz');edge=float(anchor['energy_ceiling_cm'])
    weights*=anchor['scale_by_ladder'][None,:];weights[measure['energies_cm']<edge]=0
    thermal=[];rest=[];fallback=[]
    for i in range(len(states)):
        f=p/'states'/f'{i:07d}.npz'
        if not f.exists():raise ValueError(f'Unfinished all-mode channel trace: {f}')
        a=np.load(f)
        if not np.array_equal(a['state'],states[i]):raise ValueError('Occupation/channel checkpoint mismatch')
        thermal.append(a['thermal']);rest.append(a['omitted_LAM_upper']);fallback.append(a['SCT_fallback'])
    thermal=np.asarray(thermal);rest=np.asarray(rest);fallback=np.asarray(fallback,bool)
    low=np.load(OUT/f'control_exact-band_q{order}'/'thermal.npz')
    if set(map(tuple,low['states']))!=set(map(tuple,anchor['states'])):raise ValueError('Exact low band differs between statistical and kinetic owners')
    flux=np.einsum('sl,smt->lmt',weights,thermal)+low['thermal'].sum(axis=0)[None,:,:]
    tail=np.einsum('sl,smt->lmt',weights*(states.sum(axis=1)>2)[:,None],thermal)
    low_tail=low['thermal'][low['states'].sum(axis=1)>2].sum(axis=0)
    tail+=low_tail[None,:,:]
    bad=np.einsum('sl,st->lt',weights,fallback[:,None]*thermal[:,1])
    bound=np.einsum('sl,st->lt',weights,rest)
    low_cache=OUT/f'control_exact-band_q{order}'/'states'
    for i in range(len(low['states'])):
        item=np.load(low_cache/f'{i:07d}.npz')
        bound+=item['omitted_LAM_upper'][None,:]
        if bool(item['SCT_fallback']):bad+=item['thermal'][1][None,:]
    return dict(flux=flux,tail=tail,bad=bad,LAM_upper=bound,states=states,thermal=thermal,weights=weights)


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    p=argparse.ArgumentParser();p.add_argument('--with-control',action='store_true');args=p.parse_args()
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0];T=d['T'];beta=HC_OVER_KB_CM_K/T
    rsource=json.loads((ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_statistics.json').read_text())
    qold=np.exp(np.array(rsource['complete_SAM_log_partition'])+beta*rsource['zero_point_cm'])
    rnew=json.loads((OUT/'reactant_eta_0p25/exact_normalization.json').read_text());qnew=np.array(rnew['partition'])
    base=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM'
    a=np.load(base/'path_levels_b121_g4096.npz');old=np.load(ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_torsion.npz')
    delta_logq=logsumexp(-beta[:,None]*a['reactant_levels_cm'],axis=1)-logsumexp(-beta[:,None]*old['levels_cm'],axis=1)
    rot=logsumexp(np.log(d['rotation_weights'])[None,:]-beta[:,None]*d['rotation_energy'],axis=1)
    factor=C_CM_S*np.exp(d['logvolume']+rot-d['logden']-delta_logq-beta*d['origin'])*qold/qnew
    v=collect(256);rep=v['flux']*factor;rates=rep.mean(axis=0);se=rep.std(axis=0,ddof=1)/2
    previous=json.loads((ROOT/'ethane_kinetic_source/thermal/rates.json').read_text())
    reference=np.array(previous['rates'])[0]
    r=dict(temperatures_K=T.tolist(),methods=['SCT','SCTST+SCT'],units='cm3 molecule^-1 s^-1',rates=rates.tolist(),
        replica_rates=rep.tolist(),sampling_relative_standard_error=(se/rates).tolist(),
        reactant_partition_relative_standard_error=(np.array(rnew['standard_error'])/qnew).tolist(),
        tail_rate_fraction=(v['tail'].mean(axis=0)/v['flux'].mean(axis=0)).tolist(),
        SCT_fallback_fraction=(v['bad'].mean(axis=0)/v['flux'].mean(axis=0)[1]).tolist(),
        omitted_LAM_relative_upper_bound=(v['LAM_upper']/v['flux'][:,1]).max(axis=0).tolist(),
        coupled_vs_native_gap_rate_change=(rates[1]/reference-1).tolist(),old_native_gap_rates=reference.tolist(),
        reactant_partition_change=(qnew/qold-1).tolist(),
        all_sampled_states_completed=True,sampled_occupations=len(v['states']),saddle_SAM=19,saddle_mixed_pairs=171,
        reactant_SAM=17,reactant_mixed_pairs=136,new_PES_points=0,new_Hessians=0,new_IRC_points=0,
        all_mixed_occupation_terms_retained=True,independent_DVR_validation_of_all_19_modes=False,
        no_reference_rate_fit=True,stationary_barrier_and_ground_ZPE_unchanged=True,
        tail_model='same acquired HDC field over the complete occupation domain, positive radial-tangent completion only outside its stable region',
        path='all acquired coupled internal-coordinate path fields; common ground-state SCT mass',
        LAM='followed periodic variable-inertia 1D DVR; divisor 3 exactly once',rotation='same quantum B0 rotor convolution',
        energy_quadrature='256-point open Gauss-Legendre plus analytic unit-transmission end',
        exact_low_band_counts=dict(TS=408,reactant=103))
    if args.with_control:
        c=collect(128);r['energy_quadrature_relative_change']=(c['flux'].mean(axis=0)/v['flux'].mean(axis=0)-1).tolist()
    paths=[Path(__file__),ROOT/'benchmarks/clary_tunneling/propagate_ethane_full_occupation.py',ROOT/'benchmarks/clary_tunneling/complete_ethane_all_mode_statistics.py',
        ROOT/'packages/matrix-sentinel/src/matrix_sentinel/occupation_regularization.py',ROOT/'packages/matrix-sentinel/src/matrix_sentinel/quantum_rewl.py',
        ROOT/'ethane_kinetic_source/prepared_inputs.pickle',base/'path_levels_b121_g4096.npz',
        *sorted((ROOT/'docs/reports/ethane_local_torsion_rates_20261026/path_fields').glob('node_*.npz'))]
    r['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths}
    (OUT/'rates.json').write_text(json.dumps(r,indent=2)+'\n')
    with(OUT/'rates.csv').open('w')as f:
        w=csv.writer(f);w.writerow(['T_K','SCT','SCTST_SCT','native_gap_hybrid','coupled_vs_native_gap_percent','sampling_RSE_percent'])
        for i,t in enumerate(T):w.writerow([t,*rates[:,i],reference[i],100*(rates[1,i]/reference[i]-1),100*se[1,i]/rates[1,i]])
    # Consolidate only the data needed for replay; preserve individual remote
    # checkpoints, without copying thousands of small files to the laptop.
    np.savez_compressed(OUT/'complete_kinetic_trace.npz',states=v['states'],thermal=v['thermal'],weights_by_ladder=v['weights'],temperatures_K=T)
    for sector in ['', 'reactant_']:
        folder=OUT/(sector+'eta_0p25');diag=json.loads((folder/'diagnostics.json').read_text());rho=np.array(diag['density_of_states_by_ladder']);a=np.load(folder/'exact_normalization_anchor.npz')
        rho*=a['scale_by_ladder'][:,None];b=int(a['low_bins']);edges=np.linspace(0,45000.,321)
        lower=np.histogram(a['energies_cm'],bins=edges[:b+1])[0];rho[:,:b]=lower[None,:]
        np.savez_compressed(OUT/(('reactant'if sector else 'TS')+'_statistical_spectra.npz'),
            bin_edges_cm=edges,bin_measure_counts=rho.mean(axis=0),density_per_cm=rho.mean(axis=0)/np.diff(edges),
            number_of_states_at_upper_edge=np.cumsum(rho.mean(axis=0)),partition_by_ladder=a['corrected_partition_by_ladder'],
            temperatures_K=T,energy_origin='excitation energy; add acquired HDC ground once')
    print(json.dumps(r,indent=2),flush=True)


if __name__=='__main__':main()

"""Real CBE2009 three-mode transverse GVPT2/HDC/regularized-table check.

A constrained internal Eckart slice at the H+CH4 saddle; no full molecular
rate or global PES accuracy claim. All low-space and high-tail choices are
explicit. The absolute ground anchor remains ground-only perturbation theory.
"""
import json
from dataclasses import replace
import numpy as np
from reduced_molecular_models import (REPORT,Surface,modes,MASS_H,KANG,CM_KCAL,
    reduced_embedding,polynomial_jet,metric_jet,CM_PER_HARTREE)
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_kinetics.mixed_transverse import mixed_from_gvpt2,mixed_transverse_partition
from matrix_kinetics.transverse_regularization import regularized_mode_levels


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def run():
    stationary=json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']
    xyz=np.array(stationary['xyz_A']);masses=np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H])
    pes=Surface('ch52008');freq,vec=modes(pes,xyz,masses)
    L=vec/np.repeat(np.sqrt(masses),3)[:,None]*np.sqrt(KANG/abs(freq))[None,:]
    # Same three A1 stable modes as the 4D molecular reduction; reaction fixed.
    embedding=reduced_embedding(xyz,masses,L,[8,5,9],'internal')
    tensors,residual=polynomial_jet(lambda z:CM_KCAL*pes(embedding(z)),3,.24)
    G,G1,G2,scalar=metric_jet(embedding,masses,3)
    field=SonicVPT2Input(*(x/CM_PER_HARTREE for x in tensors[1:]),G,G1,G2,scalar,'complete')
    w,_m,f3,f4,g1,g2=_modalize_sonic_field(field)
    modal=SAMVPT2Field(w,f3,f4,g1,g2,scalar,'complete','H_CH4_internal_constrained_transverse')
    high=replace(sam_hdc_polynomial_energy(modal),zero_point_cm=anharmonic_zero_point_energy(field)['zero_point_cm'])
    print('HDC_fundamentals',high.fundamentals_cm,'X',high.x_matrix_cm,flush=True)
    low=solve_sonic_gvpt2(field,max_quanta=4,max_mode_quanta=4,resonance_policy='auto')
    larger=solve_sonic_gvpt2(field,max_quanta=5,max_mode_quanta=5,resonance_policy='auto')
    records=[];tables=[];grid_errors=[]
    maximum=10
    for i in range(3):
        controls=dict(max_quanta=maximum,model='protected-gaussian',damping_radius=3.,
            wall_scale=6.,wall_height_cm=10000.,fundamental_anchor_cm=high.fundamentals_cm[i])
        a=regularized_mode_levels(w[i],f3[i,i,i],f4[i,i,i,i],grid_points=200,half_width=8.,**controls)
        b=regularized_mode_levels(w[i],f3[i,i,i],f4[i,i,i,i],grid_points=260,half_width=9.,**controls)
        tables.append(b['excitation_levels_cm']);grid_errors.append(float(max(abs(a['excitation_levels_cm']-b['excitation_levels_cm']))))
    tables=np.array(tables);temperatures=[100.,300.,600.,1000.]
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    print('certificates',[(use,_certified_polynomial_cutoff(high.fundamentals_cm,high.x_matrix_cm,None,10,tables if use else None)[0]) for use in [False,True]],flush=True)
    for domain in [8,10]:
        for regularized in [False,True]:
            levels=tables[:,:domain+1] if regularized else None
            try:
                mixed=mixed_from_gvpt2(high,low,low_max_total_quanta=1,max_total_quanta=domain,mode_levels_cm=levels)
            except ValueError as exc:
                if regularized or 'not monotone' not in str(exc):raise
                records.append(dict(regularized_mode_tables=False,maximum_quanta=domain,
                    rejected_before_sampling=True,reason=str(exc)))
                print(domain,False,'EXPECTED REJECTION',str(exc),flush=True)
                continue
            changed=mixed_from_gvpt2(high,larger,low_max_total_quanta=1,max_total_quanta=domain,mode_levels_cm=levels)
            if {tuple(s) for s in mixed.low_basis_states}!={tuple(s) for s in changed.low_basis_states}:
                raise RuntimeError('GVPT2 selected polyad support changed on basis enlargement')
            spectral_change=float(max(abs(np.sort(mixed.low_excitations_cm)-np.sort(changed.low_excitations_cm))))
            exact=mixed_transverse_partition(mixed,temperatures)
            sampled=mixed_transverse_partition(mixed,temperatures,method='wang_landau',replicas=3,
                sampling_controls=dict(steps=250000,walkers=2,energy_bins=48,check_interval=500,minimum_visits_per_bin=10))
            error=float(max(abs(np.expm1(sampled['log_partition']-exact['log_partition']))))
            if error>.06:raise RuntimeError('mixed WL partition differs from enumeration by more than 6%')
            records.append(dict(regularized_mode_tables=regularized,maximum_quanta=domain,
                low_basis_states=mixed.low_basis_states,low_eigen_excitations_cm=mixed.low_excitations_cm,
                low_basis_enlargement_max_spectral_change_cm=spectral_change,
                exact=exact,wang_landau=sampled,maximum_relative_WL_error=error))
            print(domain,regularized,'WL error',error,'low basis change',spectral_change,flush=True)
    # Crossover sensitivity: close complete polyads from a larger GVPT2 space.
    low6=solve_sonic_gvpt2(field,max_quanta=6,max_mode_quanta=6,resonance_policy='auto')
    crossover=mixed_from_gvpt2(high,larger,low_max_total_quanta=2,max_total_quanta=10,mode_levels_cm=tables)
    crossover6=mixed_from_gvpt2(high,low6,low_max_total_quanta=2,max_total_quanta=10,mode_levels_cm=tables)
    if {tuple(s) for s in crossover.low_basis_states}!={tuple(s) for s in crossover6.low_basis_states}:
        raise RuntimeError('larger crossover polyad support changed')
    crossover_partition=mixed_transverse_partition(crossover,temperatures)
    reference=next(r['exact'] for r in records if r.get('regularized_mode_tables') and r['maximum_quanta']==10)
    crossover_change=np.expm1(crossover_partition['log_partition']-reference['log_partition'])
    result=dict(machine='local laptop',surface='CBE2009 ch52008',
                model='constrained three-stable-mode internal Eckart slice at TS',
                absolute_ground_anchor='resonance-free ground-only perturbation',
                frequencies_cm=w,perturbative_ground_cm=high.zero_point_cm,fit_max_residual_cm=residual,
                crossover_low_quanta_1_to_2_relative_partition_change=crossover_change,
                crossover_low_state_count=len(crossover.low_basis_states),
                crossover_low_basis_enlargement_max_change_cm=float(max(abs(np.sort(crossover.low_excitations_cm)-np.sort(crossover6.low_excitations_cm)))),
                regularization_grid_errors_cm=grid_errors,diagonal_mode_levels_cm=tables,
                regularization=dict(model='protected-gaussian',radius=3.,wall_scale=6.,wall_height_cm=10000.,wall_degree=8),
                molecular_rate_qualified=False,results=records)
    (REPORT/'mixed_molecular_transverse_validation.json').write_text(json.dumps(serial(result),indent=2)+'\n')

if __name__=='__main__':run()

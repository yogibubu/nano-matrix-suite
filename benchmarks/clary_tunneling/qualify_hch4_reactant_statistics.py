"""Frozen-measure Wang--Landau methane statistics with the resident tail owner."""
import json,time
import numpy as np
from scipy.special import logsumexp
from scipy.special import erfc
from types import SimpleNamespace
from hch4_statistical_fields import DIRECTORY, REPORT
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
from qualify_pas_hch4 import serial
from matrix_rovib.native_rotor import (NativeRotorParameters, rotational_hamiltonian,
    centrifugal_distortion_operators, angular_momentum_operators)
from matrix_rovib.statistical_convolution import convolve_discrete_levels
from matrix_chem.rotational import rotational_constants_MHz
from matrix_chem.structure import Structure


def quantum_rotor(xyz,atoms,masses,sigma,temperatures):
    abc=rotational_constants_MHz(Structure(atoms,xyz.tolist(),masses))
    parameters=NativeRotorParameters(*abc);beta=1.438776877/temperatures
    smallest=abc[-1]/29979.2458
    maximum=int(np.ceil(np.sqrt(32/(min(beta)*smallest))))
    energy=[];weight=[]
    for J in range(maximum+1):
        levels=np.linalg.eigvalsh(rotational_hamiltonian(parameters,J))/29979.2458
        if min(levels)<-1e-8:raise ValueError('negative rotor eigenvalue')
        energy.extend(levels);weight.extend(np.full(len(levels),(2*J+1)/sigma))
        rotational_hamiltonian.cache_clear();centrifugal_distortion_operators.cache_clear();angular_momentum_operators.cache_clear()
    energy=np.asarray(energy);weight=np.asarray(weight)
    logq=logsumexp(np.log(weight)[None,:]-beta[:,None]*energy,axis=1)
    a=beta*smallest;x=maximum+1.;y=x+.5
    first=(2*x+1)**2*np.exp(-a*x*(x+1))
    integral=np.exp(a/4)*(2*y*np.exp(-a*y*y)/a+np.sqrt(np.pi)*erfc(np.sqrt(a)*y)/a**1.5)
    tail=(first+integral)/sigma/np.exp(logq)
    return dict(energies_cm=energy,weights=weight,log_partition=logq,
        constants_MHz=abc,maximum_J=maximum,relative_infinite_J_tail_bound=tail,
        symmetry_number_applied_once=sigma,rotation_model='equilibrium quantum rigid rotor')


def run():
    started=time.monotonic()
    source=json.loads((DIRECTORY/'bound_reactant_hdc_inputs.json').read_text())
    row=source['records'][-1];temperatures=np.asarray(source['temperatures_K'])
    beta=1.438776877/temperatures
    model=HDCPolynomialEnergy(row['zero_point_cm'],row['fundamentals_cm'],row['x_matrix_cm'])
    matched={}
    for cutoff in [4,6,8]:
        value=matched_occupation_partition(model,inverse_temperatures=beta,
            max_total_quanta=cutoff,max_partition_states=30000)
        matched[str(cutoff)]=dict(log_partition=value['log_partition'],tail_fraction=value['tail_fraction'],
            explicit_state_count=value['explicit_state_count'],maximum_explicit_quanta=value['maximum_explicit_quanta'])
    controls=dict(max_total_quanta=8,energy_bins=96,window_bins=48,ladders=8,
        adaptation_steps=1000000,measurement_steps=1500000,burn_in_steps=50000,
        target_log_modification_factor=.001,seed=741021)
    sampled=sample_hdc_windowed_wang_landau(model,temperatures_K=tuple(temperatures),**controls)
    sampling=sampled['sampling']
    reference=matched['8'];finite=np.array(reference['log_partition'])+np.log1p(-reference['tail_fraction'])
    error=np.expm1(sampled['log_partition_vibrational']-finite)
    # The same disjoint last-gap harmonic cones complete all occupations above
    # the measured finite domain. The unbounded descending X polynomial is not used.
    log_tail=np.array(reference['log_partition'])+np.log(reference['tail_fraction'])
    completed=np.logaddexp(sampled['log_partition_vibrational'],log_tail)
    tail_change=np.expm1(np.array(matched['6']['log_partition'])-reference['log_partition'])
    geometry=np.load(REPORT/'complete_hch4_fields/node_+4.000000000.npz')['xyz'][:5]
    rotation=quantum_rotor(geometry,['H','C','H','H','H'],[1,12,1,1,1],12,temperatures)
    # The molecular structure owner uses isotope mass numbers; the source
    # geometries and vibrational fields keep the CBE isotopic mass convention.
    vib=SimpleNamespace(**{k:sampled[k] for k in ['temperatures_K','log_partition_vibrational',
        'internal_energy_kj_mol','entropy_j_mol_K','heat_capacity_j_mol_K']},
        energy_bin_edges_cm=sampling.energy_bin_edges_cm,density_of_states=sampling.density_of_states)
    combined=convolve_discrete_levels(vib,rotation['energies_cm'],rotation['weights'],sector='rotation')
    np.savez_compressed(DIRECTORY/'reactant_rovibrational_DOS.npz',
        energy_bin_edges_cm=combined['energy_bin_edges_cm'],density_of_states=combined['density_of_states'],
        cumulative_number_of_states=combined['cumulative_number_of_states'],zero_point_cm=model.zero_point_cm)
    state_error=abs(combined['state_count_residual'])/combined['expected_weighted_state_count']
    result=dict(scope='all nine bound methane vibrations; native HDCPT2 and frozen REWL',
        temperatures_K=temperatures,controls=controls,converged=sampled['converged'],
        WL_finite_domain_log_partition=sampled['log_partition_vibrational'],
        complete_log_partition=completed,relative_error_same_finite_model=error,
        relative_standard_error=sampling.partition_standard_error/sampling.partition_sums,
        matched_domain_controls=matched,relative_change_tail_shell_6_to_8=tail_change,
        regularization='explicit finite HDC occupation polynomial, completed with native last-gap disjoint harmonic cones',
        adaptive_observations_used=False,zero_point_counted_once=True,
        complete_reactant_vibrational_statistics_qualified=bool(sampled['converged'] and max(abs(error))<.02 and max(abs(tail_change))<.01),
        statistical_separability_with_primary_asserted=False,complete_molecular_rate_qualified=False,
        rotation={k:v for k,v in rotation.items() if k not in ['energies_cm','weights']},
        complete_rovibrational_log_partition=completed+rotation['log_partition'],
        rotation_convolution_count_relative_error=state_error,
        rotation_vibration_coupling_included=False,
        diagnostics=sampling.diagnostics,elapsed_seconds=time.monotonic()-started,new_electronic_calculations=0)
    np.savez_compressed(DIRECTORY/'reactant_frozen_WL_DOS.npz',
        energy_bin_edges_cm=sampling.energy_bin_edges_cm,density_of_states=sampling.density_of_states)
    (DIRECTORY/'reactant_statistical_qualification.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    print(json.dumps(serial(result),indent=2))
    return result


if __name__=='__main__':
    run()

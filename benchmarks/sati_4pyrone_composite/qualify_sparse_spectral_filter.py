#!/usr/bin/env python3
"""Compare the general sparse filter against actual finite dense references."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,solve_quartic_variational
from matrix_trinity.vibronic_spectator_rates import VariationalSpectatorObservable
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,sparse_gaussian_spectral_density,SparseSpectatorObservable
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_gf.harmonic import CM_PER_HARTREE
from run_wang_landau_fgr import json_safe


def state(path):
    with np.load(path,allow_pickle=False) as d:
        return FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--energy-bound',type=int,choices=(30,34,38),default=30)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--control-count',type=int,choices=(1,2,3),default=3)
    p.add_argument('--method',choices=('chebyshev','lanczos'),default='chebyshev')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    fieldfile=RESULTS/'s0_active19_20_22_23_portable_field.npz'
    with np.load(fieldfile,allow_pickle=False) as d:
        field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='field_sha256'})
    # Complete small actual four-mode Hamiltonian: all roots, several energies,
    # a complex wavepacket, and an energy-bounded subset with identical ordering.
    control=build_sparse_quartic_hamiltonian(field,maximum_total_quanta=6,maximum_harmonic_energy_cm=1000000,maximum_states=220)
    dense=solve_quartic_variational(field,maximum_total_quanta=6,maximum_harmonic_energy_cm=1000000,maximum_states=220,real_arithmetic=True)
    if not np.array_equal(control.basis,dense.basis):raise ValueError('sparse/dense basis mismatch')
    h=control.matrix_cm.toarray()
    matrix_error=float(np.max(abs(h-dense.eigenvectors@np.diag(dense.energies_cm)@dense.eigenvectors.conj().T)))
    rng=np.random.default_rng(842901);v=rng.normal(size=len(h))+1j*rng.normal(size=len(h));v/=np.linalg.norm(v)
    probes=[]
    for target in (dense.energies_cm[0],dense.energies_cm[50],dense.energies_cm[-1]+1000):
        result=sparse_gaussian_spectral_density(control,v,float(target),gaussian_sigma_cm=21.23,absolute_tolerance=1e-13)
        reference=float(np.sum(abs(dense.eigenvectors.conj().T@v)**2*voigt_profile(dense.energies_cm-target,21.23,0)))
        error=abs(result['density_per_cm']-reference)
        if error>result['absolute_error_bound_per_cm']+1e-16:raise ValueError('small Gaussian filter exceeds its analytic polynomial bound')
        probes.append(dict(target_cm=target,reference_density=reference,absolute_error=error,filter=result))
    print('Small four-mode controls complete; building larger sparse Hamiltonian',flush=True)
    start=time.monotonic()
    sparse=build_sparse_quartic_hamiltonian(field,maximum_total_quanta=40,
        maximum_harmonic_energy_cm=args.energy_bound*1000,maximum_states=20000)
    build_seconds=time.monotonic()-start
    print('Sparse Hamiltonian',sparse.diagnostics,'build seconds',build_seconds,flush=True)
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    report=json.loads((RESULTS/f't1_local_s0_add19_E{args.energy_bound if args.energy_bound in (30,34) else 30}k_1k_seed831711.json').read_text())
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,report['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27)))
    initial=embed_variational_states(state(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz'),t.harmonic_frequencies_cm,np.array([9,18,22]))
    active=np.array([18,19,21,22]);coupling=[46.6/CM_PER_HARTREE,0,0];sigma=50/(2*np.sqrt(2*np.log(2)))
    observer=SparseSpectatorObservable(model,initial,sparse,active,coupling,gaussian_sigma_cm=sigma,
        matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,maximum_harmonic_pairs=15000000,
        cache_gaussian_components=True,total_filter_tolerance_s_1=1.,spectral_method=args.method,maximum_matvec_work=60000000000)
    saved=state(RESULTS/f's0_active19_20_22_23_E{args.energy_bound}k_levels6000.npz')
    if not np.array_equal(saved.basis,sparse.basis):raise ValueError('large finite bases differ')
    denseprovider=VariationalSpectatorObservable(model,embed_variational_states(saved,s.harmonic_frequencies_cm,active),initial,coupling,
        gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,
        maximum_harmonic_pairs=15000000,cache_gaussian_components=True,
        persistent_cache_path=RESULTS/'t1_local_observables.sqlite')
    if args.energy_bound in (30,34) and denseprovider.persistent_model_key!=report['diagnostics']['persistent_model_key']:raise ValueError('dense reference fingerprint mismatch')
    # Compare actual FC wavepackets with three fixed spectator configurations.
    cases=[]
    for mode,occupation in ((None,0),(13,1),(17,2))[:args.control_count]:
        row=np.zeros((1,len(observer.spectator_modes)),int)
        if mode is not None:row[0,mode]=occupation
        begin=time.monotonic();computed=float(observer.anharmonic(row)[0]*GOLDEN_RULE_FACTOR);seconds=time.monotonic()-begin
        reference=float(denseprovider.anharmonic(row)[0]*GOLDEN_RULE_FACTOR)
        harmonic=float(observer.harmonic(row)[0]*GOLDEN_RULE_FACTOR)
        harmonic_reference=float(denseprovider.harmonic(row)[0]*GOLDEN_RULE_FACTOR)
        estimate=float(observer.filter_error_estimate(row)[0]*GOLDEN_RULE_FACTOR)
        bound=estimate if args.method=='chebyshev' else None
        # The dense reference retains 6000 ordered eigenlevels. Higher roots
        # are bounded using the last retained level and the wavepacket norm.
        spectator_energy=float(observer.frequencies_cm@row[0])
        gap=model.emission_model().electronic_gap_cm
        edge=gap+denseprovider.final.energies_cm[-1]-initial.energies_cm[0]+spectator_energy
        omitted_bound=(denseprovider.coupling_strength*GOLDEN_RULE_FACTOR*voigt_profile(edge,sigma,0)
                       *observer.strength_moment['moment'] if edge>0 else float('inf'))
        error=abs(computed-reference)
        tolerance=(bound+omitted_bound+1e-5 if bound is not None else 1e-5+1e-6*abs(reference))
        passed=bool(error<=tolerance and abs(harmonic-harmonic_reference)<=1e-5)
        case=dict(spectator_occupations=row[0],sparse_rate_s_1=computed,dense_rate_s_1=reference,
            absolute_error_s_1=error,polynomial_error_bound_s_1=bound,numerical_error_estimate_s_1=estimate,
            reference_error_tolerance_s_1=tolerance,dense_omitted_levels_bound_s_1=omitted_bound,
            harmonic_absolute_error_s_1=abs(harmonic-harmonic_reference),elapsed_seconds=seconds,passed=passed)
        cases.append(case);print(json.dumps(json_safe(case)),flush=True)
        if not passed:raise ValueError('sparse spectral density differs from finite dense reference')
    result=dict(schema='matrix.sati.sparse_filter_qualification.v1',small_matrix_reconstruction_error_cm=matrix_error,
        spectral_method=args.method,small_probes=probes,large_basis_energy_bound_cm=args.energy_bound*1000,
        sparse_build_seconds=build_seconds,sparse_diagnostics=observer.diagnostics,large_controls=cases,
        controls_passed=all(c['passed'] for c in cases),full_rate_sampling_completed=False,
        finite_basis_convergence_certified=False,
        implementation_sha256=hashlib.sha256((ROOT/'packages/matrix-trinity/src/matrix_trinity/vibronic_sparse.py').read_bytes()).hexdigest())
    args.output.write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')
    denseprovider.close()
    print(args.output,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):main()

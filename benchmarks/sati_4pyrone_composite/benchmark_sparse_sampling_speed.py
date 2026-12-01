#!/usr/bin/env python3
"""Compare the former and packed sparse filters on identical FC wavepackets."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
import matrix_trinity.vibronic_sparse as sparse
from run_wang_landau_fgr import json_safe


@njit(cache=True, parallel=True)
def baseline_kernel(data, indices, indptr, midpoint, radius, coefficients, source):
    """Former production recurrence, retained only as a timing/control baseline."""
    count, columns = source.shape
    next1,next2,current = np.zeros_like(source),np.zeros_like(source),np.empty_like(source)
    for k in range(len(coefficients)-1,0,-1):
        for row in prange(count):
            for column in range(columns):
                value = 0.*source[row,column]
                for entry in range(indptr[row],indptr[row+1]):
                    value += data[entry]*next1[indices[entry],column]
                current[row,column] = (2*(value-midpoint*next1[row,column])/radius
                    -next2[row,column]+coefficients[k,column]*source[row,column])
        next2,next1,current = next1,current,next2
    for row in prange(count):
        for column in range(columns):
            value = 0.*source[row,column]
            for entry in range(indptr[row],indptr[row+1]):
                value += data[entry]*next1[indices[entry],column]
            current[row,column] = ((value-midpoint*next1[row,column])/radius
                -next2[row,column]+coefficients[0,column]*source[row,column])
    return current


def baseline_interval(hamiltonian, matrix):
    diagonal = matrix.diagonal().real
    radii = np.asarray(abs(matrix).sum(axis=1)).ravel()-abs(matrix.diagonal())
    padding = 32*np.finfo(float).eps*max(float(np.max(abs(diagonal)+radii)),1.)
    return float(np.min(diagonal-radii)-padding),float(np.max(diagonal+radii)+padding)


def baseline_filter(matrix, midpoint, radius, coefficients, source, workers):
    previous = get_num_threads()
    try:
        set_num_threads(workers)
        return baseline_kernel(matrix.data,matrix.indices,matrix.indptr,midpoint,radius,
                               np.ascontiguousarray(coefficients),np.ascontiguousarray(source))
    finally:
        set_num_threads(previous)


@contextmanager
def former_implementation():
    interval,filter_columns = sparse._hamiltonian_interval,sparse._filter_columns
    try:
        sparse._hamiltonian_interval,sparse._filter_columns = baseline_interval,baseline_filter
        yield
    finally:
        sparse._hamiltonian_interval,sparse._filter_columns = interval,filter_columns



def small_spectral_controls():
    """Dense small-matrix controls for complex inputs and scaled enclosures."""
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(900313)
    reports = []
    for columns in (1,2,3,4,5,6,7,8,9):
        raw = rng.normal(size=(24,24))+1j*rng.normal(size=(24,24))
        matrix = csr_matrix((raw+raw.conj().T)/2)
        roots,vectors = np.linalg.eigh(matrix.toarray())
        lower,upper = sparse._spectral_interval(matrix)
        if roots[0]<lower or roots[-1]>upper:
            raise ValueError('scaled enclosure misses a dense eigenvalue')
        source = rng.normal(size=(24,columns))+1j*rng.normal(size=(24,columns))
        coefficients = rng.normal(size=(17,columns))*.01
        arguments = (matrix,np.mean([lower,upper]),(upper-lower)/2,coefficients,source,4)
        kernel_error = float(abs(baseline_filter(*arguments)-sparse._filter_columns(*arguments)).max())
        if kernel_error!=0: raise ValueError('complex CSR accumulation changed')
        targets = np.linspace(-5.,5.,columns)
        result = sparse.sparse_gaussian_spectral_density_batch(matrix,source,targets,
            gaussian_sigma_cm=2.5,density_tolerance_per_strength=1e-10,workers=4)
        weights = abs(vectors.conj().T@source)**2
        exact = np.sum(weights*np.exp(-.5*((roots[:,None]-targets)/2.5)**2)/(np.sqrt(2*np.pi)*2.5),axis=0)
        error = float(abs(exact-result['densities_per_cm']).max())
        if np.any(abs(exact-result['densities_per_cm'])>result['absolute_error_bounds_per_cm']+1e-12):
            raise ValueError('complex Gaussian density differs from dense reference')
        reports.append(dict(columns=columns,complex_kernel_maximum_error=kernel_error,
            complex_density_maximum_error=error,spectral_interval_cm=[lower,upper],
            eigenvalue_extrema_cm=[roots[0],roots[-1]]))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy-bound',type=int,choices=(30000,42000),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    with np.load(RESULTS/'s0_active19_20_22_23_portable_field.npz') as d:
        field = SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='field_sha256'})
    h = sparse.build_sparse_quartic_hamiltonian(field,maximum_total_quanta=40,
        maximum_harmonic_energy_cm=args.energy_bound,maximum_states=29000)
    m = h.matrix_cm
    start = time.monotonic(); interval = h.spectral_interval_cm
    interval_seconds = time.monotonic()-start
    old_interval = baseline_interval(h,m)
    # Prepare both signatures before timing; source/CSR mutability matches production.
    warm_source = np.ones((len(h.basis),4));warm_coeff = np.ones((3,4))*.01
    for function in (baseline_filter,sparse._filter_columns):
        function(m,np.mean(interval),np.ptp(interval)/2,warm_coeff,warm_source,4)
    rng = np.random.default_rng(900311)
    kernel_controls = []
    for columns in (1,2,3,4,5,6,7,8,9):
        source = np.ascontiguousarray(rng.normal(size=(len(h.basis),columns)))
        coefficients = np.ascontiguousarray(rng.normal(size=(33,columns))*.001)
        arguments = (m,np.mean(interval),np.ptp(interval)/2,coefficients,source,4)
        left,right = baseline_filter(*arguments),sparse._filter_columns(*arguments)
        timings = {'former':[],'packed':[]}
        for _ in range(3):
            for name,function in (('former',baseline_filter),('packed',sparse._filter_columns)):
                start = time.monotonic();function(*arguments);timings[name].append(time.monotonic()-start)
        error = float(np.max(abs(left-right)))
        if error != 0: raise ValueError('real recurrence changed CSR accumulation results')
        kernel_controls.append(dict(columns=columns,maximum_error=error,timings_seconds=timings,
            speed_ratio=float(np.median(timings['former'])/np.median(timings['packed']))))
    print('Kernel measurements',json.dumps(kernel_controls),flush=True)
    s,t = map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_ = aligned_model_inputs(s,t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    with np.load(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz') as d:
        initial = FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
    initial = embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
    def observer():
        return sparse.SparseSpectatorObservable(model,initial,h,np.array([18,19,21,22]),
            [46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),
            matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,maximum_harmonic_pairs=25000000,
            cache_gaussian_components=True,workers=4,maximum_matvec_work=120000000000)
    old,new = observer(),observer()
    reference_path = RESULTS/'s0_sparse_filter_E30k_qualification.json'
    reference = json.loads(reference_path.read_text())
    rows = np.array([v['spectator_occupations'] for v in reference['large_controls']],np.int64)
    extra = np.zeros((1,rows.shape[1]),np.int64);extra[0,0] = 1
    rows = np.concatenate([rows,extra,rows[:1]])
    # Both models start with empty scalar/component caches. A duplicate probes restoration.
    with former_implementation():
        start=time.monotonic();former=old.anharmonic(rows)*GOLDEN_RULE_FACTOR
        former_seconds=time.monotonic()-start
        former_diag=old.last_spectral_diagnostics.copy()
    print('Former full batch seconds',former_seconds,flush=True)
    start=time.monotonic();packed=new.anharmonic(rows)*GOLDEN_RULE_FACTOR
    packed_seconds=time.monotonic()-start
    bounds=(old.filter_error_bound(rows)+new.filter_error_bound(rows))*GOLDEN_RULE_FACTOR
    errors=abs(former-packed)
    if np.any(errors>bounds+1e-5) or packed[0]!=packed[-1]:
        raise ValueError('full observable agreement/order control failed')
    dense_errors = None
    if args.energy_bound==30000:
        expected=np.array([v['dense_rate_s_1'] for v in reference['large_controls']])
        dense_errors=abs(packed[:3]-expected)
        if np.any(dense_errors>new.filter_error_bound(rows[:3])*GOLDEN_RULE_FACTOR+1e-5):
            raise ValueError('dense reference agreement failed')
    small_controls=small_spectral_controls()
    report=dict(small_complex_controls=small_controls,schema='matrix.sati.sparse_sampling_speed.v1',controls_passed=True,
        basis_energy_bound_cm=args.energy_bound,basis_size=len(h.basis),workers=4,
        unique_configurations=4,input_rows=rows,sparse_matrix_nonzeros=m.nnz,
        interval_preparation_seconds=interval_seconds,former_interval_cm=old_interval,
        packed_interval_cm=interval,kernel_controls=kernel_controls,
        former_full_batch_seconds=former_seconds,packed_full_batch_seconds=packed_seconds,
        full_batch_speed_ratio=former_seconds/packed_seconds,
        speed_ratio_including_interval_preparation=former_seconds/(packed_seconds+interval_seconds),
        former_rates_s_1=former,packed_rates_s_1=packed,absolute_differences_s_1=errors,
        summed_polynomial_bounds_s_1=bounds,dense_reference_absolute_errors_s_1=dense_errors,
        former_filter_diagnostics=former_diag,packed_filter_diagnostics=new.last_spectral_diagnostics,
        scalar_cache_used=False,jit_compilation_in_timed_batches=False,
        physical_potential_changed=False,full_molecular_rate_qualified=False,
        implementation_sha256=hashlib.sha256((ROOT/'packages/matrix-trinity/src/matrix_trinity/vibronic_sparse.py').read_bytes()).hexdigest())
    args.output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:report[key] for key in ('former_full_batch_seconds','packed_full_batch_seconds','full_batch_speed_ratio')}),flush=True)
    print(args.output,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):main()

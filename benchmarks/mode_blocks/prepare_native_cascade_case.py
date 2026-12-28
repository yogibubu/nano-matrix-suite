"""Prepare the identical fixed cascade with bounded native Hamiltonian work."""
import hashlib
import json
import gzip
import numpy as np
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import benzonitrile  # noqa: F401
import prepare_cascade_case as prepare
import matrix_trinity.gvpt2_operator as operator_module
from matrix_trinity.curvilinear_vpt2 import _canonical_cubic_terms
from native_effective_operator import NativeEffectiveOperator,LazyCubicCache


original=prepare.solve_sonic_gvpt2
CoreOperator=operator_module.GVPT2EffectiveOperator
ASSEMBLY_WORKERS=1
DIAGONAL_REFERENCE=None
PHYSICAL_CASE=None



def preload_product_diagonal(field, operator, states, workspace):
    from matrix_trinity.product_diagonal import ProductDiagonalPolynomial
    from native_diagonal_remainder import threshold_sensitive_groups,diagonal_threshold_remainder
    if PHYSICAL_CASE is None:
        raise ValueError('archived diagonal reuse requires an explicit physical case')
    preparation=json.loads((DIAGONAL_REFERENCE/'preparation_status.json').read_text())
    assembly=json.loads((DIAGONAL_REFERENCE/'native_assembly.json').read_text())
    for name in ('field.npz','dipole.npz'):
        path=PHYSICAL_CASE/name
        if preparation['source_sha256'].get(str(path))!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('archived diagonal physical inputs differ')
    native_source=Path(__file__).with_name('native_effective_operator.py')
    old_native=[digest for path,digest in assembly['source_sha256'].items() if Path(path).name==native_source.name]
    if old_native!=[hashlib.sha256(native_source.read_bytes()).hexdigest()]:
        raise ValueError('archived diagonal native implementation differs')
    saved=json.loads(gzip.decompress((DIAGONAL_REFERENCE/'polyads.json.gz').read_bytes()))
    profile=saved['result']['diagnostics']['effective_operator_profile']
    checked=CoreOperator(field,workspace={'modalized':workspace['modalized'],'cubic_terms':workspace['cubic_terms']},**profile)
    if checked.workspace['effective_operator_profile']!=workspace['effective_operator_profile']:
        raise ValueError('archived diagonal operator profile differs')
    del saved,checked
    sensitive,threshold_report=threshold_sensitive_groups(operator)
    data=operator.native.data
    def remainder(occupations):
        return diagonal_threshold_remainder(np.asarray(occupations,dtype=np.int64),sensitive,data,
            operator.zero,operator.denominator_tolerance,operator.native._field_cache())
    with np.load(DIAGONAL_REFERENCE/'reference.npz') as z:
        if not np.allclose(z['frequencies_cm'],operator.frequencies,atol=1e-8,rtol=0):
            raise ValueError('archived diagonal frequencies differ')
        origin=float(z['zero_point_cm'])-float(np.sum(z['frequencies_cm']))/2
        polynomial=ProductDiagonalPolynomial.from_samples(z['states'],z['deperturbed_cm']+origin-remainder(z['states']))
        sample_count=len(z['states'])
    higher=[state for state in states if sum(state)>2]
    if not higher:raise ValueError('higher-quantum verification states are required')
    rng=np.random.default_rng(0)
    selected=[higher[i] for i in rng.choice(len(higher),min(8,len(higher)),replace=False)]
    selected.append(max(higher,key=lambda state:max(operator.frequencies[i] for i,value in enumerate(state) if value)))
    allowed=set(states)
    for group in sensitive:
        shift=data.shifts[group];initial=np.maximum(-shift,0);extra=3-int(initial.sum())
        if extra not in (1,2):continue
        occupied=np.flatnonzero(shift)
        from itertools import combinations_with_replacement
        for modes in combinations_with_replacement(occupied,extra):
            trial=initial.copy()
            for mode in modes:trial[mode]+=1
            trial=tuple(map(int,trial))
            if trial in allowed:selected.append(trial)
    selected=tuple(dict.fromkeys(selected))
    operator.diagonal(selected[0])
    with ThreadPoolExecutor(max_workers=ASSEMBLY_WORKERS) as pool:
        actual=tuple(pool.map(operator.diagonal,selected))
    corrections=remainder(selected)
    errors=np.array([abs(polynomial.evaluate(state)+delta-value) for state,delta,value in zip(selected,corrections,actual)])
    if float(errors.max())>1e-7:
        raise ValueError('independent higher-quantum diagonal verification failed: '+str(errors.max()))
    corrections=remainder(states)
    for state,delta in zip(states,corrections):operator.diagonal_cache.setdefault(state,polynomial.evaluate(state)+delta)
    report=dict(source=str(DIAGONAL_REFERENCE),source_product_samples=sample_count,
        reused_diagonal_states=len(states),independent_higher_quantum_checks=len(selected),
        maximum_check_error_cm=float(errors.max()),check_tolerance_cm=1e-7,
        numerical_threshold_remainder=threshold_report,
        scope='Exact Newton reconstruction of the quadratic part of the unmixed diagonal, with amplitude-dependent numerical-threshold contributions evaluated explicitly. Identical fields and reversal-symmetric virtual exclusions required. Resonance edges, eigenstates, and moments are calculated directly.')
    workspace['diagonal_reference_validation']=report
    print('Verified archived quadratic diagonal',json.dumps(report),flush=True)


def accelerated(field,**options):
    options.setdefault('retain_rejected_resonances',False)
    workspace=options['_workspace'];modal=workspace['modalized']
    terms=_canonical_cubic_terms(modal[2],modal[4],0.)
    workspace['cubic_terms']=terms;workspace['cubic_couplings']=LazyCubicCache(terms)
    operator_factory=NativeEffectiveOperator
    if ASSEMBLY_WORKERS>1 or DIAGONAL_REFERENCE is not None:
        states=options.get('candidate_states')
        if states is None:
            raise ValueError('parallel diagonal assembly requires an explicit fixed candidate catalog')
        controls={key:options[key] for key in (
            'resonance_policy','fermi_window_cm','dd_window_cm','martin_threshold_cm',
            'numerical_zero_cm','denominator_tolerance_cm','polyad_excluded_modes','resonance_criteria') if key in options}
        operator=NativeEffectiveOperator(field,workspace=workspace,**controls)
        states=tuple(map(tuple,states))
        options['candidate_states']=states
        if DIAGONAL_REFERENCE is not None:
            preload_product_diagonal(field,operator,states,workspace)
        else:
            if states:
                operator.diagonal(states[0])  # Compile before starting concurrent contractions.
            with ThreadPoolExecutor(max_workers=ASSEMBLY_WORKERS) as pool:
                tuple(pool.map(operator.diagonal,states))
        def reuse(requested_field,**requested):
            if requested_field is not field or requested.get('workspace') is not workspace:
                raise ValueError('parallel assembly cannot reuse a different field or workspace')
            CoreOperator(requested_field,**requested)  # Validate the complete operator profile.
            return operator
        operator_factory=reuse
    # Select the already qualified implementation for this call only. A
    # benchmark must never replace the shared operator in another workflow.
    solved=original(field,_effective_operator_factory=operator_factory,**options)
    if ASSEMBLY_WORKERS>1 or DIAGONAL_REFERENCE is not None:
        if hasattr(operator,'spectator_statistics'):
            solved=replace(solved,diagnostics={**solved.diagnostics,'spectator_reuse':dict(operator.spectator_statistics)})
    # Rejected candidate diagnostics do not enter the fixed operator. Preserve
    # their aggregate counts, and archive every accepted edge and full matrix.
    return replace(solved,resonances=tuple(r for r in solved.resonances if r['decision']=='accepted'),
        diagnostics={**solved.diagnostics,**({'diagonal_reference_validation':workspace['diagonal_reference_validation']}
            if 'diagonal_reference_validation' in workspace else {})})


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    import sys
    if '--spectator-reuse' in sys.argv:
        from spectator_effective_operator import SpectatorEffectiveOperator
        NativeEffectiveOperator=SpectatorEffectiveOperator
        sys.argv.remove('--spectator-reuse')
    if '--assembly-workers' in sys.argv:
        index=sys.argv.index('--assembly-workers')
        ASSEMBLY_WORKERS=int(sys.argv[index+1]);del sys.argv[index:index+2]
        if ASSEMBLY_WORKERS<1:raise SystemExit('assembly-workers must be positive')
    if '--diagonal-reference' in sys.argv:
        index=sys.argv.index('--diagonal-reference')
        DIAGONAL_REFERENCE=Path(sys.argv[index+1]);del sys.argv[index:index+2]
        PHYSICAL_CASE=Path(sys.argv[sys.argv.index('--case')+1])
    start=perf_counter();prepare.solve_sonic_gvpt2=accelerated
    with threadpool_limits(limits=1):prepare.main()
    directory=Path(sys.argv[sys.argv.index('--output')+1])
    report=dict(seconds=perf_counter()-start,assembly_workers=ASSEMBLY_WORKERS,
        diagonal_reference=None if DIAGONAL_REFERENCE is None else str(DIAGONAL_REFERENCE),spectator_reuse=NativeEffectiveOperator.__name__=='SpectatorEffectiveOperator',method='Native exact cubic virtual-path contractions; scalar indexed Fermi lookup; legacy GDV special couplings and full diagonal formula retained.',
        no_virtual_truncation=True,new_electronic_jobs=0,
        source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
            (Path(__file__),Path(__file__).with_name('native_effective_operator.py'),Path(__file__).with_name('spectator_effective_operator.py'))})
    (directory/'native_assembly.json').write_text(json.dumps(report,indent=2)+'\n')

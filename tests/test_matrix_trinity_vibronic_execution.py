"""Model definitions, native parallel execution and FFT normalization."""
from dataclasses import replace
from itertools import combinations
from math import comb
import numpy as np
import pytest
from matrix_trinity import (ESALCHarmonicState, harmonic_vibronic_from_esalc,
    harmonic_vibronic_occupations, harmonic_vibronic_ti,
    harmonic_vibronic_correlation, harmonic_vibronic_td)
from tests.test_matrix_trinity_vibronic_harmonic import two_mode_model, workflow_request


def reference_occupations(n,quanta,cls):
    def partitions(total,count):
        if count==1:yield (total,);return
        for first in range(1,total-count+2):
            for rest in partitions(total-first,count-1):yield (first,)+rest
    result=[(0,)*n]
    for total in range(1,quanta+1):
        for count in range(1,min(n,total,cls)+1):
            for active in combinations(range(n),count):
                for values in partitions(total,count):
                    row=[0]*n
                    for mode,value in zip(active,values,strict=True):row[mode]=value
                    result.append(tuple(row))
    return result


@pytest.mark.parametrize('n,quanta,cls',[(1,12,1),(7,7,3),(12,4,4),(4,0,4),(4,7,0)])
def test_compiled_parallel_unranking_preserves_exact_selection(n,quanta,cls):
    reference=reference_occupations(n,quanta,cls)
    assert len(reference)==1+sum(comb(n,k)*comb(quanta,k) for k in range(1,min(n,quanta,cls)+1))
    for workers in (1,4):
        assert harmonic_vibronic_occupations(n,quanta,cls,workers=workers)==reference
    with pytest.raises(MemoryError):harmonic_vibronic_occupations(n,100,cls or 1,maximum_states=1)


def _same_serialized_lines(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            if isinstance(a[key], float) and key not in {'population', 'wavenumber_cm'}:
                # Unit-scale model amplitudes: allow arithmetic roundoff,
                # including cancellation in the signed component strengths.
                np.testing.assert_allclose(a[key], b[key],
                    atol=32*np.finfo(float).eps, rtol=32*np.finfo(float).eps)
            else:
                assert a[key] == b[key]


def test_ti_worker_invariance_and_budget_prefix():
    m=two_mode_model()
    kw=dict(temperature_K=300,maximum_initial_quanta=5,maximum_final_quanta=12,maximum_transitions=1200)
    one=harmonic_vibronic_ti(m,workers=1,**kw);four=harmonic_vibronic_ti(m,workers=4,**kw)
    _same_serialized_lines(one['lines'],four['lines'])
    np.testing.assert_array_max_ulp(one['diagnostics']['computed_strength_au2'],
        four['diagnostics']['computed_strength_au2'],maxulp=32)
    assert four['diagnostics']['workers']>1
    short=harmonic_vibronic_ti(m,workers=4,**{**kw,'maximum_transitions':10})
    _same_serialized_lines(short['lines'],one['lines'][:10])
    assert short['diagnostics']['transition_budget_exhausted']
    with pytest.raises(MemoryError):harmonic_vibronic_ti(m,maximum_integrals=1)
    for workers in (-1,True,1.5):
        with pytest.raises(ValueError,match='workers'):harmonic_vibronic_ti(m,workers=workers)


@pytest.mark.parametrize('temperature',[0.,300.])
def test_td_parallel_memory_bound_and_hermitian_fft_against_complex_reference(temperature):
    m=two_mode_model();kw=dict(time_points=513,temperature_K=temperature,time_step_fs=.5,gaussian_sigma_cm=100)
    a=harmonic_vibronic_td(m,workers=1,fft_workers=1,**kw)
    b=harmonic_vibronic_td(m,workers=4,fft_workers=3,**kw)
    np.testing.assert_allclose(a['correlation'],b['correlation'],rtol=0,atol=0)
    np.testing.assert_allclose(a['density_au2_per_cm'],b['density_au2_per_cm'],atol=2e-18,rtol=2e-13)
    from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
    tau=PHASE_PER_CM_FS*a['times_fs'];signal=a['correlation']*np.exp(1j*a['origin_cm']*tau)*np.exp(-.5*(100*tau)**2)
    full=np.r_[signal,np.conj(signal[-2:0:-1])]
    expected=np.fft.fftshift(np.fft.ifft(full).real)*len(full)*PHASE_PER_CM_FS*.5/(2*np.pi)
    np.testing.assert_allclose(a['density_au2_per_cm'],expected,rtol=2e-12,atol=1e-17)
    components=b['component_densities_au2_per_cm']
    np.testing.assert_allclose(sum(components.values()),b['density_au2_per_cm'],atol=1e-18)
    limited=harmonic_vibronic_correlation(m,np.linspace(0,40,40),workers=4,chunk_size=32,memory_budget_bytes=16384)
    assert limited['diagnostics']['estimated_parallel_workspace_bytes']<=16384
    assert a['diagnostics']['active_gaussian_dimension']==(2 if temperature==0 else 4)


def states():
    initial=ESALCHarmonicState([[.12,.02],[.02,.2]],[[.8,.03],[.03,.9]],[0.,0.],'native')
    final=ESALCHarmonicState([[.18,.03],[.03,.22]],initial.metric_inverse_amu,[.12,-.08],'native')
    return initial,final


@pytest.mark.parametrize('adiabatic,vertical',[('AH','VH'),('AS','VG'),('ASF','VGF')])
def test_adiabatic_vertical_equivalence_for_same_quadratic_potential(adiabatic,vertical):
    initial,final=states();dipole=dict(transition_dipole_au=[1.,.2,.1])
    a=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=20000,pes_model=adiabatic,**dipole)
    # Re-expand exactly the effective adiabatic potential at the initial minimum.
    from matrix_trinity.vibronic_harmonic import _prepare_pes_model
    _,effective=_prepare_pes_model(initial,final,adiabatic)
    force=np.asarray(effective.force_constants_hartree);shift=np.asarray(final.reference_esalc)
    from matrix_gf.harmonic import CM_PER_HARTREE
    at_fc=replace(final,reference_esalc=[0.,0.],gradient_hartree=-force@shift)
    b=harmonic_vibronic_from_esalc(initial,at_fc,electronic_gap_cm=20000+.5*shift@force@shift*CM_PER_HARTREE,pes_model=vertical,**dipole)
    t=np.linspace(0,100,31)
    np.testing.assert_allclose(harmonic_vibronic_correlation(a,t)['correlation'],harmonic_vibronic_correlation(b,t)['correlation'],atol=2e-12)
    assert b.origin_cm==pytest.approx(a.origin_cm)
    if adiabatic=='AS':np.testing.assert_allclose(a.initial_frequencies_cm,a.final_frequencies_cm)


def test_models_require_correct_expansion_data_and_no_final_hessian_for_as_vg():
    initial,final=states();kw=dict(electronic_gap_cm=20000,transition_dipole_au=[1,0,0])
    for code in ('AH','AS','ASF'):
        with pytest.raises(ValueError,match='final-minimum'):harmonic_vibronic_from_esalc(initial,replace(final,gradient_hartree=[.01,0]),pes_model=code,**kw)
    for code in ('VH','VG','VGF'):
        with pytest.raises(ValueError,match='explicit final gradient'):harmonic_vibronic_from_esalc(initial,final,pes_model=code,**kw)
        with pytest.raises(ValueError,match='expansion points'):harmonic_vibronic_from_esalc(initial,replace(final,gradient_hartree=[.01,0]),pes_model=code,**kw)
    for code,reference,gradient in [('AS',[.1,-.1],None),('VG',[0,0],[.01,-.01])]:
        no_hessian=replace(final,force_constants_hartree=None,metric_inverse_amu=None,reference_esalc=reference,gradient_hartree=gradient)
        m=harmonic_vibronic_from_esalc(initial,no_hessian,pes_model=code,**kw)
        np.testing.assert_allclose(m.final_frequencies_cm,m.initial_frequencies_cm)
    from matrix_trinity.vibronic_workflow import run_esalc_vibronic_workflow
    request=workflow_request();request['pes_model']='VG';request['final'].update(reference_esalc=[0,0],gradient_hartree=[.01,-.01])
    request['final'].pop('force_constants_hartree');request['final'].pop('metric_inverse_amu')
    request['ti']['workers']=2;request['td'].update(workers=2,fft_workers=2)
    result=run_esalc_vibronic_workflow(request)
    assert result['model']['provenance']['pes_model']=='VG'
    import json,jsonschema
    from pathlib import Path
    schema=json.loads((Path(__file__).resolve().parents[1]/'docs/schemas/matrix.trinity.esalc_vibronic_request.v1.json').read_text())
    jsonschema.validate(request,schema)


def test_vertical_model_at_emitting_minimum_and_frequency_model_degenerate_gauge():
    initial,final=states();gap=20000.;kw=dict(transition_dipole_au=[1.,.2,.1])
    from matrix_gf.harmonic import CM_PER_HARTREE
    # Upper-state minimum used as the expansion point for the lower surface.
    shift=np.asarray(final.reference_esalc);f=np.asarray(initial.force_constants_hartree)
    lower_vertical=replace(initial,reference_esalc=shift,gradient_hartree=f@shift)
    ah=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=gap,pes_model='AH',**kw)
    vh=harmonic_vibronic_from_esalc(lower_vertical,final,electronic_gap_cm=gap-.5*shift@f@shift*CM_PER_HARTREE,pes_model='VH',reference_state='final',**kw)
    t=np.linspace(0,50,19)
    np.testing.assert_allclose(harmonic_vibronic_correlation(ah,t,kind='emission')['correlation'],harmonic_vibronic_correlation(vh,t,kind='emission')['correlation'],atol=2e-12)
    # Projecting within a degenerate initial eigenspace must not depend on its gauge.
    initial=ESALCHarmonicState(np.eye(2)*.1,np.eye(2),[0.,0.],'common')
    final=ESALCHarmonicState([[.15,.04],[.04,.2]],np.eye(2),[.1,-.08],'common')
    angle=.49;c=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    a=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=gap,pes_model='ASF',**kw)
    b=harmonic_vibronic_from_esalc(replace(initial,force_constants_hartree=c@initial.force_constants_hartree@c.T),
        replace(final,force_constants_hartree=c@final.force_constants_hartree@c.T,reference_esalc=c@final.reference_esalc),electronic_gap_cm=gap,pes_model='ASF',**kw)
    np.testing.assert_allclose(harmonic_vibronic_correlation(a,t)['correlation'],harmonic_vibronic_correlation(b,t)['correlation'],atol=2e-12)

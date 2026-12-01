"""Exactness of the small-system dispatch against the existing general owners."""
import numpy as np
import pytest
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti,_integral_dag
from matrix_trinity.vibronic_kernels import transition_amplitudes
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation


def model(n):
    rng=np.random.default_rng(20261029+n)
    rotation=np.linalg.qr(rng.normal(size=(n,n)))[0]
    return HarmonicVibronicModel(np.linspace(300.,1500.,n),np.linspace(350.,1600.,n),
        rotation,np.linspace(.1,.4,n),25000.,rng.normal(size=3)+.2j*rng.normal(size=3),
        .1*(rng.normal(size=(3,n))+.2j*rng.normal(size=(3,n))),
        transition_momentum_dimensionless_au=.03*rng.normal(size=(3,n)))


@pytest.mark.parametrize('n,initial,final',[(1,4,60),(3,2,6),(6,1,4)])
def test_compiled_small_enumeration_preserves_full_operator(n,initial,final):
    m=model(n)
    result=harmonic_vibronic_ti(m,temperature_K=300.,maximum_initial_quanta=initial,
        maximum_final_quanta=final,maximum_class=n,maximum_transitions=10000,
        maximum_integrals=50000,workers=2)
    assert 'reused from adaptive TI' in result['diagnostics']['integral_backend']
    rows=result['lines'];states=np.array([r['initial_quanta']+r['final_quanta'] for r in rows])
    g=harmonic_gaussian_generator(m)
    ids,values=_integral_dag(states,g['matrix'],g['linear'],g['ht_linear'],50000,np.exp(g['log_ground']))
    amplitudes=np.empty((len(states),5))
    transition_amplitudes(0,len(states),states,ids,values,m.transition_dipole_au,
        g['ht_constant'],g['ht_linear'],amplitudes)
    reference=np.array([[r[k] for k in ('FC_overlap','FC_strength_au2','HT_strength_au2',
        'interference_au2','strength_au2')] for r in rows])
    np.testing.assert_allclose(amplitudes,reference,rtol=2e-13,atol=2e-15)


def test_small_time_blocks_preserve_thermal_complex_interference():
    m=model(3);times=np.linspace(0.,400.,1025)
    reference=harmonic_vibronic_correlation(m,times,temperature_K=300.,chunk_size=8,workers=4)
    fast=harmonic_vibronic_correlation(m,times,temperature_K=300.,workers=4)
    assert fast['diagnostics']['chunk_size']==256
    for name in ('FC','HT','interference'):
        np.testing.assert_allclose(fast['components'][name],reference['components'][name],rtol=2e-13,atol=2e-14)


def test_small_cache_keeps_declared_failure_boundary():
    with pytest.raises(MemoryError,match='cache budget'):
        harmonic_vibronic_ti(model(3),temperature_K=300.,maximum_initial_quanta=2,
            maximum_final_quanta=6,maximum_class=3,maximum_transitions=10000,maximum_integrals=10)


def test_lazy_gf_exports_and_esalc_preparation_keep_their_owner():
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,mass_weighted_cartesian_hessian
    from matrix_qm import mass_weighted_cartesian_hessian as owner
    from matrix_trinity.vibronic_harmonic import ESALCHarmonicState
    assert mass_weighted_cartesian_hessian is owner
    field=np.diag([.01,.02,.03])
    state=ESALCHarmonicState(field,np.eye(3),np.zeros(3),'small-system-test')
    frequencies,transform,origin,energy=state.modes()
    np.testing.assert_allclose(frequencies,np.sqrt(np.diag(field))*HESSIAN_EIGENVALUE_TO_CM)
    assert transform.shape==(3,3) and energy==0.
    np.testing.assert_array_equal(origin,np.zeros(3))

"""Frozen molecular reference assembly uses the resident statistical owners."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from freeze_reference_sctst_sct import complete_statistics
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy


def calculation(cutoff):
    states=np.arange(cutoff+1,dtype=int)[:,None]
    energy=np.arange(0.,12000.1,5.)
    table=expit((energy[None,:]-1000.-1500.*states)/70.)[:,None,:]
    d=dict(states=states,T=np.array([300.,600.]),origin=0.,model=HDCPolynomialEnergy(0.,np.array([1500.]),np.zeros((1,1))),
        maximum=cutoff,weights=np.ones((3,len(states))),keep=np.ones(len(states),bool),
        rotation_energy=np.array([0.,137.5]),rotation_weights=np.array([1.,3.]),
        logden=np.zeros(2),logvolume=np.zeros(2),case='analytic-control')
    return complete_statistics(d,energy,table,save_spectra=False)


def test_harmonic_reservoir_completion_is_independent_of_low_shell():
    a,b=calculation(1),calculation(2)
    np.testing.assert_allclose(a['rates'],b['rates'],rtol=2e-8)
    assert np.all(np.asarray(a['tail_fraction'])>np.asarray(b['tail_fraction']))


def test_frozen_exact_occupation_measure_matches_direct_control():
    result=calculation(2)
    np.testing.assert_allclose(result['WL_relative_difference'],0.,atol=1e-15)
    np.testing.assert_allclose(result['WL_relative_standard_error'],0.,atol=1e-15)
    assert result['retained_channels']==3 and result['omitted_channels']==0

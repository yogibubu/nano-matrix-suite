"""The shared spectral interface retains the native harmonic-cone limit."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from freeze_reference_sctst_sct import complete_statistics
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_trinity.spectral_tail import spectral_matched_tail_factors


def test_spectral_and_native_harmonic_cones_are_identical(tmp_path):
    T=np.array([300.,600.]);beta=1.438776877/T
    model=HDCPolynomialEnergy(1000.,np.array([500.]),np.zeros((1,1)))
    states=np.arange(3)[:,None];E=np.arange(0.,20000.1,10.)
    table=expit((E[None,None,:]-1000.-states[:,None,:]*500.)/100.)
    d=dict(T=T,states=states,weights=np.ones((4,3)),model=model,maximum=2,
           origin=0.,logvolume=np.zeros(2),logden=np.zeros(2),
           rotation_energy=np.zeros(1),rotation_weights=np.ones(1),
           keep=np.ones(3,bool),case='synthetic',output_directory=tmp_path/'native')
    native=complete_statistics(d,E,table)
    matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=2)
    tail=spectral_matched_tail_factors(model,matched,np.arange(65)[None,:]*500.,inverse_temperatures=beta)
    spectral=complete_statistics(dict(d,output_directory=tmp_path/'spectral'),E,table,spectral_tail=tail)
    np.testing.assert_allclose(spectral['rates'],native['rates'],rtol=1e-12)
    a=np.load(tmp_path/'native/statistical_spectra.npz');b=np.load(tmp_path/'spectral/statistical_spectra.npz')
    np.testing.assert_allclose(a['rovibrational_cumulative_probability'],b['rovibrational_cumulative_probability'],rtol=1e-12,atol=1e-13)

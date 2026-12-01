"""Absolute normalization of the J-integrated flux against canonical momentum integration."""
import numpy as np
from scipy.constants import Boltzmann, h
from scipy.integrate import trapezoid
from matrix_kinetics.vrc_tst import RigidFragment, PivotFacet, CanonicalVRC
from matrix_kinetics.vrc_resolved import energy_surface_flux, rigid_partition_per_cm3, CM_J


def test_energy_flux_laplace_matches_canonical_at_one_surface():
    a=RigidFragment(np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),np.array([14.,1.,1.]))
    b=RigidFragment(np.array([[0.,0.,0.],[0.,0.,1.4]]),np.array([79.,1.]))
    engine=CanonicalVRC(a,b,lambda x: np.zeros(len(x)),potential_id='free-rotors',rotationally_invariant=True)
    surface=(PivotFacet((0.,0.,0.),(0.,0.,0.),5.),)
    energy=np.linspace(0,18000,1801)
    flux=energy_surface_flux(engine,surface,energy,reference='free',power=4,replicates=2)
    T=300.
    rate=trapezoid(flux.crp*np.exp(-energy*CM_J/(Boltzmann*T)),energy*CM_J)/h/rigid_partition_per_cm3(a,b,[T])[0]
    canonical=engine.estimate(surface,[T],min_power=4,max_power=5,replicates=2).rates_cm3_molecule_s[0]
    np.testing.assert_allclose(rate,canonical,rtol=1e-6)
    assert flux.crp[0]==0
    assert flux.as_microcanonical_flux().included_sectors==('relative_translation','fragment_rotation')

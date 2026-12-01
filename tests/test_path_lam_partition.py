import numpy as np
import pytest
from matrix_trinity.path_lam_partition import PeriodicLAMPath


def make(shift=0.,sam=None):
 phi=np.linspace(0,2*np.pi,25);v=np.tile(4*(1-np.cos(3*phi))+shift,(2,1))
 return PeriodicLAMPath([-.15,0.],phi,v,np.ones_like(v)*.7,temperatures_K=[200.,1000.],log_sam_partition=sam,
     symmetry_number=3,degree=6,held_out_indices=[3,7,11,15,19])


def test_path_identity_and_absolute_energy_shift():
 a=make();b=make(12.)
 qa=a.partition(-.05,basis_size=81)['log_partition'];qb=b.partition(-.05,basis_size=81)['log_partition']
 assert np.allclose(qb-qa,-a.beta*12.,atol=1e-10)
 assert np.allclose(a.partition(0.,basis_size=81)['log_partition'],qa,atol=1e-10)
 with pytest.raises(ValueError):a.partition(-.16)


def test_conditional_sam_scalar_shift_cancels_exactly():
 sam=np.ones((2,25,2))*np.array([10.,20.])[None,None,:]
 a=make();b=make(sam=sam)
 assert np.allclose(a.partition(-.1,basis_size=81)['log_partition'],b.partition(-.1,basis_size=81)['log_partition'],atol=1e-10)

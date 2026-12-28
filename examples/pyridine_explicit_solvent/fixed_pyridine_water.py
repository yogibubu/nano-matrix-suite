"""Published pyridine virtual-site field on the existing rigid-water owner.

The massless site is an electrostatic site only. It never enters the MD
atom map or integrator. Its analytic position derivative is contracted back
onto the three physical atoms that define it.
"""
from copy import deepcopy
import numpy as np
from fixed_indole_water import FixedIndoleWater
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

class FixedPyridineWater(FixedIndoleWater):
    def __init__(self,parameters,axes_angstrom,water_count,**kwargs):
        atoms=parameters['solute_atoms'];self.physical_atom_count=len(atoms)
        assert self.physical_atom_count==11
        self.vs=parameters['virtual_site'];assert self.vs['charge_e']==-.275
        augmented=deepcopy(parameters);augmented['solute_atoms'].append(dict(element='X',charge_e=self.vs['charge_e'],rmin_half_angstrom=0.,epsilon_kcal_mol=0.))
        super().__init__(augmented,axes_angstrom,water_count,**kwargs)
        # OPLS-AA uses geometric sigma and epsilon. The base owner already
        # uses geometric epsilon; replace its arithmetic contact radius.
        self.cross_rmin=np.sqrt(2*self.r[:,None]*self.water.sigma_bohr*2**(1/6))

    def virtual_site(self,core):
        n,c1,c2=self.vs['defining_atoms_zero_based'];v=2*core[n]-core[c1]-core[c2];length=np.linalg.norm(v)
        if length<1e-10:raise ValueError('Undefined pyridine lone-pair bisector')
        u=v/length;distance=self.vs['distance_angstrom']*ANGSTROM_TO_BOHR
        jac=distance*(np.eye(3)-np.outer(u,u))/length
        return core[n]+distance*u,(n,c1,c2),(np.eye(3)+2*jac,-jac,-jac)

    def energy_gradient(self,coordinates_bohr):
        xyz=np.asarray(coordinates_bohr,dtype=float);n=self.physical_atom_count
        if xyz.shape!=(n+3*self.water.water_count,3):raise ValueError('Physical pyridine/water atom map required')
        site,parents,jac=self.virtual_site(xyz[:n]);aug=np.vstack([xyz[:n],site,xyz[n:]])
        value=super().energy_gradient(aug);g=value.gradient_hartree_per_bohr
        physical=np.vstack([g[:n],g[n+1:]])
        for parent,j in zip(parents,jac):physical[parent]+=j.T@g[n]
        return AnalyticEvaluation(value.energy_hartree,physical)

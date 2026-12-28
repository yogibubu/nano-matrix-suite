"""Stationary energies and analytic gradients for fixed metal orbital profiles.

Shell levels, their existing coordination coefficients and the six interatomic
H0 couplings enter the ground-state model. Optical response parameters are absent.
The published parameter table and native SCC/gradient kernels are reused.
An optional smooth coordination embedding contributes to nuclear energy only.
"""
from dataclasses import FrozenInstanceError, replace, asdict
from copy import copy
from hashlib import sha256
import json
from types import MappingProxyType

import numpy as np

from .calculator import GFN2Calculator
from .gradients import (coordination_response_gradient_sparse)
from .hamiltonian import extended_hueckel_hamiltonian_derivatives_sparse
from .parameter_profiles import GFN2OnsiteProfile
from .parameters import ELEMENT_SYMBOLS, EV_PER_HARTREE
from .metal_cohesion import CoordinationCohesion
from .pair_repulsion_mixing import PairRepulsionMixing, PairRepulsionOverride

CHANNELS = ('dd', 'ds', 'dp', 'ss', 'sp', 'pp')


class MetalOrbitalProfile(GFN2OnsiteProfile):
    """Immutable element-specific level offsets and interatomic multipliers."""

    def __init__(self, symbol, shifts_ev, coupling_factors, *,
                 coordination_shifts_ev=(0., 0., 0.),
                 shell_hardness_factors=(1., 1., 1.)):
        if symbol not in ELEMENT_SYMBOLS:
            raise ValueError('Unknown element')
        shifts = tuple(float(x) for x in shifts_ev)
        factors = tuple(float(x) for x in coupling_factors)
        coordination = tuple(float(x) for x in coordination_shifts_ev)
        hardness = tuple(float(x) for x in shell_hardness_factors)
        if (len(shifts) != 3 or len(factors) != 6
                or not np.isfinite(shifts + factors).all()
                or any(x <= 0 for x in factors)):
            raise ValueError('Require three finite d/s/p shifts and six positive factors')
        if len(coordination)!=3 or not np.isfinite(coordination).all():
            raise ValueError('Require three finite d/s/p coordination offsets in eV per CN')
        if len(hardness)!=3 or not np.isfinite(hardness).all() or min(hardness)<=0:
            raise ValueError('Require three positive finite d/s/p shell-hardness factors')
        super().__init__(((0, 1.),), name='fixed-metal-orbital-profile-v1')
        object.__setattr__(self, 'symbol', symbol)
        object.__setattr__(self, 'number', ELEMENT_SYMBOLS.index(symbol) + 1)
        object.__setattr__(self, 'shifts_ev', shifts)
        object.__setattr__(self, 'coupling_factors', factors)
        object.__setattr__(self, 'coordination_shifts_ev', coordination)
        object.__setattr__(self, 'shell_hardness_factors', hardness)

    def __setattr__(self, name, value):
        raise FrozenInstanceError('Metal orbital profiles are immutable')

    @property
    def is_identity(self):
        return (all(x == 0 for x in self.shifts_ev)
                and all(x == 1 for x in self.coupling_factors)
                and all(x == 0 for x in self.coordination_shifts_ev)
                and all(x == 1 for x in self.shell_hardness_factors))

    @property
    def content_sha256(self):
        payload=[self.name,self.symbol,self.shifts_ev,self.coupling_factors]
        # Preserve identifiers and checkpoints of the unchanged model.
        if any(self.coordination_shifts_ev):payload.append(self.coordination_shifts_ev)
        if any(x!=1. for x in self.shell_hardness_factors):
            payload.append(['shell-hardness-factors-v1',self.shell_hardness_factors])
        return sha256(json.dumps(payload).encode()).hexdigest()

    def apply(self, atomic_numbers, baseline):
        offsets = dict(zip(('d', 's', 'p'), self.shifts_ev))
        coordination = dict(zip(('d', 's', 'p'), self.coordination_shifts_ev))
        return tuple(MappingProxyType({
            shell: replace(value, level_hartree=value.level_hartree
                           + (offsets.get(shell[-1], 0.) / EV_PER_HARTREE
                              if number == self.number else 0.),
                           coordination_shift_hartree=value.coordination_shift_hartree
                           + (coordination.get(shell[-1],0.)/EV_PER_HARTREE
                              if number==self.number else 0.))
            for (element, shell), value in baseline.items() if element == number
        }) for number in atomic_numbers)

    def pair_factors(self, atoms, shells, *, atomic_numbers=None):
        atoms = np.asarray(atoms)
        labels = np.asarray([str(x)[-1] for x in shells])
        factors = np.ones((len(atoms), len(atoms)))
        eligible=np.ones((len(atoms),len(atoms)),dtype=bool)
        if atomic_numbers is not None:
            metal=np.asarray(atomic_numbers)[atoms]==self.number
            eligible=metal[:,None]|metal[None,:]
        for (left, right), scale in zip(CHANNELS, self.coupling_factors):
            mask = ((labels[:, None] == left) & (labels[None, :] == right))
            factors[eligible & (atoms[:, None] != atoms[None, :]) & (mask | mask.T)] = scale
        return factors


class MetalGeometryCalculator(GFN2Calculator):
    """Native dense metal SCC with a consistent interatomic H0 derivative."""

    def __init__(self, atoms, *, metal_profile, repulsion_factors=(1., 1.), cohesion=None,
                 pair_repulsion_mixing=None, **kwargs):
        if not isinstance(metal_profile, MetalOrbitalProfile):
            raise TypeError('metal_profile must be a MetalOrbitalProfile')
        atoms=tuple(atoms)
        self._metal_indices=np.flatnonzero([symbol==metal_profile.symbol for symbol in atoms])
        if not len(self._metal_indices):raise ValueError('The selected metal is absent')
        self._monometallic=len(self._metal_indices)==len(atoms)
        if kwargs.get('onsite_profile') is not None or kwargs.get('nn_enabled', False):
            raise ValueError('Do not combine distinct orbital parameter profiles')
        if kwargs.get('symmetry_contract') is not None:
            raise ValueError('Use unconstrained Cartesian geometry optimization')
        if kwargs.get('density_solver', 'diagonalization') != 'diagonalization':
            raise ValueError('Metal geometry profile currently requires dense diagonalization')
        factors=tuple(float(x) for x in repulsion_factors)
        if len(factors)!=2 or not all(np.isfinite(x) and x>0 for x in factors):
            raise ValueError('Require positive finite repulsion exponent/charge factors')
        kwargs['density_solver'] = 'diagonalization'
        self.metal_profile = metal_profile
        if cohesion is not None and not isinstance(cohesion,CoordinationCohesion):
            raise TypeError('cohesion must be a CoordinationCohesion profile')
        self._cohesion=CoordinationCohesion() if cohesion is None else cohesion
        if pair_repulsion_mixing is not None and not isinstance(pair_repulsion_mixing, (PairRepulsionMixing,PairRepulsionOverride)):
            raise TypeError('Require a PairRepulsionMixing or PairRepulsionOverride rule')
        super().__init__(atoms, onsite_profile=metal_profile, **kwargs)
        self._pair_repulsion_mixing = pair_repulsion_mixing
        if pair_repulsion_mixing is not None and (pair_repulsion_mixing.is_identity
                or not all(z in self.atomic_numbers for z in
                           (pair_repulsion_mixing.first_number, pair_repulsion_mixing.second_number))):
            self._pair_repulsion_mixing = None
        self.repulsion_factors=factors
        if any(value!=1. for value in metal_profile.shell_hardness_factors):
            angular=dict(zip(('d','s','p'),metal_profile.shell_hardness_factors))
            shell_labels={j:self._basis_template.spherical_shell[k]
                for k,j in enumerate(self._partition.orbital_shell)}
            hardness=np.array(self._partition.hardness_hartree,dtype=float)
            for index,label in shell_labels.items():
                if self._partition.shell_atom[index] in self._metal_indices:
                    hardness[index]*=angular[label[-1]]
            self._partition=replace(self._partition,hardness_hartree=tuple(hardness))
            self._small_native_scf_configuration=dict(self._small_native_scf_configuration,
                shell_hardness=hardness)

        number=metal_profile.number
        if factors!=(1., 1.):
            # Elemental repulsion parameters enter every native pair containing
            # that element, including heteronuclear molecule--metal contacts.
            # The D4 effective charges are independent, unchanged parameters.
            self._atom_parameters=dict(self._atom_parameters)
            self._atom_parameters[number]=replace(self._atom_parameters[number],
                alpha=self._atom_parameters[number].alpha*factors[0],
                effective_nuclear_charge=self._atom_parameters[number].effective_nuclear_charge*factors[1])
            self._repulsion_alpha=self._repulsion_alpha.copy()
            self._effective_nuclear_charges=self._effective_nuclear_charges.copy()
            self._repulsion_alpha[self._metal_indices]*=factors[0]
            self._effective_nuclear_charges[self._metal_indices]*=factors[1]
            self._repulsion_alpha.setflags(write=False)
            self._effective_nuclear_charges.setflags(write=False)
            self._small_native_scf_configuration=dict(self._small_native_scf_configuration,
                repulsion_alpha=self._repulsion_alpha,
                effective_nuclear_charges=self._effective_nuclear_charges)
        # A custom H0 profile uses the same atomic-moment fixed point at
        # nearby geometries, including gapped references. The calculator's
        # normal convergence criterion and final canonical checks still apply.
        self._prefer_multipole_mixing = not metal_profile.is_identity
        self._metal_pair_factors = metal_profile.pair_factors(
            self._basis_template.spherical_atom, self._basis_template.spherical_shell,
            atomic_numbers=self.atomic_numbers)

    def _model(self, coordinates, **kwargs):
        model = super()._model(coordinates, **kwargs)
        if np.all(self._metal_pair_factors == 1):
            return model
        self._active_native_model_prepared = False
        return (*model[:4], model[4] * self._metal_pair_factors, *model[5:])

    def _single_point(self, coordinates_bohr, **kwargs):
        # A native accelerator fallback may re-enter this wrapper. Apply the
        # nuclear and H0 corrections only once, at the outermost call.
        self._metal_point_depth=getattr(self,'_metal_point_depth',0)+1
        try:
            result = super()._single_point(coordinates_bohr, **kwargs)
        finally:
            self._metal_point_depth-=1
        if self._metal_point_depth:return result
        if isinstance(result,float):
            energy,_=self._structural_correction(coordinates_bohr,gradient=False)
            return result+energy
        energy,cohesion_gradient=self._structural_correction(coordinates_bohr,gradient=True)
        if not result.converged:return result
        gradient=result.gradient_hartree_per_bohr.copy()
        properties_only=kwargs.get('properties_only',False) or kwargs.get('nn_properties_only',False)
        if cohesion_gradient is not None and not properties_only:gradient+=cohesion_gradient
        state=result.orbital_state
        if state is not None and (not self._cohesion.is_zero or self.repulsion_factors!=(1.,1.)
                                  or self._pair_repulsion_mixing is not None):
            state=copy(state)  # Share immutable orbital arrays; do not copy large matrices.
            object.__setattr__(state,'total_energy_hartree',state.total_energy_hartree+energy)
            suffix=('.cohesion.'+self._cohesion.content_sha256 if self._monometallic
                else '.metal-structure-v2.'+sha256(json.dumps([self.repulsion_factors,self._cohesion.content_sha256,self._metal_indices.tolist()]).encode()).hexdigest())
            object.__setattr__(state,'model_id',state.model_id+suffix)
            if self._pair_repulsion_mixing is not None:
                rule=self._pair_repulsion_mixing
                extra=sha256(json.dumps([type(rule).__name__,asdict(rule)],sort_keys=True).encode()).hexdigest()
                object.__setattr__(state,'model_id',state.model_id+'.pair-repulsion-mixing.'+extra)
        result=replace(result,energy_hartree=result.energy_hartree+energy,
                       gradient_hartree_per_bohr=gradient,orbital_state=state)
        if properties_only or np.all(self._metal_pair_factors==1):return result
        integrals = self._post_scf_pair_integrals
        h0 = extended_hueckel_hamiltonian_derivatives_sparse(
            integrals, self._orbital_metadata, self.atomic_numbers,
            coordinates_bohr, self._atom_parameters, self._orbital_parameters,
            self._active_coordination)
        rows, cols = integrals.rows, integrals.columns
        atom = np.asarray(self._basis_template.spherical_atom)
        left, right = atom[rows], atom[cols]
        # Symmetric pair storage contributes twice for an off-diagonal entry.
        weight = (np.where(rows == cols, 1., 2.) * result.density[rows, cols]
                  * (self._metal_pair_factors[rows, cols] - 1.))
        correction = np.zeros_like(result.gradient_hartree_per_bohr)
        np.add.at(correction, left, weight[:, None] * h0.left)
        np.add.at(correction, right, weight[:, None] * h0.right)
        cn = np.zeros(len(self.atoms))
        np.add.at(cn, left, weight * h0.coordination_left)
        np.add.at(cn, right, weight * h0.coordination_right)
        correction += coordination_response_gradient_sparse(
            cn, coordinates_bohr, self._coordination_radii)
        return replace(result, gradient_hartree_per_bohr=
                       result.gradient_hartree_per_bohr + correction)

    def _structural_correction(self,coordinates_bohr,*,gradient):
        """Metal cohesion and optional unlike-pair nuclear mixing correction."""
        coordinates_bohr=np.asarray(coordinates_bohr,dtype=float)
        x=coordinates_bohr[self._metal_indices]
        radii=self._coordination_radii[self._metal_indices]
        energy=0.;value=np.zeros_like(coordinates_bohr) if gradient else None
        if not self._cohesion.is_zero:
            if gradient:
                energy,g=self._cohesion.energy_gradient(x,radii);value[self._metal_indices]+=g
            else:energy=self._cohesion.energy(x,radii)
        if self._pair_repulsion_mixing is not None:
            e,g,_=self._pair_repulsion_mixing.correction(self.atomic_numbers,coordinates_bohr,
                self._repulsion_alpha,self._effective_nuclear_charges,
                radii_bohr=self._coordination_radii)
            energy+=e
            if gradient:value+=g
        return energy,value

    @property
    def cohesion(self):
        return self._cohesion

    def ground_state_explicit_pair_hvp(self,state,direction_bohr,**kwargs):
        result=super().ground_state_explicit_pair_hvp(state,direction_bohr,**kwargs)
        index=self._metal_indices;x=state.coordinates_bohr[index];direction=np.asarray(direction_bohr)[index]
        cohesion=np.zeros_like(direction_bohr)
        if not self._cohesion.is_zero:
            cohesion[index]=self._cohesion.hessian_vector(x,direction,self._coordination_radii[index])
        if self._pair_repulsion_mixing is not None:
            _,_,hv=self._pair_repulsion_mixing.correction(self.atomic_numbers,state.coordinates_bohr,
                self._repulsion_alpha,self._effective_nuclear_charges,direction=direction_bohr,
                radii_bohr=self._coordination_radii)
            cohesion+=hv
        return replace(result,coordination_cohesion=result.coordination_cohesion+cohesion)

    def ground_state_hessian_matrix_free(self,state,**kwargs):
        if (not self._cohesion.is_zero or self._pair_repulsion_mixing is not None) and kwargs.get('workers',1)>1:
            raise NotImplementedError('Structural corrections require the serial analytic Hessian worker')
        return super().ground_state_hessian_matrix_free(state,**kwargs)

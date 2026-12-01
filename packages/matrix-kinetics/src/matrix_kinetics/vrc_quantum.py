"""VRC channel projection and dispatch to the existing kinetic owners.

No new scattering solver or kinetic metric is inferred here. The geometry map
comes from LINK/SMITH, the interaction from the existing PES owner, and the
transverse operator from its angular/rovibrational owner in the same measure.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class VRCChannelSurface:
    """Fixed-basis Galerkin projection of an existing interaction potential.

    ``geometry_at(x)`` returns (x, quadrature, atom, Cartesian) in the compiled
    binding's fragment order. Basis columns are orthonormal under the supplied
    positive angular weights; their normalization is checked, never repaired.
    ``transverse_at(x)`` contains the complete transverse kinetic, centrifugal
    and scalar metric terms in that same fixed basis/flat radial measure.
    Radial derivative connections are NOT part of this matrix. When present,
    wrap this surface with the existing CovariantChannelSurface owner.

    Left and right matrices declare physical asymptotic leads, not values
    guessed by clipping the last sampled potential. One quadrature rule and
    basis belong to one instance; independent angular convergence uses another.
    """
    binding: object
    interaction: object
    geometry_at: object
    basis_values: object
    angular_weights: object
    transverse_at: object
    left_matrix_cm: object
    right_matrix_cm: object
    potential_id: str
    energy_zero_id: str
    basis_id: str
    kinetic_convention: str
    maximum_geometry_batch: int = 4096

    def __post_init__(self):
        self.basis_values = np.array(self.basis_values, complex, copy=True)
        self.angular_weights = np.array(self.angular_weights, float, copy=True)
        b, w = self.basis_values, self.angular_weights
        if (b.ndim != 2 or not b.size or w.shape != (len(b),)
                or not np.all(np.isfinite(b)) or not np.all(np.isfinite(w))
                or np.any(w <= 0) or not np.allclose(b.conj().T @ (w[:, None]*b),
                    np.eye(b.shape[1]), rtol=0, atol=1e-9)):
            raise ValueError('finite basis orthonormal in positive angular quadrature required')
        if (not callable(self.geometry_at) or not callable(self.transverse_at)
                or not callable(self.interaction)
                or not callable(getattr(self.binding, 'original_atom_order', None))
                or not getattr(self.binding, 'coordinate_id', '')
                or not all(isinstance(v, str) and v.strip() for v in
                    (self.potential_id, self.energy_zero_id, self.basis_id))
                or self.kinetic_convention != 'flat_measure_complete'
                or isinstance(self.maximum_geometry_batch, bool)
                or not isinstance(self.maximum_geometry_batch, int)
                or self.maximum_geometry_batch < len(b)):
            raise ValueError('existing coordinate/PES owners, identities, complete metric convention and batch budget required')
        declared = getattr(self.interaction, 'potential_id', self.potential_id)
        if declared != self.potential_id:
            raise ValueError('interaction and supplied potential identity disagree')
        for name in ('left_matrix_cm', 'right_matrix_cm'):
            value = np.array(getattr(self, name), complex, copy=True)
            self._matrix_check(value[None], 1)
            value.setflags(write=False)
            setattr(self, name, value)
        b.setflags(write=False); w.setflags(write=False)

    @property
    def coordinate_id(self):
        return self.binding.coordinate_id

    def _matrix_check(self, a, n):
        c = self.basis_values.shape[1]
        if (a.shape != (n, c, c) or not np.all(np.isfinite(a))
                or not np.allclose(a, a.swapaxes(1, 2).conj(), rtol=0, atol=1e-8)):
            raise ValueError('finite Hermitian channel matrices in the declared basis required')

    def evaluate(self, coordinate):
        from matrix_gf.harmonic import CM_PER_HARTREE
        x = np.asarray(coordinate, float)
        if x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError('finite radial coordinate vector required')
        b, w = self.basis_values, self.angular_weights
        count = max(1, self.maximum_geometry_batch // len(w))
        rows = []
        for start in range(0, len(x), count):
            q = x[start:start+count]
            xyz = np.asarray(self.geometry_at(q), float)
            if (xyz.ndim != 4 or xyz.shape[:2] != (len(q), len(w))
                    or xyz.shape[-1] != 3 or not np.all(np.isfinite(xyz))):
                raise ValueError('one finite molecular geometry per radial/angular point required')
            flat = xyz.reshape((-1,) + xyz.shape[2:])
            values = np.asarray(self.interaction(self.binding.original_atom_order(flat)), float)
            if values.shape != (len(flat),) or not np.all(np.isfinite(values)):
                raise ValueError('finite interaction-energy batch in hartree required')
            potential = values.reshape(len(q), len(w))*CM_PER_HARTREE
            projected = np.einsum('ai,ra,a,aj->rij', b.conj(), potential, w, b,
                                  optimize=True)
            transverse = np.asarray(self.transverse_at(q), complex)
            self._matrix_check(transverse, len(q))
            rows.append(projected + transverse)
        return np.concatenate(rows) if rows else np.empty((0, b.shape[1], b.shape[1]), complex)


@dataclass(frozen=True)
class VRCQuantumSector:
    """One disjoint conserved-J/symmetry/electronic sector.

    Statistical weight includes each multiplicity (including 2J+1 if needed)
    once; it is not inferred from an angular sampling weight. Surface can be a
    VRCChannelSurface or the existing covariant wrapper of such a surface.
    """
    sector_id: str
    total_J: float
    statistical_weight: float
    surface: object
    kinetic_coefficient_cm: float | None = None


def run_vrc_quantum_channels(sectors, *, energies_cm, temperatures_K,
        log_reactant_partition, reactant_reference_volume_cm3,
        energy_zero_id, qualification):
    """Qualify, propagate, sum disjoint channels and integrate their flux once.

    The dimensionless reactant partition is for the relative translational
    motion and both fragments in the explicitly declared reference volume.
    Multiplication by that volume converts the existing owner's first-order
    rate to a bimolecular coefficient. Changing V and Q_R by the same factor
    must leave the result invariant. No TS partition or Wigner factor is added.

    Numerical qualification is delegated to qualify_coupled_surface. It covers
    the supplied finite channels, not missing J/symmetry sectors, angular basis
    completeness, an electronic surface or asymptotic boundary conditions.
    """
    from .coupled_workflow import qualify_coupled_surface
    from .advanced_tunneling import rates_from_cumulative_probability
    sectors = tuple(sectors)
    if (not sectors or not isinstance(energy_zero_id, str) or not energy_zero_id.strip()
            or not np.isscalar(reactant_reference_volume_cm3)
            or not np.isfinite(reactant_reference_volume_cm3)
            or reactant_reference_volume_cm3 <= 0):
        raise ValueError('sectors, shared energy origin and positive reference volume required')
    forbidden = {'energies_cm', 'temperatures_K', 'kinetic_coefficient_cm'} & set(qualification)
    if forbidden:
        raise ValueError('energy, temperature and kinetic controls belong to the VRC request/sector')
    names = set(); results = []; cumulative = None; identities = set(); prepared = []
    for sector in sectors:
        if (not isinstance(sector, VRCQuantumSector) or not sector.sector_id
                or sector.sector_id in names or not np.isfinite(sector.total_J)
                or sector.total_J < 0 or 2*sector.total_J != round(2*sector.total_J)
                or not np.isfinite(sector.statistical_weight) or sector.statistical_weight <= 0):
            raise ValueError('distinct sector identities, physical J and positive multiplicities required')
        names.add(sector.sector_id)
        source = getattr(sector.surface, 'potential_surface', sector.surface)
        if not isinstance(source, VRCChannelSurface) or source.energy_zero_id != energy_zero_id:
            raise ValueError('VRC projected surface with matching energy origin required')
        identities.add((source.coordinate_id, source.potential_id))
        if len(identities) != 1:
            raise ValueError('all sectors must share coordinate and potential identities')
        prepared.append((sector, source))
    for sector, source in prepared:
        scattering_surface = sector.surface
        if not hasattr(scattering_surface, 'operator_on_grid'):
            from .covariant_channels import CovariantChannelSurface
            k = sector.kinetic_coefficient_cm
            if k is None or not np.isfinite(k) or k <= 0:
                raise ValueError('explicit positive radial kinetic coefficient in the coordinate units required')
            identity = np.eye(source.basis_values.shape[1])
            scattering_surface = CovariantChannelSurface(source,
                lambda x: np.broadcast_to(k*identity, (len(x),)+identity.shape),
                lambda x: np.zeros((len(x),)+identity.shape), k, k,
                'flat_measure_complete')
        elif sector.kinetic_coefficient_cm is not None:
            raise ValueError('covariant surface already owns its radial kinetic coefficient')
        report = qualify_coupled_surface(scattering_surface, energies_cm=energies_cm,
            temperatures_K=temperatures_K, **qualification)
        n = np.asarray(report['extended_domain_run']['cumulative_reaction_probability'])
        weighted = sector.statistical_weight*n
        cumulative = weighted.copy() if cumulative is None else cumulative + weighted
        results.append(dict(sector_id=sector.sector_id, total_J=sector.total_J,
            statistical_weight=sector.statistical_weight, basis_id=source.basis_id,
            qualification=report))
    thermal = rates_from_cumulative_probability(energies_cm, cumulative,
        temperatures_K=temperatures_K, log_reactant_partition=log_reactant_partition)
    rate = thermal.pop('rates_s1')*reactant_reference_volume_cm3
    logs = thermal.pop('log_rates_s1')
    thermal.update(rates_cm3_molecule_s=rate,
        log_rates_cm3_molecule_s=[None if v is None else v+np.log(reactant_reference_volume_cm3)
                                for v in logs])
    return dict(schema='matrix.vrc.quantum_channels.v1', energy_zero_id=energy_zero_id,
        coordinate_id=next(iter(identities))[0], potential_id=next(iter(identities))[1],
        energies_cm=np.asarray(energies_cm), cumulative_reaction_probability=cumulative,
        sectors=results, thermal=thermal,
        reactant_reference_volume_cm3=float(reactant_reference_volume_cm3),
        numerical_operator_qualified=all(r['qualification']['numerical_operator_qualified'] for r in results),
        molecular_rate_qualified=False, angular_and_J_completeness_qualified=False,
        new_electronic_calls=0, wigner_factor_applied=False)

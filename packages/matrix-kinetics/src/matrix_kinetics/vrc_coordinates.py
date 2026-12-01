"""Automatic VRC surface compilation from frozen ORACLE and SMITH records.

No attachment site, fragment frame, symmetry orbit or primitive is perceived
again here. Pivot vectors are an internal evaluation detail, never user input
in the automatic workflow.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import numpy as np

from .vrc_tst import CanonicalVRC, PivotFacet, RigidFragment
from .vrc_domains import ContactDomainPartition


@dataclass(frozen=True)
class OracleSmithVRCSurfaces:
    fragments: tuple[RigidFragment, RigidFragment]
    fragment_atoms: tuple[tuple[int, ...], tuple[int, ...]]
    surfaces: tuple[tuple[PivotFacet, ...], ...]
    smith_definition: object
    interfragment_esalc_indices: tuple[int, ...]
    coordinate_id: str
    provenance: dict
    refinable_sites: tuple = ()
    symmetry_operations: tuple = ()

    @property
    def domain_partition(self):
        records = self.provenance['attachment_records']
        by_facet = {}
        for record in records:
            by_facet.setdefault(record['facet_index'], record)
        return ContactDomainPartition(
            tuple(by_facet[i]['contact_id'] for i in range(len(by_facet))),
            tuple(by_facet[i].get('channel_id', by_facet[i]['contact_id']) for i in range(len(by_facet))))

    def original_atom_order(self, geometries):
        """Convert the internal A+B quadrature order to the existing ZAFF atom order."""
        order = np.array(self.fragment_atoms[0]+self.fragment_atoms[1])-1
        return np.asarray(geometries)[:, np.argsort(order), :]

    def esalc_values(self, geometries_in_fragment_order):
        """Evaluate the actual retained SMITH combinations, including mixed SALCs."""
        from matrix_smith import evaluate_gic_values_subset
        return np.array([evaluate_gic_values_subset(self.smith_definition,
            self.interfragment_esalc_indices, coordinates_angstrom=xyz)
            for xyz in self.original_atom_order(geometries_in_fragment_order)])

    def domain_scores_cartesian(self, geometries, *, structural_site_positions=None):
        """Fixed, dimensionless contact scores in original Cartesian atom order.

        Atomic endpoints follow the actual geometry. Nonatomic site positions
        must come from their ORACLE/SMITH evaluator, never a guessed centroid.
        Frozen contact scales use 1 Angstrom as their common length unit.
        No trial-surface radius or potential-fit parameter enters the scores.
        """
        xyz = np.asarray(geometries, float)
        natoms = sum(map(len, self.fragment_atoms))
        if (xyz.ndim != 3 or xyz.shape[1:] != (natoms, 3)
                or not np.all(np.isfinite(xyz))):
            raise ValueError('finite original-order geometries required')
        sites = structural_site_positions or {}
        def points(endpoint):
            if endpoint['kind'] == 'ATOM':
                return xyz[:, int(endpoint['identifier'])-1]
            if endpoint['kind'] != 'STRUCTURAL_SITE' or endpoint['identifier'] not in sites:
                raise ValueError('nonatomic endpoint requires its ORACLE/SMITH site positions')
            values = np.asarray(sites[endpoint['identifier']], float)
            if values.shape != (len(xyz), 3) or not np.all(np.isfinite(values)):
                raise ValueError('finite batch positions required for structural sites')
            return values
        by_facet = {}
        for record in self.provenance['attachment_records']:
            by_facet.setdefault(record['facet_index'], record)
        scores = []
        for index in range(len(self.surfaces[0])):
            left, right = by_facet[index]['endpoints']
            scores.append(np.linalg.norm(points(left)-points(right), axis=1)/
                by_facet[index].get('distance_scale', 1.))
        return np.column_stack(scores)

    def domain_owners_cartesian(self, geometries, *, surface_index,
                               structural_site_positions=None, channels=False):
        """Unique labels for fitting, GA/MC/MD and integration; never flux weights."""
        if not 0 <= surface_index < len(self.surfaces):
            raise ValueError('retained surface index required')
        scores = self.domain_scores_cartesian(geometries,
            structural_site_positions=structural_site_positions)
        partition = self.domain_partition
        owners = partition.minimum_scores(scores)
        return np.array(partition.channel_ids)[owners] if channels else owners

    def engine(self, interaction_energy, *, potential_id, rotationally_invariant, **settings):
        def energy_batch(xyz):
            return interaction_energy(self.original_atom_order(xyz))
        if 'domain_partition' in self.provenance:
            settings['domain_partition'] = self.domain_partition
        return CanonicalVRC(*self.fragments, energy_batch,
            potential_id=f'{potential_id}:coordinates:{self.coordinate_id}',
            rotationally_invariant=rotationally_invariant, **settings)

    def fragment_relaxation(self, potential, mode):
        """Bind a differentiated molecular surface to the flux atom order."""
        from .vrc_relaxed import RelaxedFragments, fragment_internal_basis

        inverse = np.argsort(np.array(self.fragment_atoms[0] + self.fragment_atoms[1])-1)
        cartesian_order = (3*np.argsort(inverse)[:, None] + np.arange(3)).ravel()

        def jet(xyz):
            value, gradient, hessian = potential.cartesian_jet(xyz[inverse])
            return value, np.asarray(gradient).ravel()[cartesian_order], hessian[np.ix_(cartesian_order, cartesian_order)]

        def gradient(xyz):
            value, vector = potential.cartesian_energy_gradient(xyz[inverse])
            return value, np.asarray(vector).ravel()[cartesian_order]

        a, b = self.fragments
        return RelaxedFragments(a, b, gradient, jet, potential_id=potential.potential_id,
            basis_a=fragment_internal_basis(a), basis_b=fragment_internal_basis(b), mode=mode)

    def search(self, interaction_energy, temperatures_kelvin, *, potential_id,
               rotationally_invariant, engine_settings=None, pivot_refinement=None,
               refinement_support=None, **quadrature):
        temperatures_kelvin = tuple(temperatures_kelvin)
        engine = self.engine(interaction_energy, potential_id=potential_id,
            rotationally_invariant=rotationally_invariant, **(engine_settings or {}))
        result = engine.variational_search(self.surfaces, temperatures_kelvin, **quadrature)
        result['coordinate_construction'] = self.provenance
        result['coordinate_id'] = self.coordinate_id
        if 'domain_partition' in self.provenance:
            result['domain_partition'] = self.provenance['domain_partition']
            # Every channel uses the globally selected surface and the same
            # independent replicate. Do not sum separately minimized rates.
            channel_values = {c: [] for c in self.domain_partition.channels}
            for t, surface in enumerate(result['selected_indices']):
                indices = result['production_temperature_indices'][surface]
                estimates = result['production'][surface].contact_replicate_rates_cm3_molecule_s
                grouped = self.domain_partition.aggregate(estimates, axis=1)
                for channel, values in grouped.items():
                    channel_values[channel].append(values[:, indices.index(t)])
            result['channel_statistics'] = {c: dict(
                rates_cm3_molecule_s=np.array(v).mean(axis=1).tolist(),
                standard_errors_cm3_molecule_s=(np.array(v).std(axis=1, ddof=1)/np.sqrt(len(v[0]))).tolist(),
                replicate_rates_cm3_molecule_s=np.array(v).T.tolist()) for c, v in channel_values.items()}
        if self.refinable_sites:
            from .vrc_pivots import refine_pivots
            options = pivot_refinement if pivot_refinement is not None else {}
            refinement = refine_pivots(engine, self.surfaces, temperatures_kelvin,
                result, self.domain_partition, self.refinable_sites, seed=quadrature.get('seed', 0),
                support=refinement_support, **options)
            initial_rates = result['rates_cm3_molecule_s']
            channels = self.domain_partition.channels
            result['rates_cm3_molecule_s'] = [row['selected'][0].rates_cm3_molecule_s[0] for row in refinement]
            result['channel_statistics'] = {}
            for channel in channels:
                values = np.column_stack([row['selected'][1][channel][:, 0] for row in refinement])
                result['channel_statistics'][channel] = dict(rates_cm3_molecule_s=values.mean(0).tolist(),
                    standard_errors_cm3_molecule_s=(values.std(0, ddof=1)/np.sqrt(len(values))).tolist(),
                    replicate_rates_cm3_molecule_s=values.tolist())
            result['pivot_refinement'] = dict(initial_grid_rates_cm3_molecule_s=initial_rates, runs=refinement,
                policy='symmetry-coupled site refinement with independent production')
            result['pivot_refinement']['initial_grid_indices'] = result['selected_indices']
            result['pivot_refinement']['initial_grid_production'] = result['production']
            result['selected_indices'] = list(range(len(refinement)))
            result['production'] = {i: row['selected'][0] for i, row in enumerate(refinement)}
            result['production_temperature_indices'] = {i: [i] for i in range(len(refinement))}
            result['converged'] = all(row['search_converged'] and row['selected'][0].converged for row in refinement)
            result['boundary_optima'] = [flag and not row['accepted']
                for flag, row in zip(result['boundary_optima'], refinement, strict=True)]
        return result


def _qualify_relative_esalc_span(definition, indices, groups, masses, xyz):
    """Check the retained ESALC tangent using SMITH's sparse analytic B once.

    Only 3N by 6 tall-skinny matrices are formed. No dense 3N by 3N projector,
    new primitive selection or molecular-symmetry calculation is required.
    """
    from matrix_smith import build_sparse_gic_b_matrix
    root_mass = np.sqrt(masses)[:, None]
    center = np.average(xyz,axis=0,weights=masses)
    external = np.column_stack([np.broadcast_to(axis,xyz.shape).reshape(-1)
        for axis in np.eye(3)] + [np.cross(axis,xyz-center).reshape(-1) for axis in np.eye(3)])
    weight = np.repeat(np.sqrt(masses),3)
    external *= weight[:,None]
    def column_space(matrix):
        norms = np.linalg.norm(matrix,axis=0)
        normalized = matrix[:,norms > 1.e-12]/norms[norms > 1.e-12]
        if not normalized.shape[1]:
            return np.empty((matrix.shape[0],0))
        u,values,_ = np.linalg.svd(normalized,full_matrices=False)
        return u[:,values > values[0]*1.e-9]
    external_space = column_space(external)
    moving = np.array(groups[1])-1
    relative = []
    moving_center = np.average(xyz[moving],axis=0,weights=masses[moving])
    for rotation in (False,True):
        for axis in np.eye(3):
            vector = np.zeros_like(xyz)
            vector[moving] = np.cross(axis,xyz[moving]-moving_center) if rotation else axis
            relative.append((vector*root_mass).reshape(-1))
    relative = np.column_stack(relative)
    relative -= external_space@(external_space.T@relative)
    # Reject cancellation noise before normalizing a symmetry-null column.
    relative[np.abs(relative) < 1.e-12] = 0.
    physical = column_space(relative)
    if not physical.shape[1]:
        raise ValueError('no physical relative-fragment tangent')
    cartesian_tangent = physical/weight[:,None]
    sparse_b = build_sparse_gic_b_matrix(definition,coordinate_indices=tuple(indices))
    projection = np.array([[row.dot_dense(cartesian_tangent[:,j])
        for j in range(physical.shape[1])] for row in sparse_b.rows])
    norms = np.linalg.norm(projection,axis=1)
    nonzero = projection[norms > 1.e-10]/norms[norms > 1.e-10,None]
    values = np.linalg.svd(nonzero,compute_uv=False) if nonzero.size else np.array([])
    rank = int(np.count_nonzero(values > values[0]*1.e-8)) if values.size else 0
    if rank != physical.shape[1]:
        raise ValueError(f'SMITH interfragment ESALC-I span is incomplete: {rank}/{physical.shape[1]}')
    return dict(physical_relative_rank=rank,retained_esalc_count=len(indices),
                method='SMITH sparse analytic B on rigid tangent modulo global motions',
                normalized_singular_values=values.tolist())


def compile_oracle_smith_surfaces(oracle_contract, smith_definition, masses_amu,
                                  radii_angstrom, *, reaction_contacts=None, symmetry_operations=(), coordinate_source=None) -> OracleSmithVRCSurfaces:
    """Compile all ORACLE interfragment attachment contacts in its complete orbits.

    Radii specify a variational search interval, not pivot locations. Atomic
    endpoints and structural-site centers come exclusively from ORACLE. SMITH
    supplies the frozen reference and retained ESALC combinations. The contact
    primitive need not survive rank reduction as a separate ESALC: a mixed
    combination or a complete relative-pose subspace represents the same surface.
    """
    from matrix_chem.oracle_sonic_contract import (
        validate_oracle_sonic_contract, oracle_sonic_contract_to_dict)
    from matrix_chem.geometry_identity import geometry_array_sha256
    from matrix_chem.topology.elements import atomic_symbol
    validate_oracle_sonic_contract(oracle_contract)
    topology = oracle_contract.primary_topology
    if reaction_contacts is not None:
        if (reaction_contacts.schema != 'matrix.oracle.reaction_contacts.v1'
                or reaction_contacts.topology_hash != topology.topology_hash
                or reaction_contacts.reference_geometry_sha256 != oracle_contract.reference_geometry_sha256):
            raise ValueError('reaction contacts must belong to this frozen ORACLE topology and geometry')
        contacts = tuple(sorted(reaction_contacts.contacts, key=lambda c: c.contact_id))
        if not contacts or len({c.contact_id for c in contacts}) != len(contacts):
            raise ValueError('nonempty unique reaction contacts required')
        orbit_channels = {}
        for contact in contacts:
            signature = (contact.channel_id, contact.distance_scale)
            previous = orbit_channels.setdefault(contact.symmetry_orbit_id, signature)
            if previous != signature:
                raise ValueError('channel and normalization must preserve a stored symmetry orbit')
    else:
        contacts = oracle_contract.auxiliary_contacts
    if len(topology.fragments) != 2:
        raise ValueError('VRC compilation currently requires two declared ORACLE fragments')
    xyz = np.asarray(smith_definition.reference_coordinates_angstrom, float)
    masses = np.asarray(masses_amu, float)
    if xyz.shape != (topology.natoms, 3) or masses.shape != (topology.natoms,):
        raise ValueError('SMITH geometry and isotope masses must match ORACLE atom order')
    labels = tuple(atomic_symbol(n) for n in topology.atomic_numbers)
    geometry_hash = geometry_array_sha256(labels, xyz)
    if (oracle_contract.reference_geometry_sha256
            and oracle_contract.reference_geometry_sha256 != geometry_hash):
        raise ValueError('ORACLE sites and SMITH reference have different Cartesian frames/geometries')
    radii = np.asarray(radii_angstrom, float)
    if (radii.ndim != 1 or not radii.size or not np.all(np.isfinite(radii))
            or np.any(radii <= 0) or np.any(np.diff(radii) <= 0)):
        raise ValueError('positive strictly increasing variational radii required')
    groups = tuple(tuple(fragment.atoms) for fragment in topology.fragments)
    membership = {atom: index for index,group in enumerate(groups) for atom in group}
    fragments = tuple(RigidFragment(xyz[np.array(group)-1], masses[np.array(group)-1]) for group in groups)
    centers = [np.average(xyz[np.array(group)-1], axis=0,
                          weights=masses[np.array(group)-1]) for group in groups]
    sites = {site.site_id:site for site in oracle_contract.structural_sites}
    primitive_by_id = {p.identifier:p for p in smith_definition.primitives}
    source_candidates = {p.candidate_id:p for p in oracle_contract.primitive_candidates}
    interfragment_indices = []
    source_rows = []
    for index,gic in enumerate(smith_definition.gics):
        terms = gic.coefficients or ((gic.primitive_id,1.),)
        interfragment = False
        for identifier, coefficient in terms:
            if not np.isfinite(coefficient):
                raise ValueError('nonfinite retained ESALC coefficient')
            p = primitive_by_id[identifier]
            atoms = p.atoms+p.ref_atoms
            if coefficient and len({membership[a] for a in atoms}) > 1:
                interfragment = True
        if interfragment:
            interfragment_indices.append(index)
            source_rows.append(dict(identifier=gic.identifier, irrep=gic.irrep,
                                    coefficients=list(terms)))
    if not interfragment_indices:
        raise ValueError('SMITH must supply retained interfragment ESALC-I coordinates')

    tangent_qualification = _qualify_relative_esalc_span(
        smith_definition, interfragment_indices, groups, masses, xyz)

    def endpoint(record):
        if record.kind == 'ATOM':
            atom = int(record.identifier)
            return membership[atom], xyz[atom-1]
        if record.kind == 'STRUCTURAL_SITE':
            site = sites[record.identifier]
            domains = {membership[a] for a in site.members}
            if len(domains) != 1:
                raise ValueError('attachment site must belong to one rigid fragment')
            return domains.pop(), np.asarray(site.center_angstrom, float)
        raise ValueError(f'unsupported ORACLE attachment endpoint {record.kind}')

    endpoints, records, scales = [], [], []
    for contact in contacts:
        left, point_left = endpoint(contact.endpoint_a)
        right, point_right = endpoint(contact.endpoint_b)
        if left == right:
            if reaction_contacts is not None:
                raise ValueError('reaction contact must join distinct fragments')
            continue
        # Preserve ORACLE orientation and normalize only which fragment is A/B.
        if left == 1:
            point_left, point_right = point_right, point_left
        ids = tuple(contact.primitive_candidate_ids)
        if not ids or any(identifier not in source_candidates for identifier in ids):
            raise ValueError('ORACLE attachment has no frozen primitive provenance')
        pa, pb = point_left-centers[0], point_right-centers[1]
        fragments[0].validate_pivot(pa); fragments[1].validate_pivot(pb)
        # Co-located duplicated records describe a single geometric facet.
        # Distinct symmetry-related sites remain distinct facets, without an
        # extra orbit multiplicity in the final flux.
        duplicate = next((i for i,(a,b) in enumerate(endpoints)
            if np.allclose(pa,a,atol=1.e-12,rtol=0) and np.allclose(pb,b,atol=1.e-12,rtol=0)),None)
        record = dict(contact_id=contact.contact_id, symmetry_orbit_id=contact.symmetry_orbit_id,
            primitive_candidate_ids=list(ids), endpoints=[asdict(contact.endpoint_a),asdict(contact.endpoint_b)],
            provider=contact.provider, provenance=contact.provenance,
            facet_index=len(endpoints) if duplicate is None else duplicate)
        records.append(record)
        if reaction_contacts is not None:
            record['channel_id'] = contact.channel_id
            record['distance_scale'] = contact.distance_scale
            if duplicate is not None and any(r.get('channel_id') != contact.channel_id
                    for r in records[:-1] if r['facet_index'] == duplicate):
                raise ValueError('coincident geometric contacts cannot belong to different channels')
            if duplicate is not None and scales[duplicate] != contact.distance_scale:
                raise ValueError('coincident contacts require one frozen normalization')
        if duplicate is None:
            endpoints.append((tuple(pa),tuple(pb)))
            scales.append(contact.distance_scale if reaction_contacts is not None else 1.)
    if not endpoints:
        raise ValueError('ORACLE must provide interfragment attachment contacts; VRC does not invent sites')
    surfaces = tuple(tuple(PivotFacet(a,b,float(radius*scale))
        for (a,b),scale in zip(endpoints,scales)) for radius in radii)
    identity_payload = dict(oracle=oracle_sonic_contract_to_dict(oracle_contract),
                           smith=asdict(smith_definition),masses=masses.tolist(),geometry_hash=geometry_hash)
    if reaction_contacts is not None:
        identity_payload['reaction_contacts'] = asdict(reaction_contacts)
    identity = sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
    provenance = dict(mode='automatic-oracle-smith-esalc-i', owner_sequence=['ORACLE','SMITH','LINK','KINETICS'],
        fragment_ids=[f.fragment_id for f in topology.fragments],fragment_atoms=groups,
        attachment_records=records,retained_interfragment_esalc=source_rows,
        surface_count=len(surfaces),facets_per_surface=len(endpoints),
        tangent_qualification=tangent_qualification,
        pivot_input='none; derived internally from ORACLE endpoints and COM',
        frame_policy='frozen SMITH reference axes; relative quaternion rotations',
        symmetry_policy='complete ORACLE contact orbits retained; no repeated perception')
    from .vrc_pivots import pivot_sites
    from matrix_oracle.capture_electronic_sites import capture_electronic_sites_from_xyzin
    electronic_sites = capture_electronic_sites_from_xyzin(coordinate_source, topology, xyz)
    provenance['electronic_pivot_seeds'] = [asdict(s) for s in electronic_sites]
    refinable_sites = pivot_sites(records, sites, xyz, fragments, membership,
                                   symmetry_operations, electronic_sites=electronic_sites)
    binding = OracleSmithVRCSurfaces(fragments,groups,surfaces,smith_definition,
                                   tuple(interfragment_indices),identity,provenance,refinable_sites,tuple(symmetry_operations))
    if reaction_contacts is not None:
        provenance['domain_partition'] = binding.domain_partition.to_dict()
        provenance['reaction_contact_provider'] = reaction_contacts.schema
        provenance['domain_partition']['normalization'] = dict(
            family='homothetic contact union', distance_scales=scales,
            fixed_score='distance / (frozen scale times 1 Angstrom)',
            rule='all trial radii are a common positive radius times frozen ORACLE contact scales; ownership is independent of trial radius')
    return binding

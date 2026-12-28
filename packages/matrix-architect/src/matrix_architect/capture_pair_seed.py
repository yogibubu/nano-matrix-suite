"""Geometric seeds for independent polarizable molecular capture fields.

Frozen ORACLE topology, monomer symmetry and electronic directions determine
the sites. None of the seed parameters or site choices uses validation data.
"""
from itertools import product
import numpy as np


CAPTURE_VDW_REFERENCE_SCALE = .85


def scaled_vdw_pair_references(atoms, pairs, *, scale=CAPTURE_VDW_REFERENCE_SCALE):
    """Use the same qualified ORACLE radii and scale as the capture seed."""
    from matrix_chem.topology.elements import atomic_number
    from matrix_oracle.auxiliary_contacts import qualified_vdw_radius
    if not np.isfinite(scale) or scale<=0:raise ValueError('positive finite vdW scale required')
    numbers=[atomic_number(a) for a in atoms]
    if any(z is None for z in numbers):raise ValueError('real declared element required for every radial center')
    radii=[qualified_vdw_radius(z) for z in numbers]
    values=[];provenance=[]
    for i,j in pairs:
        if not 0<=i<len(atoms) or not 0<=j<len(atoms):raise ValueError('valid radial-center indices required')
        value=scale*(radii[i][0]+radii[j][0]);values.append(value)
        provenance.append(dict(pair=[int(i),int(j)],elements=[atoms[i],atoms[j]],scale=float(scale),
            radii_angstrom=[radii[i][0],radii[j][0]],sources=[radii[i][1],radii[j][1]],reference_angstrom=float(value)))
    return np.array(values),provenance


def automatic_pair_seed(atoms, reference, fragment_atoms, topology,
                        electronic_seeds, fragment_charges, *, site_distance=.25,
                        radial_centers='atoms', radial_form='exppe'):
    from matrix_chem.geometry import MolecularGeometry
    from matrix_chem.symmetry import analyze_molecular_symmetry
    from matrix_chem.topology.atomic_synthons import AtomicSynthons
    from matrix_oracle.auxiliary_contacts import qualified_vdw_radius
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_fit import PairFitParameterization

    x = np.asarray(reference, float)
    groups = [np.asarray(g, int) for g in fragment_atoms]
    if sorted(np.concatenate(groups).tolist()) != list(range(len(atoms))):
        raise ValueError('disjoint complete zero-based molecular fragments required')
    if len(groups) != len(fragment_charges) or site_distance <= 0:
        raise ValueError('one charge per fragment and positive site distance required')
    ids = np.empty(len(atoms), int)
    for f, g in enumerate(groups):
        ids[g] = f
    neighbors = [[] for _ in atoms]
    for a, b in topology.bonds:
        neighbors[a-1].append(b-1); neighbors[b-1].append(a-1)
    synthons = AtomicSynthons(topology.atomic_numbers, x, neighbors)
    charges = np.array([synthons.charge(i) for i in range(len(atoms))])
    classes = np.empty(len(atoms), int)
    symmetries = []
    count = 0
    for f, g in enumerate(groups):
        symmetry = analyze_molecular_symmetry(MolecularGeometry(tuple(atoms[i] for i in g), x[g]),
            distance_tolerance=1.e-5, inertia_tolerance=1.e-8, max_rotation_order=12)
        symmetries.append(symmetry)
        for orbit in symmetry.atom_classes:
            members = g[np.array(orbit)-1]
            classes[members] = count; count += 1
            charges[members] = charges[members].mean()
        charges[g] += (fragment_charges[f]-charges[g].sum())/len(g)

    # Close every generated electronic direction under the monomer group.
    # This preserves exact equivalent-site charges even for planar fragments.
    sites = []
    for seed in electronic_seeds:
        origin = int(seed['atom'])-1; f = ids[origin]; g = groups[f]
        local_origin = int(np.flatnonzero(g == origin)[0])
        for direction in seed['directions']:
            v = np.asarray(direction, float); v /= np.linalg.norm(v)
            for operation in symmetries[f].operations:
                a = int(g[operation.permutation[local_origin]-1])
                w = np.asarray(operation.rotation)@v
                if not any(a == b and np.linalg.norm(w-u) < 1.e-6 for b, u in sites):
                    sites.append((a, w))
    recipes, parents = [], []
    for origin, direction in sites:
        members = [int(i) for i in groups[ids[origin]] if i != origin]
        if not members:
            raise ValueError('molecular virtual sites require a frame')
        axis = members[0]; u = x[axis]-x[origin]; u /= np.linalg.norm(u)
        plane = next((i for i in members[1:]
            if np.linalg.norm(np.cross(u, x[i]-x[origin])) > 1.e-6), None)
        if plane is None:
            if abs(abs(direction@u)-1) > 1.e-6:
                raise ValueError('a linear monomer cannot define an axial-gauge-dependent transverse site')
            recipe = dict(kind='axis', origin=origin, axis=axis, sign=float(np.sign(direction@u)))
        else:
            v = x[plane]-x[origin]; v -= (v@u)*u; v /= np.linalg.norm(v)
            recipe = dict(kind='frame', origin=origin, axis=axis, plane=plane,
                components=[float(direction@e) for e in (u, v, np.cross(u, v))])
        recipe['distance_angstrom'] = float(site_distance)
        recipes.append(recipe); parents.append(origin)
    parents = np.asarray(parents, int)
    virtual_charges = []
    for parent in parents:
        virtual_charges.append(charges[parent]/(1+np.count_nonzero(parents == parent)))
    for parent in set(parents.tolist()):
        charges[parent] /= 1+np.count_nonzero(parents == parent)
    all_charges = np.r_[charges, virtual_charges]
    site_ids = np.r_[ids, ids[parents]]
    # Atomic and off-atom charges have separate symmetry-equivalence classes.
    labels = [(0, int(c)) for c in classes]+[(1, int(classes[a])) for a in parents]
    unique = sorted(set(labels)); charge_groups = np.array([unique.index(k) for k in labels])
    # Monomer permutations also provide the distance-feature symmetry group.
    pairs = [(int(a), int(b)) for a in groups[0] for b in groups[1]]
    pair_labels = [(int(classes[a]), int(classes[b])) for a, b in pairs]
    types = sorted(set(pair_labels)); pair_groups = [types.index(t) for t in pair_labels]
    pair_references,_ = scaled_vdw_pair_references(atoms,pairs)
    rm = [np.mean([radius for radius,t in zip(pair_references,pair_groups) if t==k])
          for k in range(len(types))]
    model = ExpPEGaussianModel(tuple(atoms)+tuple(atoms[a] for a in parents), site_ids,
        all_charges, np.full(len(site_ids), .35),
        np.array([[a,b,k] for (a,b),k in zip(pairs,pair_groups)]),
        np.full(len(types), .001), np.array(rm), np.full(len(types),12.),
        hardness_hartree=np.ones(len(site_ids)),
        metadata=dict(seed='ORACLE topology, isolated molecular symmetry and electronic pivots',
            site_distance_angstrom=site_distance, fitted=False,
            post_fit_pivot_policy='PES and charge sites frozen during variational pivot optimization'))
    if radial_form == 'double-exponential':
        record = model.to_dict()
        record.update(radial_form=radial_form, beta=(.5*model.alpha).tolist())
        model = ExpPEGaussianModel.from_dict(record)
    elif radial_form != 'exppe':
        raise ValueError('unknown pair radial form')
    mapped = MappedExpPEGaussianModel(tuple(atoms), tuple(recipes), model)
    if radial_centers == 'atoms-and-electronic-pivots':
        mapped = pair_seed_with_pivot_radial_centers(mapped, charge_groups)
        model = mapped.model
    elif radial_centers != 'atoms':
        raise ValueError('unknown radial-center policy')
    parameterization = PairFitParameterization(model, charge_groups)
    feature_permutations = set()
    for operations in product(*(s.operations for s in symmetries)):
        permutation = np.arange(len(atoms))
        for g, op in zip(groups, operations):
            permutation[g] = g[np.array(op.permutation)-1]
        feature_permutations.add(tuple(pairs.index((int(permutation[a]),int(permutation[b]))) for a,b in pairs))
    return mapped, parameterization, tuple(pairs), tuple(sorted(feature_permutations))


def pair_seed_with_pivot_radial_centers(mapped, charge_groups):
    """Expand atom pairs to complete atom/electronic-pivot pairs, once.

    One shared geometry map transports radial and charge centers. Pair types
    are determined by the parent atom-pair type and the two site equivalence
    classes. Splitting each parent well depth over its children avoids simply
    multiplying the initial radial attraction when sites are added. This is
    an initialization convention, not a constraint on the fitted well depths.
    """
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    model = mapped.model
    if model.radial_site_weights is not None:
        raise ValueError('radial-center expansion requires an atomic-pair seed')
    na = len(mapped.atoms)
    parents = np.r_[np.arange(na), [r['origin'] for r in mapped.recipes]].astype(int)
    classes = np.asarray(charge_groups, int)
    if classes.shape != parents.shape:
        raise ValueError('one equivalence class per atom/electronic site required')
    counts = np.bincount(parents, minlength=na)
    pairs, labels, parameters = [], {}, []
    for a, b, parent_group in model.exppe_pairs:
        for i in np.flatnonzero(parents == a):
            for j in np.flatnonzero(parents == b):
                label = (int(parent_group), int(classes[i]), int(classes[j]))
                values = (model.epsilon_hartree[parent_group]/(counts[a]*counts[b]),
                          model.r_min_angstrom[parent_group], model.alpha[parent_group])
                if label not in labels:
                    labels[label] = len(labels); parameters.append(values)
                elif not np.allclose(parameters[labels[label]], values, atol=1e-14, rtol=0):
                    raise ValueError('site equivalences disagree with parent-pair seeds')
                pairs.append((int(i), int(j), labels[label]))
    parameters = np.asarray(parameters)
    record = model.to_dict()
    record.update(exppe_pairs=pairs, epsilon_hartree=parameters[:, 0].tolist(),
                  r_min_angstrom=parameters[:, 1].tolist(), alpha=parameters[:, 2].tolist(),
                  radial_site_weights=model.site_atom_weights.tolist())
    if model.radial_form == 'double-exponential':
        record['beta'] = [float(model.beta[label[0]]) for label in labels]
    record['metadata'].update(radial_centers='atoms-and-electronic-pivots',
        radial_centers_follow_charge_sites=True, radial_parent_atoms=parents.tolist(),
        radial_group_labels=[list(label) for label in labels],
        radial_initialization='parent well depth divided by product of parent center counts')
    return MappedExpPEGaussianModel(mapped.atoms, mapped.recipes,
                                  ExpPEGaussianModel.from_dict(record))

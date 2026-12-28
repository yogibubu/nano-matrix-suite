"""Construct local and normal directions without removing physical couplings."""

from dataclasses import dataclass

import numpy as np

from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


@dataclass(frozen=True)
class MixedGFReference:
    displacement: np.ndarray
    frequencies_cm: np.ndarray
    force_constants: np.ndarray
    g_matrix: np.ndarray
    reference_force_constants: np.ndarray
    reference_g_matrix: np.ndarray


def build_mixed_gf_reference(force_constants, g_matrix, local_rows):
    """Build isolated directions for the selected curvilinear coordinates.

    Rows of `local_rows` map input coordinates onto the local coordinates.
    Their values are kept independent of all other coordinates. The returned
    displacement maps mixed displacements back to the input chart.
    """
    f = np.asarray(force_constants, dtype=float)
    g = np.asarray(g_matrix, dtype=float)
    local = np.asarray(local_rows, dtype=float)
    n = f.shape[0] if f.ndim == 2 else 0
    if (not n or f.shape != (n, n) or g.shape != f.shape or local.ndim != 2
            or local.shape[1] != n or not all(np.isfinite(x).all() for x in (f, g, local))
            or not np.allclose(f, f.T) or not np.allclose(g, g.T)):
        raise ValueError("F, G and the local rows must be finite, compatible matrices")
    if np.linalg.eigvalsh(g)[0] <= 0:
        raise ValueError("The Wilson metric must be positive definite")
    m = len(local)
    if m:
        _, sing, vh = np.linalg.svd(local, full_matrices=True)
        if len(sing) != m or sing[-1] <= 1e-10 * sing[0]:
            raise ValueError("Local coordinates are linearly dependent")
        chart = np.vstack((local, vh[m:]))
    else:
        chart = np.eye(n)
    inv = np.linalg.inv(chart)
    f_mixed = inv.T @ f @ inv
    g_mixed = chart @ g @ chart.T
    # Restrict the GF solve to the normal complement. Each local direction
    # comes from a separate 1D quadratic reference with F_ii and G_ii.
    transform = np.eye(n)
    if m < n:
        gd, gu = np.linalg.eigh(g_mixed[m:, m:])
        half = (gu * np.sqrt(gd)) @ gu.T
        _, normal = np.linalg.eigh(half @ f_mixed[m:, m:] @ half)
        transform[m:, m:] = half @ normal
    displacement = inv @ transform
    inverse = np.linalg.inv(displacement)
    f_full = displacement.T @ f @ displacement
    g_full = inverse @ g @ inverse.T
    f_ref = np.diag(np.diag(f_full))
    g_ref = np.diag(np.diag(g_full))
    eigenvalues = np.diag(f_ref) * np.diag(g_ref)
    frequencies = HESSIAN_EIGENVALUE_TO_CM * np.sign(eigenvalues) * np.sqrt(abs(eigenvalues))
    return MixedGFReference(displacement, frequencies, f_full, g_full, f_ref, g_ref)


def select_chemical_local_coordinates(definition, *, primitive_rows=None,
                                      explicit_local_indices=None):
    """Select physical local primitives, retaining the normal complement.

    Atom numbers follow GIC's one-based convention. Terminal bonds are
    element-independent. One proper torsion represents each acyclic internal
    bond; ring deformation requires an explicitly declared large-amplitude
    coordinate. One independent inversion represents each inversion center.
    Explicit indices override automatic selection and must be independent.
    No symmetry combinations of distinct primitive coordinates are formed.
    """
    from matrix_chem.topology.discrete_graph import _graph_bridge_edges
    primitives = tuple(definition.primitives)
    pseudo = {tuple(sorted(pair)) for pair in definition.pseudo_bonds}
    bonds = {tuple(sorted(p.atoms)) for p in primitives
             if p.function == 'R' and tuple(sorted(p.atoms)) not in pseudo}
    natoms = max((max(pair) for pair in bonds), default=0)
    degree = {i: 0 for i in range(1, natoms + 1)}
    for a, b in bonds:
        degree[a] += 1; degree[b] += 1
    bridges = {tuple(v + 1 for v in pair) for pair in
               _graph_bridge_edges(natoms, tuple((a-1,b-1) for a,b in sorted(bonds)))}
    candidates = []; seen = set()
    for i, p in enumerate(primitives):
        family = None; key = None
        if p.function == 'R' and tuple(sorted(p.atoms)) in bonds and any(degree[a] == 1 for a in p.atoms):
            family = 'terminal_stretch'; key = (family, tuple(sorted(p.atoms)))
        elif p.function == 'D' and len(p.atoms) == 4:
            bond = tuple(sorted(p.atoms[1:3]))
            if bond in bridges and all(degree[a] > 1 for a in bond):
                family = 'torsion'; key = (family, bond)
        elif p.function in ('U', 'H', 'IMPD') or 'INVERSION' in p.semantic_type.upper() or 'UMBRELLA' in p.semantic_type.upper():
            family = 'inversion'; key = (family, p.atoms[0])
        if family is not None and key not in seen:
            seen.add(key); candidates.append((i, family))
    if explicit_local_indices is not None:
        indices = tuple(int(i) for i in explicit_local_indices)
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(primitives) for i in indices):
            raise ValueError('Explicit local primitive indices must be unique and valid')
        kinds = dict(candidates)
        candidates = [(i, kinds.get(i, 'explicit_local')) for i in indices]
    order = {'terminal_stretch': 0, 'torsion': 1, 'inversion': 2, 'explicit_local': 3}
    if explicit_local_indices is None:
        candidates.sort(key=lambda item: (order[item[1]], item[0]))
    if primitive_rows is not None:
        rows = np.asarray(primitive_rows, float)
        selected = [i for i, _ in candidates]
        if selected and np.linalg.matrix_rank(rows[selected], tol=1e-10) != len(selected):
            raise ValueError('Selected physical local coordinates are dependent; declare independent representatives')
    return dict(schema='matrix.gf.chemical_local_selection.v2',
                indices=[i for i, _ in candidates],
                families=[family for _, family in candidates],
                primitive_ids=[primitives[i].identifier for i, _ in candidates],
                explicit=explicit_local_indices is not None,
                normal_complement='all remaining independent curvilinear directions')


def build_chemical_mixed_gf_reference(force_constants, g_matrix, primitive_rows,
                                      definition, *, explicit_local_indices=None):
    """Apply chemical selection and reuse the existing mixed GF solver."""
    selection = select_chemical_local_coordinates(definition,
        primitive_rows=primitive_rows, explicit_local_indices=explicit_local_indices)
    local = np.asarray(primitive_rows, float)[selection['indices']]
    return build_mixed_gf_reference(force_constants, g_matrix, local), selection


def equivalent_non_xh_stretch_reference(definition, primitive_rows, atom_symbols, *,
                                         atom_permutations, masses_amu=None,
                                         geometry_tolerance_angstrom=1e-6):
    """Use existing SMITH symmetry combinations only for equivalent non-XH bonds.

    Frozen whole-molecule permutations establish equivalence. No force field
    or spectrum enters the choice. General groups reuse SMITH's independent
    symmetric/contrast basis; it need not diagonalize F or G. All residual
    quadratic couplings remain with the mixed GF owner.
    """
    from matrix_smith.models import FrozenGIC
    from matrix_smith.coupled_ring_reduction import _component_symmetry_orbits
    from matrix_smith.symmetrization import _symmetrized_group_gics
    primitives=tuple(definition.primitives);rows=np.asarray(primitive_rows,float)
    symbols=tuple(str(s).strip().upper()for s in atom_symbols)
    xyz=np.asarray(definition.reference_coordinates_angstrom,float);natoms=len(symbols)
    if rows.ndim!=2 or len(rows)!=len(primitives)or xyz.shape!=(natoms,3):raise ValueError('Matching primitive rows and declared molecular geometry required')
    distance=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1);perms=tuple(tuple(map(int,p))for p in atom_permutations)
    mass=None if masses_amu is None else np.asarray(masses_amu,float)
    if mass is not None and mass.shape!=(natoms,):raise ValueError('One isotope mass per atom required')
    for p in perms:
        if sorted(p)!=list(range(1,natoms+1)):raise ValueError('One-based whole-molecule permutations required')
        index=np.array(p)-1
        if any(symbols[i]!=symbols[j]for i,j in enumerate(index))or (mass is not None and not np.allclose(mass[index],mass,rtol=0,atol=1e-8)):
            raise ValueError('Equivalent coordinates must preserve elements and isotopes')
        if np.max(abs(distance[np.ix_(index,index)]-distance))>geometry_tolerance_angstrom:
            raise ValueError('The frozen equivalence does not preserve the molecular geometry')
    selected=[i for i,p in enumerate(primitives)if p.function=='R'and all(symbols[a-1]!='H'for a in p.atoms)]
    matrix=np.eye(len(primitives));groups=[]
    if selected:
        orbits=_component_symmetry_orbits(tuple(frozenset(primitives[i].atoms)for i in selected),perms,natoms)
        for orbit in orbits:
            ids=tuple(selected[k]for k in orbit)
            if len(ids)<2:continue
            source=tuple(FrozenGIC(f'SRC{k}',f'SRC{k}','STRETCH','A',primitives[k].identifier,'NONE',((primitives[k].identifier,1.),))for k in ids)
            combined=_symmetrized_group_gics(('STRETCH','STRETCH','frozen-equivalent-non-XH'),source,
                first_index=1,name_counters={},point_group=definition.point_group)
            lookup={primitives[i].identifier:i for i in ids}
            for target,gic in zip(ids,combined):
                matrix[target]=0.
                for name,value in gic.coefficients:matrix[target,lookup[name]]=value
            groups.append(dict(primitive_indices=list(ids),coefficients=matrix[np.ix_(ids,ids)].tolist()))
    if np.linalg.matrix_rank(matrix)!=len(primitives):raise ValueError('Equivalent-stretch reference must be invertible')
    return dict(rows=matrix@rows,primitive_row_transformation=matrix,
                equivalent_non_xh_groups=groups,xh_stretches_unchanged=True,
                force_field_used_for_combinations=False,quadratic_couplings_discarded=False,
                reference='existing SMITH symmetric and independent contrast combinations')

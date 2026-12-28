"""Chemistry-defined reduced ZAFF catalog and energy/gradient acquisition.

Coordinates remain individual physical bonds/angles. Equivalence ties only
coefficients. No calculated spectrum or experimental value enters the catalog.
The existing IncrementalPotential owns all energies and physical derivatives.
"""
from dataclasses import dataclass
from itertools import combinations, product
from math import prod
import numpy as np
from scipy.linalg import qr
from .incremental import (IncrementalPotential, IncrementalTerm,
                          coordinate_permutation_group, _canonical)

SCHEMA = 'matrix.zaff.reduced_internal.v1'


@dataclass(frozen=True)
class ReducedInternalCatalog:
    coordinates: tuple
    terms: tuple
    permutations: tuple
    equivalence_keys: tuple
    near_pairs: tuple
    geminal_triples: tuple
    coupling_level: str = 'selected_anharmonic'

    def design(self, points, steps):
        """Energy and all native-gradient rows, with dimensionally matched weights."""
        points = np.asarray(points, float)
        steps = np.asarray(steps, float)
        n = len(self.coordinates)
        if (points.ndim != 2 or points.shape[1] != n or steps.shape != (n,)
                or np.any(steps <= 0) or not np.all(np.isfinite(points))):
            raise ValueError('Finite native points and positive physical steps required')
        index = {key: i for i, key in enumerate(self.equivalence_keys)}
        matrix = np.zeros((len(points), n+1, len(index)))
        for p, point in enumerate(points):
            f = [axis.features(x, coupling=True) for axis, x in zip(self.coordinates, point)]
            df = [axis.features(x, derivative=1, coupling=True) for axis, x in zip(self.coordinates, point)]
            for word in self.terms:
                column = index[_canonical(word, self.permutations)]
                matrix[p, 0, column] += prod(f[i][k] for i, k in word)
                for j, _ in word:
                    matrix[p, j+1, column] += steps[j]*prod(
                        (df[i][k] if i == j else f[i][k]) for i, k in word)
        return matrix


def reduced_internal_catalog(coordinates, primitive_kinds, primitive_atoms, *,
                             near_pairs=None, permutation_generators=(),
                             coupling_level='selected_anharmonic'):
    """Diagonal terms, near-pair degrees 2--4 and geminal stretch/stretch/bend cubics.

    Default proximity means shared atoms. Explicit near_pairs freezes another
    chemically chosen neighborhood before field acquisition. Three-index
    terms require two bonds sharing their bend's central atom and endpoints.
    """
    axes = tuple(coordinates)
    if coupling_level not in ('harmonic', 'selected_anharmonic'):
        raise ValueError('Declare harmonic baseline or selected anharmonic refinement')
    kinds = tuple(primitive_kinds)
    atoms = tuple(tuple(map(int, a)) for a in primitive_atoms)
    n = len(axes)
    if (len(kinds) != n or len(atoms) != n or n == 0
            or any(k not in {'bond', 'angle', 'torsion'} for k in kinds)
            or any(len(set(a)) != len(a) or min(a) < 0 for a in atoms)):
        raise ValueError('Compatible distinct primitive atoms and physical kinds required')
    group = coordinate_permutation_group(axes, permutation_generators)
    pairs = tuple(combinations(range(n), 2)) if near_pairs is None else tuple(near_pairs)
    pairs = tuple(sorted({tuple(sorted(map(int, p))) for p in pairs
                          if near_pairs is not None or set(atoms[p[0]]) & set(atoms[p[1]])}))
    if any(len(p) != 2 or p[0] < 0 or p[0] == p[1] or p[1] >= n for p in pairs):
        raise ValueError('Invalid near-coordinate pair')
    triples = []
    for a, b in combinations([i for i, k in enumerate(kinds) if k == 'bond'], 2):
        common = set(atoms[a]) & set(atoms[b])
        if len(common) != 1:
            continue
        center = next(iter(common))
        endpoints = (set(atoms[a]) | set(atoms[b])) - {center}
        for c, kind in enumerate(kinds):
            if kind == 'angle' and len(atoms[c]) == 3 and atoms[c][1] == center and set((atoms[c][0], atoms[c][2])) == endpoints:
                triples.append(tuple(sorted((a, b, c))))
    words = []
    for i, axis in enumerate(axes):
        # All diagonal Fourier harmonics; stationary nonperiodic reference.
        start = 0 if axis.kind == 'periodic' else 1
        words.extend(((i, k),) for k in range(start, axis.feature_count))
    # Every quadratic pair survives, including distant-coordinate couplings.
    words.extend(((a, 0), (b, 0)) for a, b in combinations(range(n), 2))
    for a, b in (pairs if coupling_level == 'selected_anharmonic' else ()):
        words.extend(((a, ka), (b, kb))
            for ka, kb in product(range(axes[a].feature_count), range(axes[b].feature_count))
            if 2 <= axes[a].orders[ka]+axes[b].orders[kb] <= 4)
    if coupling_level == 'selected_anharmonic':
        words.extend(tuple((i, 0) for i in support) for support in triples)
    words = tuple(sorted(set(words)))
    universe = set(words)
    for word in words:
        for p in group:
            if tuple(sorted((p[i], k) for i, k in word)) not in universe:
                raise ValueError('Chemical catalog must contain full equivalence orbits')
    return ReducedInternalCatalog(axes, words, group,
        tuple(sorted({_canonical(w, group) for w in words})), pairs, tuple(triples),coupling_level)


def plan_reduced_acquisition(catalog, steps, *, maximum_points=128, rank_tolerance=1e-10,
                             frozen_terms=(), existing_points=(), mandatory_points=(),
                             observation_mask=None,candidate_points=(),inversion_pairs=False):
    """Rank-complete energy/gradient points; remove every redundant whole point.

    Candidate offsets are frozen at 0, +/-h, +/-2h and +/-h on allowed
    pairs. This determines the specified field, not a global PES. Extended
    DVR-domain acquisition and held-out checks are separate required controls.
    """
    n = len(catalog.coordinates)
    steps = np.asarray(steps, float)
    if steps.shape != (n,) or np.any(steps <= 0) or not np.all(np.isfinite(steps)):
        raise ValueError('Positive finite physical acquisition steps required')
    reference = np.array([c.reference for c in catalog.coordinates])
    offsets = {tuple(np.zeros(n))}
    for i in range(n):
        for amount in (-2., -1., 1., 2.):
            row = np.zeros(n); row[i] = amount; offsets.add(tuple(row))
    for a, b in catalog.near_pairs:
        for sa, sb in product((-1., 1.), repeat=2):
            row = np.zeros(n); row[a], row[b] = sa, sb; offsets.add(tuple(row))
    candidates = np.vstack((reference + np.array(sorted(offsets))*steps,
                            np.asarray(candidate_points,float).reshape(-1,n)))
    if inversion_pairs:candidates=np.vstack((candidates,2*reference-candidates))
    existing=np.asarray(existing_points,float).reshape(-1,n)
    mandatory_extra=np.asarray(mandatory_points,float).reshape(-1,n)
    points=[];point_index={};existing_indices=set();required_indices=set()
    for source,required in ((existing,existing_indices),(mandatory_extra,required_indices),(candidates,set())):
        for q in source:
            key=tuple(np.round(q,12));i=point_index.get(key)
            if i is None:i=len(points);point_index[key]=i;points.append(q.copy())
            required.add(i)
    points=np.asarray(points)
    frozen=frozenset(_canonical(tuple(w),catalog.permutations)for w in frozen_terms)
    if not frozen<=set(catalog.equivalence_keys):raise ValueError('Frozen terms must belong to the declared catalog')
    free=[i for i,w in enumerate(catalog.equivalence_keys)if w not in frozen]
    if not free:raise ValueError('At least one new coupling coefficient is required')
    mask=np.ones((len(points),n+1),bool)if observation_mask is None else np.asarray(observation_mask(points),bool)
    if mask.shape!=(len(points),n+1):raise ValueError('Observation mask must select energy/gradient rows')
    design = catalog.design(points, steps)[:,:,free]*mask[:,:,None]
    flat = design.reshape(-1, design.shape[-1])
    scale = np.linalg.norm(flat, axis=0)
    if np.any(scale == 0):
        raise ValueError('Acquisition leaves a catalog coefficient undetermined')
    normalized = flat/scale
    _, r, pivots = qr(normalized.T, pivoting=True, mode='economic')
    count = len(scale)
    if np.linalg.matrix_rank(r, tol=rank_tolerance) != count:
        raise ValueError('Candidate energies/gradients do not span the reduced field')
    mandatory = (set() if frozen else {j for j, q in enumerate(points) if np.count_nonzero(abs(q-reference)>1e-13)==1})
    mandatory |= existing_indices| required_indices
    if mandatory:
        required=(design[sorted(mandatory)]/scale).reshape(-1,count)
        _,singular,vh=np.linalg.svd(required,full_matrices=True)
        missing=vh[int(np.count_nonzero(singular>rank_tolerance)):].T
        if missing.shape[1]:
            _,_,pivots=qr((normalized@missing).T,pivoting=True,mode='economic')
        selected=sorted(set(int(i)//(n+1)for i in pivots[:missing.shape[1]])|mandatory)
    else:selected = sorted(set(int(i)//(n+1) for i in pivots[:count]))
    if inversion_pairs:
        selected=sorted(set(selected)|{point_index[tuple(np.round(2*reference-points[i],12))]for i in selected})
    diagonal=[k for k,j in enumerate(free)if len(catalog.equivalence_keys[j])==1 and catalog.coordinates[catalog.equivalence_keys[j][0][0]].orders[catalog.equivalence_keys[j][0][1]]<=4]
    for i in reversed(selected.copy()):
        if i not in selected:continue
        if i in existing_indices or i in required_indices:continue
        group={i}
        if inversion_pairs:group.add(point_index[tuple(np.round(2*reference-points[i],12))])
        if group&(existing_indices|required_indices):continue
        trial=[j for j in selected if j not in group]
        if not trial or np.linalg.matrix_rank((design[trial]/scale).reshape(-1,count),tol=rank_tolerance)!=count:
            continue
        rows=[]
        for k,q in enumerate(points[trial]):
            support=np.flatnonzero(abs(q-reference)>1e-12)
            if len(support)==1:rows.extend((k*(n+1),k*(n+1)+1+int(support[0])))
        local=design[trial].reshape(-1,count)[np.ix_(rows,diagonal)]
        local_scale=np.linalg.norm(local,axis=0)
        if not diagonal or (rows and np.all(local_scale>0) and np.linalg.matrix_rank(local/local_scale,tol=rank_tolerance)==len(diagonal)):
            selected=[j for j in selected if j not in group]
    new_count=sum(i not in existing_indices for i in selected)
    if new_count > maximum_points:
        raise ValueError('Rank-complete acquisition exceeds the declared point budget')
    return dict(points=points[selected], steps=steps, parameters=count,
                candidates=len(points), selected_points=len(selected), rank_tolerance=rank_tolerance,
                new_points=new_count,reused_points=len(selected)-new_count,
                observation_mask=mask[selected],frozen_terms=tuple(sorted(frozen)),
                inversion_paired=inversion_pairs,
                policy='whole-point rank irredundant; not a claim of global cardinality optimality')


def fit_reduced_internal(catalog, plan, energies, gradients, *, energy_reference,
                         source_sha256, diagonal_extensions=(),fixed_coefficients=None,
                         incremental_mixed=False):
    """Freeze local diagonals, extend DVR cuts, then fit only mixed residuals.

    Wide-angle gradients never alter local stretching derivatives. Optional
    extended cuts determine only diagonal powers above fourth order, leaving
    the acquired reference derivatives unchanged.
    """
    if len(source_sha256) != 64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise ValueError('Source SHA-256 required')
    points, steps = np.asarray(plan['points']), np.asarray(plan['steps'])
    energies, gradients = np.asarray(energies, float), np.asarray(gradients, float)
    if energies.shape != (len(points),) or gradients.shape != points.shape:
        raise ValueError('Each acquired point needs an energy and full native gradient')
    target = np.column_stack((energies-energy_reference, gradients*steps)).ravel()
    design3 = catalog.design(points, steps)
    design = design3.reshape(len(target), -1)
    if not np.all(np.isfinite(target)):
        raise ValueError('Finite energy/gradient observations required')
    coefficients=np.zeros(len(catalog.equivalence_keys)); reports=[]
    fixed={}if fixed_coefficients is None else dict(fixed_coefficients)
    if not set(fixed)<=set(catalog.equivalence_keys):raise ValueError('Fixed coefficients must belong to the catalog')
    planned_frozen=frozenset(tuple(tuple(pair)for pair in word)for word in plan.get('frozen_terms',()))
    if planned_frozen!=frozenset(fixed):raise ValueError('Fit must preserve every frozen plan coefficient')
    for j,w in enumerate(catalog.equivalence_keys):
        if w in fixed:coefficients[j]=fixed[w]
    reference=np.array([c.reference for c in catalog.coordinates])
    mask=np.asarray(plan.get('observation_mask',np.ones((len(points),len(reference)+1),bool)),bool).ravel()
    def fit_columns(columns, matrix, rhs, label):
        scale=np.linalg.norm(matrix,axis=0)
        if np.any(scale==0):raise ValueError('Acquisition leaves diagonal or coupling undetermined')
        value,_,rank,singular=np.linalg.lstsq(matrix/scale,rhs,rcond=plan['rank_tolerance'])
        if rank!=len(columns):raise ValueError(('Reduced fit is not identifiable',label))
        coefficients[columns]=value/scale
        reports.append(dict(stage=label,rank=int(rank),condition=float(singular[0]/singular[-1])))
    diagonal=[j for j,w in enumerate(catalog.equivalence_keys) if w not in fixed and len(w)==1 and catalog.coordinates[w[0][0]].orders[w[0][1]]<=4]
    rows=[]
    for k,q in enumerate(points):
        support=np.flatnonzero(abs(q-reference)>1e-12)
        if len(support)==1:
            rows.extend((k*(len(reference)+1),k*(len(reference)+1)+1+int(support[0])))
    if diagonal:fit_columns(diagonal,design[np.ix_(rows,diagonal)],(target-design@coefficients)[rows],'frozen one-coordinate derivatives')
    high=[j for j,w in enumerate(catalog.equivalence_keys) if w not in fixed and len(w)==1 and catalog.coordinates[w[0][0]].orders[w[0][1]]>4]
    if high:
        if not diagonal_extensions:raise ValueError('Higher diagonal powers require separately acquired extended cuts')
        extension_points=[];extension_energies=[];extension_gradients=[]
        for cut in diagonal_extensions:
            axis=int(cut['axis'])
            for q,e,g in zip(cut['points'],cut['energies'],cut['gradients']):
                q=np.asarray(q,float)
                if np.any(abs(np.delete(q-reference,axis))>1e-12):raise ValueError('Extended diagonal cut changes another coordinate')
                extension_points.append(q);extension_energies.append(e);extension_gradients.append(g)
        ed=catalog.design(extension_points,steps).reshape(-1,len(coefficients))
        et=np.column_stack((np.asarray(extension_energies)-energy_reference,np.asarray(extension_gradients)*steps)).ravel()
        # Only energies and derivatives along the extended coordinate belong
        # to its diagonal; other gradient components contain mixed couplings.
        erows=[]
        for k,q in enumerate(extension_points):
            axis=int(np.argmax(abs(q-reference)));erows.extend((k*(len(reference)+1),k*(len(reference)+1)+axis+1))
        fit_columns(high,ed[np.ix_(erows,high)],(et-ed@coefficients)[erows],'DVR diagonal extension with fixed local jet')
    mixed=[j for j,w in enumerate(catalog.equivalence_keys) if w not in fixed and len(w)>1]
    if mixed and incremental_mixed:
        # Use the same equilibrated Hermite fit, anchored by support. Axial
        # gradient rows determine i^2 j and i^3 j; sign-complete pair cuts
        # determine geminal cubics. Only the pair quartics remain for the
        # information-rich multidirectional points. Known lower stages never
        # move to absorb omitted higher-support interactions.
        supports=[set(np.flatnonzero(abs(q-reference)>1e-12))for q in points]
        axial=[j for j in mixed if len(catalog.equivalence_keys[j])==2 and
               min(k+1 for i,k in catalog.equivalence_keys[j])==1]
        rows=[a*(len(reference)+1)+k+1 for a,s in enumerate(supports)if len(s)==1
              for k in range(len(reference))if mask[a*(len(reference)+1)+k+1]]
        if axial:fit_columns(axial,design[np.ix_(rows,axial)],(target-design@coefficients)[rows],'anchored axial mixed derivatives')
        triple=[j for j in mixed if len(catalog.equivalence_keys[j])==3]
        anchors={tuple(i for i,k in catalog.equivalence_keys[j][:2])for j in triple}
        rows=[a*(len(reference)+1)+k+1 for a,s in enumerate(supports)if tuple(sorted(s))in anchors
              for k in range(len(reference))if k not in s and mask[a*(len(reference)+1)+k+1]]
        if triple:fit_columns(triple,design[np.ix_(rows,triple)],(target-design@coefficients)[rows],'anchored geminal cubic residual')
        remaining=[j for j in mixed if j not in set(axial+triple)]
        if remaining:fit_columns(remaining,design[mask][:,remaining],(target-design@coefficients)[mask],'pair quartics after frozen lower-support derivatives')
    elif mixed:fit_columns(mixed,design[mask][:,mixed],(target-design@coefficients)[mask],'mixed residual after frozen diagonals')
    lookup=dict(zip(catalog.equivalence_keys,coefficients))
    terms=tuple(IncrementalTerm(w,float(lookup[_canonical(w,catalog.permutations)])) for w in catalog.terms)
    model=IncrementalPotential(catalog.coordinates,energy_reference,terms,permutations=catalog.permutations,
        provenance=dict(schema=SCHEMA,source_sha256=source_sha256,
            diagonal_stretches='one-dimensional VPT2; never variational',
            coupling_level=catalog.coupling_level,
            near_pairs=(catalog.near_pairs if catalog.coupling_level=='selected_anharmonic' else ()),
            geminal_triples=(catalog.geminal_triples if catalog.coupling_level=='selected_anharmonic' else ())))
    residual=design@coefficients-target
    return model,dict(rank=sum(r['rank'] for r in reports),parameters=len(coefficients),points=len(points),
        frozen_parameters=len(fixed),
        scaled_condition=max(r['condition'] for r in reports),stages=reports,
        maximum_weighted_residual=float(np.max(abs(residual))))


def hybrid_coupling_neighborhood(atom_supports, *, bond_atoms, bend_memberships):
    """Conservative local catalog for primitive bonds and normal/LAM blocks.

    A block inherits the primitive atom and angle memberships of its declared
    directions. Thus changing the complementary normal basis never deletes
    a primitive geminal interaction. No frequency or experimental data enter.
    """
    supports=tuple(frozenset(map(int,s)) for s in atom_supports)
    if not supports or any(not s or min(s)<0 for s in supports):
        raise ValueError('nonempty physical atom supports required')
    bonds={int(i):tuple(map(int,a)) for i,a in bond_atoms.items()}
    bends={int(i):tuple(tuple(map(int,a)) for a in angles) for i,angles in bend_memberships.items()}
    if any(not 0<=i<len(supports) or len(a)!=2 or len(set(a))!=2 or not set(a)<=supports[i] for i,a in bonds.items()):
        raise ValueError('local bonds must belong to their physical support')
    if any(not 0<=i<len(supports) or any(len(a)!=3 or len(set(a))!=3 or not set(a)<=supports[i] for a in angles) for i,angles in bends.items()):
        raise ValueError('physical valence-angle memberships required')
    pairs=tuple((i,j)for i,j in combinations(range(len(supports)),2)if supports[i]&supports[j])
    triples=set()
    for a,b in combinations(sorted(bonds),2):
        common=set(bonds[a])&set(bonds[b])
        if len(common)!=1:continue
        center=next(iter(common));ends=(set(bonds[a])|set(bonds[b]))-{center}
        for c,angles in bends.items():
            if c not in (a,b) and any(angle[1]==center and {angle[0],angle[2]}==ends for angle in angles):
                triples.add(tuple(sorted((a,b,c))))
    return dict(near_pairs=pairs,geminal_triples=tuple(sorted(triples)),
        atom_supports=tuple(tuple(sorted(s))for s in supports),
        policy='shared primitive atoms; geminal local bonds and associated bend memberships')

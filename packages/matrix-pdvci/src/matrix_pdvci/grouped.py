"""Shared selected spaces by saved symmetry, target energy window, or state."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .selection import DressedSelectionResult, DressedSelectionSettings, DressedIteration
from .symmetry import block_eigh
from .targeted import target_problem


@dataclass(frozen=True)
class GroupedSelectionSettings:
    """Group target roots of the initial variational problem.

    Windows are disjoint half-open intervals [low, high), in cm-1 relative to
    energy_origin_cm (or the lowest initial variational root). They select
    targets, never perturbative intermediates. Symmetry is always respected.
    """
    grouping: str = "symmetry"  # symmetry, energy, state
    target_energy_interval_cm: tuple[float, float] | None = None
    energy_windows_cm: tuple[tuple[float, float], ...] = ()
    energy_origin_cm: float | None = None
    merge_amplitude: float = 0.25
    neighbor_guard_cm: float = 25.0

    def validate(self):
        if self.grouping not in ("symmetry", "energy", "state"):
            raise ValueError("grouping must be symmetry, energy, or state")
        if not np.isfinite(self.neighbor_guard_cm) or self.neighbor_guard_cm < 0:
            raise ValueError("neighbor guard must be finite and nonnegative")
        if not 0 < self.merge_amplitude < 1:
            raise ValueError("merge amplitude must lie between zero and one")
        if self.energy_origin_cm is not None and not np.isfinite(self.energy_origin_cm):
            raise ValueError("energy origin must be finite")
        intervals = list(self.energy_windows_cm)
        if self.target_energy_interval_cm is not None:
            intervals.append(self.target_energy_interval_cm)
        if any(not np.isfinite(lo) or np.isnan(hi) or hi <= lo for lo, hi in intervals):
            raise ValueError("energy intervals must have increasing bounds")
        ordered = sorted(self.energy_windows_cm)
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("target energy windows must not overlap")
        if self.grouping == "energy" and not self.energy_windows_cm:
            raise ValueError("energy grouping requires explicit windows")
        if self.grouping != "energy" and self.energy_windows_cm:
            raise ValueError("energy windows require energy grouping")


@dataclass(frozen=True)
class SelectedSpace:
    symmetry_character: tuple
    target_ids: tuple[int, ...]
    result: DressedSelectionResult


@dataclass(frozen=True)
class GroupedSelectionResult:
    states: tuple
    spaces: tuple[SelectedSpace, ...]
    target_energies_cm: np.ndarray
    energy_origin_cm: float
    converged: bool
    merges: tuple[tuple[int, ...], ...]
    reported_indices: tuple[int, ...]
    symmetry: object = None

    @property
    def all_guarded_energies_cm(self):
        values = np.empty(len(self.target_energies_cm))
        for space in self.spaces:
            values[list(space.target_ids)] = space.result.energies_cm
        return values

    @property
    def energies_cm(self):
        """Reported energies; neighbor roots are present only as internal guards."""
        return self.all_guarded_energies_cm[list(self.reported_indices)]

    @property
    def approximate_wavefunctions(self):
        vectors = np.empty((len(self.states), len(self.target_energies_cm)),complex)
        for space in self.spaces:
            vectors[:,space.target_ids] = space.result.approximate_wavefunctions
        return vectors[:,self.reported_indices]


def _components(result, dimension):
    """Root-space wave coefficients of orders zero, one, and two."""
    w = result.wave_operator
    c = result.variational_eigenvectors
    z = np.zeros((dimension, c.shape[1]), dtype=complex)
    x = np.zeros_like(z); y = np.zeros_like(z)
    p = np.asarray(w.selected, dtype=int); q = np.asarray(w.external, dtype=int)
    z[p] = c
    x[q] = w.first @ c
    y[q] = w.second @ c
    if w.internal_second is not None:
        y[p] = w.internal_second @ c
    y[p] -= .5 * w.first.conj().T @ (w.first @ c)
    return z, x, y


def _moments(op, left, right):
    z, x, y = left; v, a, b = right
    return (z.conj().T @ (op @ (v+a+b))
            + x.conj().T @ (op @ (v+a)) + y.conj().T @ (op @ v))


def _cross_scores(operators, left, right, details):
    """Cached removal scores for left Q, including all external--external paths.

    Removing a candidate changes chi2 in other Q rows and in unrequested
    selected roots. The partner space is held fixed. No candidate triggers a
    new eigensolve or a complete property transformation.
    """
    n = len(left.states)
    p = np.asarray(left.wave_operator.selected, dtype=int)
    q = np.asarray(left.wave_operator.external, dtype=int)
    if not len(q) or not operators:
        return np.zeros(len(q))
    lc = _components(left, n); rc = _components(right, n)
    x, y, c = details['x'], details['y'], details['c']
    xc = x @ c; yc = y @ c
    ur, uc = details['ur'], details['uc']
    differences = np.zeros((len(q), c.shape[1], rc[0].shape[1]))
    for op in operators:
        moment = _moments(op, lc, rc)
        u = op @ rc[0]; v = op @ rc[1]
        delta = np.einsum('ar,as->ars', xc.conj(), u[q]+v[q])
        delta += np.einsum('ar,as->ars', yc.conj(), u[q])
        # Other external rows affected by the removed intermediate.
        pathways = np.stack([details['vqq'].conj().T @ (u[q]/d[:,None])
                             for d in details['den'].T], axis=1)
        delta += np.einsum('ir,ai,ais->ars', c.conj(), x.conj(), pathways)
        # Second-order paths into unrequested selected eigenstates.
        up = uc.conj().T @ u[p]
        pathways = np.einsum('pa,pi,ps->ais', details['pcq'].conj(),
                            1/details['pcden'], up, optimize=True)
        delta += np.einsum('ir,ai,ais->ars', c.conj(), x.conj(), pathways)
        # Removal also changes the canonical normalization counterterm.
        norm = x @ (ur.conj().T @ u[p])
        delta -= .5*np.einsum('ar,as->ars', xc.conj(), norm)
        differences += 2*np.real(moment.conj()[None,:,:]*delta)-abs(delta)**2
    return np.max(abs(differences), axis=(1,2), initial=0)


def _result(states, selected, external, problem, history, symmetry, residuals):
    values, vectors, wave, *_scores, labels = problem
    approximate = wave.embedding(len(states), exact_normalization=False) @ vectors
    norm, rotation = np.linalg.eigh(approximate.conj().T @ approximate)
    if np.min(norm) <= 0:
        raise ValueError("dependent dressed target roots; enlarge or merge target spaces")
    approximate = approximate @ (rotation @ np.diag(norm**-.5) @ rotation.conj().T)
    return DressedSelectionResult(states, tuple(selected), values, vectors, approximate,
        (wave.first+wave.second) @ vectors, wave, tuple(history), False,
        labels, symmetry, tuple(residuals))


def solve_grouped_selected_vci(hamiltonian, states, initial_states, *,
        settings=DressedSelectionSettings(), grouping=GroupedSelectionSettings(),
        selection_properties=(), symmetry=None, target_root_indices=None):
    """Select independent P spaces, sharing sparse integrals and transition scores.

    Target indices refer to eigenroots of the *initial* P problem. By default
    use its lowest settings.roots levels, or all roots in an explicit target
    interval. Tracking uses maximum overlap with those fixed reference roots.
    Candidate occupation/energy limits are set by product_states separately.
    """
    settings.validate(); grouping.validate()
    states = tuple(states); lookup = {s:i for i,s in enumerate(states)}
    if len(lookup) != len(states) or not states:
        raise ValueError("candidate states must be nonempty and unique")
    if not initial_states or any(s not in lookup for s in initial_states):
        raise ValueError("initial states must belong to the candidate space")
    seeds = np.array(sorted({lookup[s] for s in initial_states}), dtype=int)
    matrix = hamiltonian.sparse_matrix(states)
    from .operators import _validate_hamiltonian
    _validate_hamiltonian(matrix)
    if any(len(op.modes) != len(hamiltonian.modes)
           or any(a is not b for a,b in zip(op.modes,hamiltonian.modes))
           for op in selection_properties):
        raise ValueError("properties and Hamiltonian must share the same modal bases")
    properties = tuple(op.sparse_matrix(states) for op in selection_properties)
    labels = symmetry.labels(states) if symmetry else ((1,),)*len(states)
    residuals = []
    if symmetry:
        if properties and len(symmetry.property_characters) != len(properties):
            raise ValueError("each selection property needs a symmetry character")
        matrix, residual = symmetry.project(matrix, labels); residuals.append(residual)
        projected = []
        for op, char in zip(properties, symmetry.property_characters):
            op, residual = symmetry.project(op, labels, char, property_component=True)
            projected.append(op); residuals.append(residual)
        properties = tuple(projected)
    ep, up, root_labels = block_eigh(matrix[np.ix_(seeds,seeds)], [labels[i] for i in seeds])
    origin = ep[0] if grouping.energy_origin_cm is None else grouping.energy_origin_cm
    if target_root_indices is None:
        if grouping.target_energy_interval_cm is None:
            if settings.roots > len(ep):
                raise ValueError("initial space has fewer roots than requested")
            targets = list(range(settings.roots))
        else:
            lo, hi = grouping.target_energy_interval_cm
            targets = np.flatnonzero((ep-origin >= lo) & (ep-origin < hi)).tolist()
    else:
        targets = list(target_root_indices)
    if not targets or len(set(targets)) != len(targets) or any(
        not isinstance(i, (int,np.integer)) or i < 0 or i >= len(ep) for i in targets
    ):
        raise ValueError("invalid initial target roots")
    if grouping.target_energy_interval_cm is not None:
        lo, hi = grouping.target_energy_interval_cm
        if any(not lo <= ep[i]-origin < hi for i in targets):
            raise ValueError("requested target outside target energy interval")
    reported_count = len(targets)
    automatic_lowest = (target_root_indices is None
                        and grouping.target_energy_interval_cm is None)
    if automatic_lowest and grouping.neighbor_guard_cm:
        edge = ep[targets[-1]]
        for i in range(targets[-1]+1,len(ep)):
            if ep[i]-edge > grouping.neighbor_guard_cm: break
            targets.append(i)
    if grouping.grouping == 'energy':
        for i in targets:
            if sum(lo <= ep[i]-origin < hi for lo,hi in grouping.energy_windows_cm)!=1:
                raise ValueError("every target and guarded neighbor needs an energy window")
    refs = np.zeros((len(states),len(targets)), dtype=complex)
    refs[seeds] = up[:,targets]
    target_labels = tuple(root_labels[i] for i in targets)
    groups = {}
    for t, i in enumerate(targets):
        key = (target_labels[t],)
        if grouping.grouping == 'state':
            key += (t,)
        elif grouping.grouping == 'energy':
            windows = [j for j,(lo,hi) in enumerate(grouping.energy_windows_cm)
                       if lo <= ep[i]-origin < hi]
            if len(windows) != 1:
                raise ValueError("each target must belong to exactly one energy window")
            key += (windows[0],)
        groups.setdefault(key,[]).append(t)
    work = [dict(ids=ids, selected={i for i in seeds if labels[i] == key[0]}, history=[])
            for key,ids in groups.items()]
    merges = []; converged = False
    for iteration in range(settings.maximum_iterations):
        # Merges only decrease the number of spaces, so this loop terminates.
        while True:
            solved = []
            for group in work:
                ids = group['ids']; label = target_labels[ids[0]]
                sector = [i for i,c in enumerate(labels) if c == label]
                protected = []
                while True:
                    selected = np.array(sorted(group['selected']),dtype=int)
                    external = np.array([i for i in sector if i not in group['selected']],dtype=int)
                    _, u, _ = block_eigh(matrix[np.ix_(selected,selected)], [label]*len(selected))
                    _, roots = linear_sum_assignment(-abs(refs[selected][:,ids].conj().T @ u)**2)
                    local = replace(settings, roots=len(ids))
                    problem, unsafe, details = target_problem(matrix, properties, selected,
                        external, labels, local, root_indices=roots, return_details=True)
                    if not len(unsafe):
                        break
                    protected.extend(states[external[i]] for i in unsafe)
                    group['selected'].update(external[i] for i in unsafe)
                result = _result(states, selected, external, problem, group['history'], symmetry, residuals)
                solved.append((result, details, problem, protected))
            pair = None
            for a in range(len(work)):
                for b in range(a):
                    if target_labels[work[a]['ids'][0]] != target_labels[work[b]['ids'][0]]:
                        continue
                    ra, rb = solved[a][0], solved[b][0]
                    # Coincident/mixed roots require a common variational block.
                    overlap = np.max(abs(ra.approximate_wavefunctions.conj().T @ rb.approximate_wavefunctions),initial=0)
                    za = _components(ra,len(states))[0]; zb = _components(rb,len(states))[0]
                    mixing = max(np.max(abs(refs[:,work[b]['ids']].conj().T @ za),initial=0),
                                 np.max(abs(refs[:,work[a]['ids']].conj().T @ zb),initial=0))
                    close = np.min(abs(ra.energies_cm[:,None]-rb.energies_cm[None,:])) < settings.denominator_floor_cm
                    if max(overlap,mixing) > grouping.merge_amplitude or close:
                        pair = (b,a); break
                if pair: break
            if pair is None: break
            b,a = pair
            ids = sorted(work[b]['ids']+work[a]['ids'])
            merges.append(tuple(ids))
            work[b] = dict(ids=ids, selected=work[b]['selected']|work[a]['selected'], history=[])
            work.pop(a)
        promotions = []
        for k, (group, (result, details, problem, protected)) in enumerate(zip(work,solved)):
            es, ws, ps = (np.array(a,copy=True) for a in problem[3:6])
            for j, (partner, *_rest) in enumerate(solved):
                if j != k:
                    ps = np.maximum(ps, _cross_scores(properties,result,partner,details))
            q = result.wave_operator.external
            significant = np.flatnonzero((es>=settings.energy_score_threshold_cm)
                | (ws>=settings.wavefunction_weight_threshold) | (ps>=settings.property_strength_threshold))
            score = np.maximum.reduce((es/max(settings.energy_score_threshold_cm,1e-300),
                ws/max(settings.wavefunction_weight_threshold,1e-300),
                ps/max(settings.property_strength_threshold,1e-300)))
            order = sorted(significant,key=lambda i:(-score[i],states[q[i]]))[:settings.promotion_batch]
            promoted = tuple(states[q[i]] for i in order)
            group['history'].append(DressedIteration(iteration,len(result.variational_indices),len(q),
                result.energies_cm.copy(),float(max(es,default=0)),float(max(ws,default=0)),
                float(max(ps,default=0)),promoted,tuple(protected)))
            promotions.append([q[i] for i in order])
        if not any(promotions):
            converged = True; break
        if iteration+1 < settings.maximum_iterations:
            for group, promote in zip(work,promotions): group['selected'].update(promote)
    spaces = tuple(SelectedSpace(target_labels[group['ids'][0]],tuple(group['ids']),
        replace(solved[k][0], iterations=tuple(group['history']), converged=not promotions[k]))
        for k,group in enumerate(work))
    all_energies = np.empty(len(targets))
    for space in spaces:
        all_energies[list(space.target_ids)] = space.result.energies_cm
    reported = (tuple(int(i) for i in np.argsort(all_energies,kind='stable')[:reported_count])
                if automatic_lowest else tuple(range(reported_count)))
    return GroupedSelectionResult(states,spaces,ep[targets],float(origin),converged,
                                  tuple(merges),reported,symmetry)


def grouped_transition_matrix(property_operator, result, *, character=None):
    """Second-order moments between every pair of independently selected spaces."""
    op = property_operator.sparse_matrix(result.states)
    if result.symmetry:
        if character is None:
            raise ValueError("a transition property requires its symmetry character")
        op,_ = result.symmetry.project(op,result.symmetry.labels(result.states),character,
                                      property_component=True)
    n = len(result.target_energies_cm)
    moments = np.empty((n,n),dtype=complex)
    components = [_components(space.result,len(result.states)) for space in result.spaces]
    for i,left in enumerate(result.spaces):
        for j,right in enumerate(result.spaces):
            moments[np.ix_(left.target_ids,right.target_ids)] = _moments(op,components[i],components[j])
    take = np.ix_(result.reported_indices,result.reported_indices)
    return np.real_if_close(moments[take])

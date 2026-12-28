"""Small-P PDVCI for a chemically reduced native-internal ZAFF field.

Stretch diagonals are one-dimensional VPT2, never quartic CI ladders.
Existing target_problem and canonical property dressing own the many-mode solve.
"""
from itertools import product
import numpy as np
from scipy.sparse import csc_matrix
from .basis import harmonic_mode, ContractedModeBasis
from .effective import second_order_effective_property
from .selection import DressedSelectionSettings
from .targeted import target_problem

CM_PER_HARTREE = 219474.6313705


def perturbative_stretch_mode(f2, f3, f4, kinetic_hartree, *, label,
                              retained=8, active=2, padding=12,
                              kinetic_first_hartree=0.,kinetic_second_hartree=0.):
    """One-mode canonical VPT2, including the saved ordered operators.

    V3 is first perturbative order, V4 second. The transformation is collected
    through second order; V4 squared is excluded. kinetic_hartree is the
    coefficient of p^2 (before the factor 1/2), in physical coordinate units.
    No diagonal anharmonic potential is ever diagonalized.
    """
    if (not np.isfinite([f2, f3, f4, kinetic_hartree,kinetic_first_hartree,kinetic_second_hartree]).all() or f2 <= 0
            or kinetic_hartree <= 0 or retained < 2 or not 1 <= active <= retained or padding < 8):
        raise ValueError('Positive stretch curvature/metric and padded finite levels required')
    omega = np.sqrt(f2*kinetic_hartree)
    length = np.sqrt(kinetic_hartree/omega)
    base = harmonic_mode(omega*CM_PER_HARTREE, label=label,
                         active_size=active, virtual_size=retained+padding,
                         maximum_coordinate_power=6)
    energies = base.energies_cm
    denominator = energies[None, :]-energies[:, None]
    off = ~np.eye(len(energies), dtype=bool)
    v3 = CM_PER_HARTREE*f3*length**3*base.operators['q3']/6
    v4 = CM_PER_HARTREE*f4*length**4*base.operators['q4']/24
    v3 = v3 + .5*CM_PER_HARTREE*kinetic_first_hartree/length*base.operators['p_q_p']
    v4 = v4 + .25*CM_PER_HARTREE*kinetic_second_hartree*base.operators['p_q_q_p']
    s1 = np.zeros_like(v3); s1[off] = v3[off]/denominator[off]
    comm = lambda a, b: a@b-b@a
    b2 = v4+.5*comm(v3, s1)
    s2 = np.zeros_like(v4); s2[off] = b2[off]/denominator[off]
    def transport(o):
        c1 = comm(o, s1)
        return tuple(x[:retained,:retained] for x in (o,c1,comm(o,s2)+.5*comm(c1,s1)))
    operators = {}
    for name, matrix in base.operators.items():
        if name == 'h1d_cm':
            continue
        if name.startswith('q') and name[1:].isdigit():
            factor = length**int(name[1:])
        elif name.startswith('p_q') and name.endswith('_p') and name[3:-2].isdigit():
            factor = length**(int(name[3:-2])-2)
        else:
            tokens = name.split('_')
            factor = length**(tokens.count('q')-tokens.count('p'))
        orders=transport(matrix*factor)
        operators[name]=sum(orders)
        for k,o in enumerate(orders):operators[name+'_order'+str(k)]=o
    operators['identity'] = np.eye(retained)
    diagonal=np.diag(b2)[:retained]
    if np.max(abs(diagonal.imag),initial=0)>1e-10:
        raise ValueError('The one-mode VPT2 energy correction is not real')
    corrected = energies[:retained]+diagonal.real
    operators['h1d_cm'] = np.diag(corrected)
    return ContractedModeBasis(label, 'diagonal-stretch-VPT2', corrected,
        active, retained, base.primitive_dimension, operators,
        dict(f2=float(f2), f3=float(f3), f4=float(f4), kinetic_hartree=float(kinetic_hartree),
             length=float(length), harmonic_cm=float(omega*CM_PER_HARTREE),
             kinetic_first_hartree=float(kinetic_first_hartree),kinetic_second_hartree=float(kinetic_second_hartree),
             diagonal_promotion_permitted=False, operator_order=2,
             treatment='V3 second order; V4 first order; no quartic CI'))


def solve_reduced_residual_control(operator, states, targets, properties=(), *,
        maximum_selected=12, maximum_ratio=.25, maximum_partner_gap_cm=350.,
        minimum_partner_coupling_cm=.1, energy_tolerance_cm=None):
    """Existing target-root dressing with a small chemistry/energy-selected P.

    Harmonic and resonant couplings may mix states. Their one-mode stretching
    Hamiltonians stay diagonal VPT2 throughout. No full-CI fallback exists.
    """
    states = tuple(states); lookup = {s: i for i, s in enumerate(states)}
    if len(lookup) != len(states) or not targets or any(t not in lookup for t in targets):
        raise ValueError('Distinct candidates containing all requested targets required')
    for mode in operator.modes:
        if mode.basis_kind == 'diagonal-stretch-VPT2' and mode.metadata.get('diagonal_promotion_permitted') is not False:
            raise ValueError('Stretch diagonals must stay perturbative')
    # Pure q3/q4 stretching potentials cannot leak back into the CI operator.
    for term in operator.terms:
        if len(term.factors) == 1:
            i, name = term.factors[0]
            if operator.modes[i].basis_kind == 'diagonal-stretch-VPT2' and name in {'q3', 'q4'}:
                raise ValueError('Diagonal stretching anharmonicities cannot be promoted')
    # Reuse the compiled exact projector for genuinely small finite tests;
    # retain the connected sparse path for larger candidate spaces.
    build=lambda o: csc_matrix(o.compiled_matrix(states,workers=2)) if len(states)<=512 else o.sparse_matrix(states)
    matrix = build(operator)
    prop = tuple(build(p) for p in properties)
    selected = {lookup[t] for t in targets}
    diagonal = matrix.diagonal().real
    initial_size = len(selected)
    # Freeze near-resonance admission from this operator, before comparison
    # with any experimental frequencies or intensities.
    for i in tuple(sorted(selected)):
        for j in range(len(states)):
            gap = abs(diagonal[i]-diagonal[j])
            coupling = abs(matrix[i, j])
            if j not in selected and gap <= maximum_partner_gap_cm and coupling >= minimum_partner_coupling_cm and coupling/max(gap, 1e-12) >= maximum_ratio:
                selected.add(j)
    settings = DressedSelectionSettings(roots=initial_size, maximum_iterations=1,
        maximum_external_amplitude=maximum_ratio)
    previous=None; history=[]
    while True:
        if len(selected) > maximum_selected:
            raise ValueError(('Essential resonance block exceeds the frozen small-P budget', [states[i] for i in sorted(selected)]))
        p = np.array(sorted(selected)); q = np.array([i for i in range(len(states)) if i not in selected])
        result, unsafe = target_problem(matrix, prop, p, q, [(1,)]*len(states), settings)
        if len(unsafe):
            selected.update(int(q[k]) for k in unsafe)
            continue
        energies, vectors, wave, escores, wscores, pscores, _ = result
        history.append(dict(selected=len(p),energies_cm=energies.copy(),maximum_energy_score_cm=float(np.max(escores,initial=0))))
        if energy_tolerance_cm is None:
            break
        if not np.isfinite(energy_tolerance_cm) or energy_tolerance_cm<=0:
            raise ValueError('Positive energy convergence target required')
        delta=np.inf if previous is None else float(np.max(abs(energies-previous)))
        significant=np.flatnonzero(escores>=energy_tolerance_cm/10)
        if not len(significant) and delta<=energy_tolerance_cm:
            break
        if not len(significant):
            if previous is None:
                previous=energies.copy()
                continue
            break
        order=sorted(significant,key=lambda j:(-escores[j],states[q[j]]))
        previous=energies.copy()
        selected.update(int(q[j]) for j in order[:2])
    energies, vectors, wave, escores, wscores, pscores, _ = result
    transitions = tuple(vectors.conj().T@second_order_effective_property(o, wave)@vectors for o in prop)
    return dict(energies_cm=energies, transition_matrices=transitions, selected_indices=p,
                candidate_count=len(states), selected_count=len(p), wave_operator=wave,
                selected_vectors=vectors, energy_scores_cm=escores,
                external_weights=wscores, property_scores=pscores,
                diagonal_stretches_variational=False,selection_history=history)


def solve_reduced_pdvci(operator, states, targets, properties=(), *,
        reference=None, reference_states=None, maximum_selected=12,
        energy_tolerance_cm=.05, property_relative_tolerance=.001,
        selection_batch=32, maximum_iterations=40, protected_stretch_modes=()):
    """Connect the reduced field to the EXISTING complete-reference PDVCI.

    The reference is acquired once by algebraic_vp2td_reference,
    mixed_vp2td_reference or product_reference_with_accurate_modes. This
    adapter never prepares a reference, inverts a Liouvillian or sums Q.
    reference_states optionally maps saved product rows to finite-block labels.
    The older numerical residual driver is an explicitly named control only.
    """
    states=tuple(states);lookup={state:i for i,state in enumerate(states)}
    for mode in operator.modes:
        if mode.basis_kind=='diagonal-stretch-VPT2' and mode.metadata.get('diagonal_promotion_permitted') is not False:
            raise ValueError('Stretch diagonals must stay perturbative')
    for term in operator.terms:
        if len(term.factors)==1:
            i,name=term.factors[0]
            if operator.modes[i].basis_kind=='diagonal-stretch-VPT2' and name in {'q3','q4'}:
                raise ValueError('Diagonal stretching anharmonicities cannot be promoted')
    if reference is None:
        raise ValueError('The saved COMPLETE algebraic reference is required; build it once with the existing VP2TD/DVR owner')
    if len(lookup)!=len(states) or not targets or any(t not in lookup for t in targets):
        raise ValueError('Distinct candidates containing all targets required')
    labels=states if reference_states is None else tuple(reference_states)
    if len(labels)!=len(states) or len(set(labels))!=len(labels):
        raise ValueError('One distinct reference label per saved product required')
    if energy_tolerance_cm is None:energy_tolerance_cm=.05
    if not np.isfinite([energy_tolerance_cm,property_relative_tolerance]).all() or min(energy_tolerance_cm,property_relative_tolerance)<=0:
        raise ValueError('Positive finite energy and property tolerances required')
    from .algebraic import PDVCI
    from .algebraic_selection import rank_promotions
    solver=PDVCI(reference,tuple(labels[lookup[t]] for t in targets),max_states=maximum_selected,evaluation='algebraic',
                 protected_stretch_modes=protected_stretch_modes)
    reference=solver.reference
    previous=None;previous_strength=None;stable=0;history=[]
    names=tuple(reference.bare_properties)
    for iteration in range(maximum_iterations):
        result=solver.solve(roots=len(targets),matrix_free=False,targeted=True,guard_roots=4,property_names=())
        origins=result.energies_cm-result.energies_cm[0]
        change=np.inf if previous is None else float(np.max(abs(origins-previous)))
        strength_change=np.inf;moments=()
        if change<energy_tolerance_cm:
            result=solver.solve(roots=len(targets),matrix_free=False,targeted=True,guard_roots=4)
            origins=result.energies_cm-result.energies_cm[0]
            moments=tuple(result.transition_moments(name) for name in names)
            strength=origins*sum(abs(m[0])**2 for m in moments) if moments else np.zeros(len(targets))
            if previous_strength is not None:
                strength_change=float(np.max(abs(strength[1:]-previous_strength[1:])/np.maximum(abs(previous_strength[1:]),1e-12)))
            previous_strength=strength.copy()
        history.append(dict(selected=len(solver.states),energies_cm=result.energies_cm.copy(),maximum_origin_change_cm=change,maximum_property_relative_change=strength_change))
        stable=stable+1 if change<energy_tolerance_cm and (not names or strength_change<property_relative_tolerance) else 0
        if stable>=2:break
        previous=origins.copy()
        partners,_=rank_promotions(reference,solver.states,result.vectors,result.energies_cm,labels,selection_batch,variational_criterion='two_level',property_weight=.1 if names else 0.,moment_relative_floor=property_relative_tolerance)
        if not partners:break
        solver.promote(partners)
    if not moments and names:
        result=solver.solve(roots=len(targets),matrix_free=False,targeted=True,guard_roots=4)
        moments=tuple(result.transition_moments(name) for name in names)
    inverse={label:i for i,label in enumerate(labels)}
    if any(label not in inverse for label in solver.states):raise ValueError('Resonance closure leaves the declared candidate domain')
    return dict(energies_cm=result.energies_cm,transition_matrices=moments,
        selected_indices=np.array([inverse[label] for label in solver.states]),
        candidate_count=len(states),selected_count=len(solver.states),
        selected_vectors=result.vectors,selection_history=history,
        diagonal_stretches_variational=False,converged=stable>=2,
        diagnostics=dict(result.diagnostics),reference_builds=1,
        external_state_sums=0,reference=reference,solver=solver,
        algebraic_result=result)


def graded_product_terms(coefficient, factors, modes, maximum_order):
    """Collect local operator transforms before taking products through an order.

    Quadratic coupling: orders 0--2; cubic: 0--1; quartic: 0 only.
    This prevents a quartic interaction multiplying second-order transformed
    modal operators from accidentally introducing sixth-order contributions.
    DVR factors are unexpanded, with only their order-zero entry present.
    """
    from .operators import ProductTerm
    factors=tuple(factors);result=[]
    for orders in product(range(maximum_order+1),repeat=len(factors)):
        if sum(orders)>maximum_order:continue
        word=[];zero=False
        for (i,name),order in zip(factors,orders):
            key=name+'_order'+str(order)
            if key in modes[i].operators:
                word.append((i,key))
            elif order==0:
                word.append((i,name))
            else:
                zero=True;break
        if not zero:result.append(ProductTerm(coefficient,tuple(word)))
    return tuple(result)


def reduced_potential_terms(model, modes):
    """Sparse native ZAFF-to-PDVCI bridge; never allocate full F3/F4 tensors.

    Only mixed physical Taylor terms declared by the chemical catalog enter.
    Natural-variable nonlinearities do not create extra distant anharmonic
    pairs or three-index quartics. Diagonal potentials belong to the frozen
    one-mode VPT2/DVR references and are omitted exactly once here.
    """
    from math import factorial
    n=len(modes)
    if len(model.coordinates)!=n:
        raise ValueError('One contracted or perturbative mode per native coordinate required')
    near={tuple(p) for p in model.provenance.get('near_pairs',())}
    supports=sorted({tuple(i for i,_ in t.factors) for t in model.terms if len(t.factors)>1})
    terms=[]
    for support in supports:
        if len(support)==2:
            patterns=[(1,1)]
            if support in near:patterns += [(1,2),(2,1),(1,3),(2,2),(3,1)]
        elif len(support)==3:
            patterns=[(1,1,1)]
        else:
            raise ValueError('Reduced native couplings have at most three coordinates')
        for pattern in patterns:
            orders=[0]*n
            for i,power in zip(support,pattern):orders[i]=power
            coefficient=model.derivative(model.reference,orders)*CM_PER_HARTREE
            for power in pattern:coefficient/=factorial(power)
            factors=tuple((i,'q'+str(power)) for i,power in zip(support,pattern))
            if coefficient!=0:
                terms.extend(graded_product_terms(coefficient,factors,modes,4-sum(pattern)))
    return tuple(terms)

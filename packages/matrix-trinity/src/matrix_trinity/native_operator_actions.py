"""Factored occupation-masked VP2 properties sharing scalar wave actions.

Uses the same scalar Hamiltonian contractions as NativeResonantProperty, not
its pairwise property evaluator. No property-pair table or dense generator is
built. The supplied augmented basis must cover external intermediate states;
its convergence remains a separate physical qualification.
"""
from threading import RLock
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from .native_resonant_property import (
    NativeResonantProperty, _hash, _same_ints, _field_value_hashed, _bare, _orders,
)
from .quantum_dynamics import _action_operator, sum_dynamics_operators, _positive_integer


@njit(cache=True)
def _basis_codes(basis, weights):
    return np.array([_hash(row, weights) for row in basis], dtype=np.uint64)


@njit(cache=True)
def _target_index(target, code, basis, codes, order):
    first = np.searchsorted(codes, code)
    while first < len(codes) and codes[first] == code:
        row = order[first]
        if _same_ints(target, basis[row]):
            return row
        first += 1
    return -1


@njit(nogil=True)
def _scalar_action(kind, x, basis, codes, order, shifts, shift_codes, data, memo,
                   maximum_work, output_rows):
    out = np.zeros(x.shape, np.complex128)
    counter = np.zeros(1, np.int64)
    selected = np.flatnonzero(output_rows)
    direct = len(shifts) == 0 or len(selected) < len(shifts)
    for source in range(len(basis)):
        if not np.any(x[source] != 0):
            continue
        n = basis[source]; n_code = _hash(n, data.weights)
        if direct:
            for final in selected:
                shift = basis[final]-n
                shift_code = np.uint64(_hash(basis[final],data.weights)-n_code)
                value = _field_value_hashed(kind,n,shift,data,counter,maximum_work,memo,n_code,shift_code)
                if value != 0:
                    for column in range(x.shape[1]):
                        out[final,column] += value*x[source,column]
            continue
        for k in range(len(shifts)):
            shift = shifts[k]; target = n+shift
            if np.any(target < 0):
                continue
            target_code = np.uint64(n_code+shift_codes[k])
            final = _target_index(target, target_code, basis, codes, order)
            if final < 0 or not output_rows[final]:
                continue
            value = _field_value_hashed(kind, n, shift, data, counter, maximum_work,
                                       memo, n_code, shift_codes[k])
            if value != 0:
                for column in range(x.shape[1]):
                    out[final, column] += value*x[source, column]
    return out, counter[0]


@njit(nogil=True)
def _primitive_action(kind, x, basis, codes, order, data, output_rows):
    out = np.zeros((len(basis), data.coefficients.shape[1], x.shape[1]), np.complex128)
    if kind > 2 and not data.include_electrical:
        return out
    for source in range(len(basis)):
        if not np.any(x[source] != 0):
            continue
        n = basis[source]; n_code = _hash(n, data.weights)
        for group in range(data.offsets[kind], data.offsets[kind+1]):
            target = n+data.shifts[group]
            if np.any(target < 0):
                continue
            code = np.uint64(n_code+data.hashes[group])
            final = _target_index(target, code, basis, codes, order)
            if final < 0 or not output_rows[final]:
                continue
            values = _bare(group, n, data)
            for component in range(len(values)):
                for column in range(x.shape[1]):
                    out[final, component, column] += values[component]*x[source, column]
    return out


@njit(cache=True)
def _predecessors(rows, shifts, basis, codes, order, weights):
    result = np.zeros(len(basis),np.bool_)
    for row in rows:
        for shift in shifts:
            target = basis[row]-shift
            if np.any(target < 0):
                continue
            index = _target_index(target,_hash(target,weights),basis,codes,order)
            if index >= 0:
                result[index] = True
    return result


def native_wave_dynamics_properties(provider, augmented_basis, *, coordinate_id,
                                    retained_rows=None, mode_components=None,
                                    query_strategy='auto',
                                    maximum_shift_products=4000000, maximum_shifts=200000,
                                    maximum_action_visits=100000000,
                                    maximum_workspace_bytes=512*1024**2):
    """Apply all native normalized orders together, retaining exact masks.

    Scalar W1/W2/N actions use complete cubic/quartic shift supports. Resource
    guards reject oversized expansions instead of dropping weak terms. The
    model owner must compare larger augmented bases. For a factory provider's
    pole-first cold remainder, supply exact Hamiltonian mode components.
    Only those cold controls may invoke selected pair contractions (O(modes));
    no full transition column is acquired.
    """
    if not isinstance(provider, NativeResonantProperty):
        raise TypeError('NativeResonantProperty required')
    if not isinstance(coordinate_id, str) or not coordinate_id.strip():
        raise ValueError('Explicit coordinate identity required')
    if query_strategy not in ('auto','targets','shifts'):
        raise ValueError('Unknown scalar wave query strategy')
    for value, name in ((maximum_shift_products,'maximum_shift_products'),
                        (maximum_shifts,'maximum_shifts'),
                        (maximum_action_visits,'maximum_action_visits'),
                        (maximum_workspace_bytes,'maximum_workspace_bytes')):
        _positive_integer(value,name)
    data = provider.data; basis = np.asarray(augmented_basis)
    if (basis.ndim != 2 or basis.shape[1] != len(data.omega) or not len(basis)
            or basis.dtype.kind not in 'iu' or np.any(basis < 0)
            or np.max(basis) > np.iinfo(np.int64).max//4
            or len(np.unique(basis,axis=0)) != len(basis)):
        raise ValueError('Unique nonnegative augmented occupations required')
    basis = basis.astype(np.int64,copy=True); size = len(basis)
    if basis.nbytes*4 > maximum_workspace_bytes:
        raise MemoryError('Augmented basis exceeds preparation workspace budget')
    codes = _basis_codes(basis,data.weights); order = np.argsort(codes,kind='stable')
    codes = codes[order]
    cubic = data.shifts[data.offsets[0]:data.offsets[1]].astype(np.int64)
    quartic = data.shifts[data.offsets[1]:data.offsets[2]].astype(np.int64)
    if retained_rows is None:
        kept = np.arange(size)
    else:
        kept = np.asarray(retained_rows)
        if (kept.ndim != 1 or kept.dtype.kind not in 'iu' or not len(kept)
                or np.any(kept < 0) or np.any(kept >= size) or len(np.unique(kept)) != len(kept)):
            raise ValueError('Unique retained rows inside the augmented basis required')
        kept = kept.astype(np.int64,copy=True)
    components = provider.components
    kept_mask = np.zeros(size,bool); kept_mask[kept] = True
    all_rows = np.ones(size,bool)
    def preceding(rows,shifts):
        if len(rows)*len(shifts) > maximum_action_visits:
            raise MemoryError('Operator support preparation exceeds visit budget')
        return _predecessors(rows,shifts,basis,codes,order,data.weights)
    linear_shifts = data.shifts[data.offsets[2]:data.offsets[3]].astype(np.int64)
    quadratic_shifts = data.shifts[data.offsets[3]:data.offsets[4]].astype(np.int64)
    pre0 = preceding(kept,linear_shifts)
    pre1 = preceding(kept,quadratic_shifts)
    pre_wave = preceding(kept,cubic)
    first_targets = pre0 | pre1 | preceding(np.flatnonzero(pre_wave),linear_shifts)
    direct_second = query_strategy == 'targets' or (query_strategy == 'auto' and
        max(len(kept),int(pre0.sum())) <= max(16,4*len(cubic)+len(quartic)))
    if direct_second:
        second = np.empty((0,basis.shape[1]),np.int64)
        second_codes = np.empty(0,np.uint64)
    else:
        if len(cubic)**2 > maximum_shift_products:
            raise MemoryError('Scalar wave shift-product budget exceeded; no terms discarded')
        support = {tuple(s) for s in quartic}; support.add((0,)*basis.shape[1])
        maximum_shifts = min(maximum_shifts, maximum_workspace_bytes//(128+32*basis.shape[1]))
        if len(support) > maximum_shifts:
            raise MemoryError('Quartic shift support exceeds budget; no terms discarded')
        for a in cubic:
            support.update(tuple(a+b) for b in cubic)
            if len(support) > maximum_shifts:
                raise MemoryError('Scalar wave shift support exceeds budget; no terms discarded')
        second = np.asarray(sorted(support),dtype=np.int64).reshape(-1,basis.shape[1])
        second_codes = _basis_codes(second,data.weights)
    cubic_codes = _basis_codes(cubic,data.weights)
    diagnostics = dict(pairwise_property_calls=0,cold_control_pairs=0,scalar_field_work=0,
        scalar_action_calls=0,primitive_action_calls=0,packet_evaluations=0,
        cubic_shifts=len(cubic),second_order_shifts=len(second),
        second_order_query_mode='target-rows' if direct_second else 'shift-support',augmented_states=size,
        retained_states=len(kept),external_support_convergence_required=True,
        native_masks_and_wave_guard_retained=True,coordinate_id=coordinate_id)
    correction = None
    if provider._cold_correction is not None:
        labels = np.asarray(mode_components)
        if labels.shape != (basis.shape[1],) or labels.dtype.kind not in 'iu':
            raise ValueError('Exact Hamiltonian mode components required for the cold remainder')
        units = np.eye(basis.shape[1],dtype=np.int64); ground = np.zeros_like(units)
        raw, calls = _orders(ground,units,data,provider.maximum_work,provider._field_cache())
        corrected = raw.copy(); previous_work = provider.last_work
        provider.last_work = calls.copy()
        try:provider._cold_correction(ground,units,corrected)
        finally:provider.last_work = previous_work
        delta = corrected[:,2]-raw[:,2]
        diagnostics['cold_control_pairs'] = len(units)
        lookup = {tuple(s):i for i,s in enumerate(basis)}; rows=[]; cols=[]; values=[]
        for i,n in enumerate(basis):
            for mode in range(len(labels)):
                if np.any(n[labels == labels[mode]]):
                    continue
                target = n.copy(); target[mode] += 1; j = lookup.get(tuple(target))
                if j is not None:
                    rows.extend((j,i)); cols.extend((i,j));values.extend((delta[mode],delta[mode].conjugate()))
        correction = tuple(csr_matrix((np.array(values)[:,k] if values else [],(rows,cols)),
                                      shape=(size,size)) for k in range(components))
    lock = RLock(); cached_input = None; cached_orders = None
    packet_bytes_per_source = 16*size*(24*components+16)
    batch_capacity = max(0,(maximum_workspace_bytes-basis.nbytes-second.nbytes)//packet_bytes_per_source)
    def action(x, component, perturbative_order):
        nonlocal cached_input,cached_orders
        x = np.asarray(x,dtype=complex).reshape(len(kept),-1)
        if not np.all(np.isfinite(x)):
            raise ValueError('Finite property packets required')
        with lock:
            if provider.data is not data:
                raise ValueError('Native field partition changed after action preparation')
            if cached_input is not None and cached_input.shape == x.shape and np.array_equal(cached_input,x):
                return cached_orders[:,perturbative_order,component,:]
            required = 16*size*x.shape[1]*(24*components+16)+basis.nbytes+second.nbytes
            if required > maximum_workspace_bytes:
                raise MemoryError('Factored native packet exceeds workspace budget')
            full = np.zeros((size,x.shape[1]),complex); full[kept] = x
            def field(kind, packet, targets=kept_mask):
                flat = packet.reshape(size,-1)
                shifts, shift_codes = (cubic,cubic_codes) if kind in (5,7) else (second,second_codes)
                visits = int(targets.sum()) if not len(shifts) else min(len(shifts),int(targets.sum()))
                if np.count_nonzero(np.any(flat != 0,axis=1))*visits > maximum_action_visits:
                    raise MemoryError('Scalar wave action exceeds visit budget; no terms discarded')
                value,work = _scalar_action(kind,flat,basis,codes,order,shifts,shift_codes,
                    data,provider._field_cache(),provider.maximum_work,targets)
                diagnostics['scalar_action_calls'] += 1;diagnostics['scalar_field_work'] += int(work)
                return value.reshape(packet.shape)
            def bare(kind, packet, targets=kept_mask):
                if np.count_nonzero(np.any(packet != 0,axis=1))*(data.offsets[kind+1]-data.offsets[kind]) > maximum_action_visits:
                    raise MemoryError('Primitive property action exceeds visit budget')
                diagnostics['primitive_action_calls'] += 1
                return _primitive_action(kind,packet,basis,codes,order,data,targets)
            wx=field(5,full,first_targets); w2x=field(10,full,pre0); nx=field(12,full,pre0)
            p0=bare(2,full,all_rows);p1=bare(3,full,all_rows);p2=bare(4,full)
            p0w=bare(2,wx,pre_wave | kept_mask)
            first=p1+field(7,p0)+p0w
            second_order=(p2+field(7,p1)+bare(3,wx)+field(11,p0)+bare(2,w2x)
                          +field(7,p0w)-.5*(field(12,p0)+bare(2,nx)))
            if correction is not None:
                for k,op in enumerate(correction):second_order[:,k,:] += op@full
            cached_input=x.copy()
            cached_orders=np.stack((p0[kept],first[kept],second_order[kept]),axis=1)
            cached_orders.setflags(write=False);diagnostics['packet_evaluations'] += 1
            return cached_orders[:,perturbative_order,component,:]
    orders=[]; properties=[]
    for component in range(components):
        group=[]
        for rank in range(3):
            def apply(x,k=component,r=rank):return action(x,k,r)
            op=_action_operator((len(kept),len(kept)),apply,apply);op.coordinate_id=coordinate_id
            group.append(op)
        orders.append(tuple(group));summed=sum_dynamics_operators(group);summed.coordinate_id=coordinate_id
        summed.emission_batch_capacity = batch_capacity
        properties.append(summed)
    return dict(orders=tuple(orders),properties=tuple(properties),diagnostics=diagnostics)

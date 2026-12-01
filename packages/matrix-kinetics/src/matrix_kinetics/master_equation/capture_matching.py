"""Collision-free statistical matching of an entrance and inner exits.

This is the exact single-complex, energy/J-conserving branching limit. It
assumes statistical mixing within each supplied state sector, and contains
neither collisional transfer nor a claim of exact dynamical recrossing.
"""
from dataclasses import replace
import numpy as np
from .molecular_inputs import MicrocanonicalFlux,ResolvedMicrocanonicalFlux


def audit_native_molecular_handoff(before, after, *, partition_reference=None):
    """Require unchanged native molecular physics during entrance assembly.

    Only entrance CRPs, execution settings and added provenance may change.
    A declared native partition may replace the old normalization, at exact
    temperatures and the same origin. Barrier and channel-source records
    remain part of the protected molecular data.
    """
    import hashlib
    import json
    from copy import deepcopy

    def protected(request):
        value=deepcopy(request)
        value.pop('execution',None)
        provenance=value.pop('provenance',{})
        value['native_reference_records']={k:provenance[k] for k in
            ('barrier_reference','native_channel_reference') if k in provenance}
        value['capture'].pop('crp',None)
        value['capture'].pop('reactant_log_partition_per_cm3',None)
        return json.dumps(value,sort_keys=True,allow_nan=False,
            default=lambda v:np.asarray(v).tolist(),separators=(',',':')).encode()

    left,right=protected(before),protected(after)
    if left!=right:
        raise ValueError('native molecular counts, energy origins or reference records changed')
    reference=before if partition_reference is None else partition_reference
    if (reference.get('energy_reference')!=after.get('energy_reference')
            or reference['capture'].get('partition_energy_reference')!=after['capture'].get('partition_energy_reference')):
        raise ValueError('native reactant partition energy origin changed')
    source_t=np.asarray(reference['temperatures_K'],float)
    source_q=np.asarray(reference['capture']['reactant_log_partition_per_cm3'],float)
    target_t=np.asarray(after['temperatures_K'],float)
    actual=np.asarray(after['capture']['reactant_log_partition_per_cm3'],float)
    if (source_t.ndim!=1 or source_q.shape!=source_t.shape or not len(source_t)
            or target_t.ndim!=1 or actual.shape!=target_t.shape or not len(target_t)
            or np.any(source_t<=0) or np.any(target_t<=0)
            or len(np.unique(source_t))!=len(source_t)
            or not all(np.all(np.isfinite(v)) for v in (source_t,source_q,target_t,actual))):
        raise ValueError('finite native partition at unique positive temperatures required')
    expected=[]
    for temperature in target_t:
        found=np.flatnonzero(source_t==temperature)
        if len(found)!=1:
            raise ValueError('native partition requires exact temperatures')
        expected.append(source_q[found[0]])
    if not np.array_equal(actual,np.asarray(expected)):
        raise ValueError('native reactant partition changed')
    return dict(owner=__name__+'.audit_native_molecular_handoff',
        molecular_sha256=hashlib.sha256(left).hexdigest(),
        partition_sha256=hashlib.sha256(np.asarray(actual,dtype='<f8').tobytes()).hexdigest(),
        energy_reference=after.get('energy_reference'),
        native_counts_and_references_unchanged=True,partition_exact=True)


def inherit_reactant_partition(request, reference, *, provenance):
    """Reuse a native reactant measure at exact common-reference temperatures.

    A new entrance flux does not authorize replacing its molecular
    normalization by a factorized approximation. No interpolation, origin
    shift, or modification of the supplied microscopic counts occurs here.
    """
    from copy import deepcopy
    if (not provenance or request.get('energy_reference')!=reference.get('energy_reference')
            or not request.get('energy_reference')
            or request['capture'].get('partition_energy_reference')!=request['energy_reference']
            or reference['capture'].get('partition_energy_reference')!=reference['energy_reference']):
        raise ValueError('identical explicit reactant partition energy origins required')
    t=np.asarray(reference['temperatures_K'],float)
    q=np.asarray(reference['capture']['reactant_log_partition_per_cm3'],float)
    wanted=np.asarray(request['temperatures_K'],float)
    if (t.ndim!=1 or q.shape!=t.shape or wanted.ndim!=1 or not len(t) or not len(wanted)
            or len(np.unique(t))!=len(t) or len(np.unique(wanted))!=len(wanted)
            or np.any(t<=0) or np.any(wanted<=0)
            or not all(np.all(np.isfinite(v)) for v in (t,q,wanted))):
        raise ValueError('unique finite temperatures and native reactant partitions required')
    indices=[]
    for value in wanted:
        found=np.flatnonzero(t==value)
        if len(found)!=1:raise ValueError('native partition requires exact temperatures; no interpolation')
        indices.append(int(found[0]))
    result=deepcopy(request)
    result['capture']['reactant_log_partition_per_cm3']=q[indices].tolist()
    result.setdefault('provenance',{})['native_reactant_partition']=dict(provenance,
        owner=__name__+'.inherit_reactant_partition',temperature_selection='exact',microscopic_counts_unchanged=True)
    result['provenance']['native_handoff_audit']=audit_native_molecular_handoff(
        request,result,partition_reference=reference)
    return result


def match_statistical_capture(capture, products):
    """Reuse one entrance count for both association and reverse escape.

    At each E,J, N_effective,p = N_capture N_p / (N_capture + sum_p N_p).
    A complex DOS cancels exactly. No additional magnetic degeneracy, thermal
    averaging, grid interpolation or energy-reference shift occurs here.
    """
    if not isinstance(capture,(MicrocanonicalFlux,ResolvedMicrocanonicalFlux)) or not products:
        raise ValueError('an explicit entrance flux and named product exits required')
    for name,flux in products.items():
        if (not isinstance(name,str) or not name or type(flux) is not type(capture)
                or flux.reference!=capture.reference
                or set(flux.included_sectors)!=set(capture.included_sectors)
                or not np.array_equal(flux.energy_cm,capture.energy_cm)
                or (isinstance(capture,ResolvedMicrocanonicalFlux)
                    and not np.array_equal(flux.j,capture.j))):
            raise ValueError('all counts require identical energy/J axes, origins and statistical sectors')
    arrays=[capture.crp,*[v.crp for v in products.values()]]
    peak=np.maximum.reduce(arrays)
    normalized=[np.divide(v,peak,out=np.zeros_like(peak),where=peak>0)for v in arrays]
    total=sum(normalized)
    scale=np.divide(normalized[0],total,out=np.zeros_like(total),where=total>0)
    outputs={name:replace(flux,crp=scale*flux.crp,provenance=dict(flux.provenance,
        owner=__name__+'.match_statistical_capture',
        entrance_provenance=capture.provenance,
        scope='statistical single-complex collision-free matching at fixed E,J'))
        for name,flux in products.items()}
    returned=scale*capture.crp
    closure=returned+sum(v.crp for v in outputs.values())-capture.crp
    return outputs,dict(maximum_absolute_flux_closure=float(np.max(abs(closure),initial=0.)),
        maximum_relative_flux_closure=float(np.max(np.divide(abs(closure),capture.crp,
            out=np.zeros_like(closure),where=capture.crp>0),initial=0.)),
        return_crp=returned,association_and_return_share_one_flux=True,
        complex_density_cancelled=True,collision_transfer_included=False)


def replace_resolved_entrance(request, energy_cm, j, counts, internal_energy_cm,
                              internal_counts, *, provenance):
    """Replace one entrance using a declared separated-ground excitation measure.

    Bare rigid-fragment counts and nonrotational reactant excitation counts
    are convolved once. Native commensurate energy nodes are selected exactly;
    angular sectors are never interpolated. Molecular energies, exit counts,
    reactant partition functions and collisional parameters are unchanged.
    The caller supplies the explicit common-origin convention in provenance.
    """
    from copy import deepcopy
    from .molecular_inputs import average_resolved_crp
    from matrix_rovib.statistical_convolution import convolve_discrete_measure
    if (request.get('schema')!='matrix.kinetics.master_equation.request.v1'
            or len(request.get('wells',()))!=1 or not provenance):
        raise ValueError('one-well shared-state request and explicit entrance provenance required')
    result=deepcopy(request);well=result['wells'][0]
    e,j,raw,ie,ic=map(np.asarray,(energy_cm,j,counts,internal_energy_cm,internal_counts))
    widths=np.asarray(well['width_cm'],float);target=np.asarray(well['energy_cm'],float)
    labels=np.asarray(well.get('J',()),float)
    if (e.ndim!=1 or len(e)<2 or np.any(np.diff(e)<=0) or e[0]!=0
            or j.ndim!=1 or not np.array_equal(j,np.unique(j)) or np.any(j<0)
            or np.any(j!=np.floor(j)) or raw.shape!=(len(j),len(e)) or np.any(raw<0)
            or ie.ndim!=1 or ic.shape!=ie.shape or np.any(ie<0) or np.any(ic<0) or not np.any(ic>0)
            or labels.shape!=target.shape or not len(widths)
            or not all(np.all(np.isfinite(a))for a in (e,j,raw,ie,ic,widths,target,labels))
            or not np.allclose(widths,widths[0])):
        raise ValueError('finite nonnegative counts and compatible explicit E,J axes required')
    de=float(widths[0]);step=float(e[1]-e[0]);stride=int(round(de/step))
    if stride<1 or not np.allclose(np.diff(e),step) or not np.isclose(stride*step,de):
        raise ValueError('native entrance nodes must be commensurate with the molecular grains')
    native=e[::stride];raw=raw[:,::stride];values=np.zeros_like(target)
    for angular in np.unique(labels):
        source=np.flatnonzero(j==angular)
        if len(source)!=1:raise ValueError('entrance does not cover a retained physical J sector')
        curve=convolve_discrete_measure(raw[source[0]],de,ie[ic>0],ic[ic>0],algorithm='positive_direct')
        mask=labels==angular
        if np.any(target[mask]+widths[mask]/2>native[-1]+max(ie[ic>0],default=0)):
            raise ValueError('target states extend beyond the supplied entrance convolution support')
        values[mask]=average_resolved_crp(np.arange(len(curve))*de,curve,target[mask],widths[mask],closed_below_support=True)
    result['capture']['crp']=values.tolist()
    result.setdefault('provenance',{})['entrance_replacement']=provenance
    result['provenance']['entrance_sector_policy']='rigid-fragment rotation retained in N(E,J); independent nonrotational excitations convolved once; no extra magnetic factor'
    result['provenance']['native_handoff_audit']=audit_native_molecular_handoff(request,result)
    return result

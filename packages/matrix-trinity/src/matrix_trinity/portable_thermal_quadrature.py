"""Portable, source-exact SATI channel tasks for an existing finite space.

Export the numerical factors on their original host. Import never rebuilds an
eigendecomposition, Gibbs packet or optical source on the receiving platform.
The original spectral recurrence identity and all numerical controls survive.
This is an execution artifact, not a new Hamiltonian or basis qualification.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix

from .coupled_dvr_thermal import CoupledDVRThermalOperator
from .correlated_thermal_workflow import assemble_correlated_operators
from .correlated_dvr_thermal import correlated_optical_sources
from .thermal_checkpoint import (checkpoint_identity, load_checkpoint,
                                 initial_request_checkpoint_identity)
from .thermofield_lvc import gaussian_lanczos_profile
from .vibronic_workflow import vibronic_json_value


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _identity(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _source_identity(operator, sources, grid, controls, parent):
    sources=csc_matrix(sources, copy=True)
    sources.sum_duplicates(); sources.eliminate_zeros()
    columns=[x for a in range(sources.shape[1]) for x in (
        sources.indices[sources.indptr[a]:sources.indptr[a+1]],
        sources.data[sources.indptr[a]:sources.indptr[a+1]])]
    return checkpoint_identity(parent, dict(shape=operator.shape,
        **{k:controls[k] for k in ('sigma_cm','maximum_steps',
            'checkpoint_steps','relative_l1_tolerance')}), [grid]+columns)


def export_thermal_quadrature(request, budget, source_checkpoints, directory):
    """Freeze an existing, qualified Gibbs packet and its complete response.

    No new thermal solve is permitted here. A saved original channel, when
    present, must agree bit for bit with the reconstructed source identity.
    All physical/auxiliary DVR sectors and mixed tensor factors are exported.
    """
    controls=request['controls']
    if isinstance(budget,bool) or budget not in controls['budgets']:
        raise ValueError('budget must belong to the unchanged original plan')
    gates={k:'PASS' for k in ('fit','kinetic','dvr_basis','dvr_domain',
        'joint_transport','joint_electronic_phase','single_counted_partition')}
    if request['qualifications']!=gates:
        raise ValueError('qualified original DVR producer required')
    if request['schema'] not in {'matrix.trinity.coupled_thermal_request.v4',
            'matrix.trinity.coupled_thermal_request.v5',
            'matrix.trinity.coupled_thermal_request.v6',
            'matrix.trinity.coupled_thermal_request.v13'}:
        raise ValueError('identified original correlated thermal request required')
    root=Path(directory); root.mkdir(parents=True,exist_ok=True)
    if (root/'bundle.json').exists() or (root/'operators.npz').exists():
        raise FileExistsError('preserve the existing portable execution artifact')
    limits={k:controls[k] for k in ('maximum_states','maximum_bytes')}
    _,operator,_,mu,sam,basis=assemble_correlated_operators(
        request['initial'],request['final'],request['optical'],
        request['temperature_K'],controls['weights'],budget,limits,
        allow_local_unstable_final=request.get('final_curvature_policy')=='retain_in_local_response')
    packet=load_checkpoint(source_checkpoints,'initial_packet',
        initial_request_checkpoint_identity(request,budget))
    if packet is None:
        raise ValueError('the qualified original Gibbs checkpoint is required')
    arrays,thermal=packet
    if (not thermal.get('converged') or thermal.get('relative_action_change') is not None
            and thermal['relative_action_change']>controls['purification_tolerance']):
        raise ValueError('original Gibbs action has not passed its original tolerance')
    vector=arrays['packet']; partition=float(vector@vector)
    if not np.isfinite(partition) or partition<=0:
        raise ValueError('finite positive original Gibbs normalization required')
    sources=correlated_optical_sources(vector,mu,sam)
    identity=_identity(request); parent=hashlib.sha256((identity+f':{budget}').encode()).hexdigest()
    grid=np.asarray(controls['grid_cm'],float)
    recurrence=_source_identity(operator,sources,grid,controls,parent)
    verified=[]
    for path in sorted(Path(source_checkpoints).glob('channel_*.json')):
        record=json.loads(path.read_text())
        if record['identity']!=recurrence:
            raise ValueError('portable source differs from the original recurrence')
        # Verify the associated numeric artifact, not just its JSON receipt.
        load_checkpoint(path.parent,path.stem,recurrence)
        verified.append(path.name)
    payload=dict(final=operator.final,grid=grid)
    structures={}
    def sparse(name,value):
        structures[name]=list(value.shape)
        for key in ('data','indices','indptr'):
            payload[name+'_'+key]=getattr(value,key)
    sparse('bath',operator.bath); sparse('sources',sources)
    for i,(active,complement) in enumerate(operator.mixed):
        payload[f'mixed_{i}_active']=active
        sparse(f'mixed_{i}_bath',complement)
    target=root/'operators.npz'; temporary=root/'operators.npz.tmp'
    with temporary.open('wb') as stream:
        np.savez(stream,**payload)
    temporary.replace(target)
    record=dict(schema='matrix.sati.portable_thermal_quadrature.v1',
        configuration=request,configuration_sha256=identity,budget=int(budget),
        operator_parent_sha256=parent,recurrence_identity=recurrence,
        artifact='operators.npz',artifact_sha256=_sha(target),
        structures=structures,electronic_count=operator.ne,
        mixed_count=len(operator.mixed),partition_ratio=partition,
        thermal=thermal,basis=basis,verified_original_recurrences=verified,
        full_spectrum_qualified=False)
    manifest=root/'bundle.json'
    manifest.write_text(json.dumps(vibronic_json_value(record),indent=2,allow_nan=False)+'\n')
    return dict(schema='matrix.sati.portable_thermal_task_result.v1',
        status='PORTABLE_EXECUTION_ARTIFACT_READY',manifest=str(manifest),
        manifest_sha256=_sha(manifest),recurrence_identity=recurrence,
        original_recurrences_verified=verified,full_spectrum_qualified=False)


def load_thermal_quadrature(manifest, expected_sha256):
    """Load exactly the exported floating-point factors, with no rediagonalization."""
    manifest=Path(manifest)
    if _sha(manifest)!=expected_sha256:
        raise ValueError('portable manifest checksum differs')
    record=json.loads(manifest.read_text())
    if record['schema']!='matrix.sati.portable_thermal_quadrature.v1':
        raise ValueError('identified portable SATI artifact required')
    request=record['configuration']; controls=request['controls']
    if _identity(request)!=record['configuration_sha256']:
        raise ValueError('original request identity differs')
    if record['budget'] not in controls['budgets'] or record['artifact']!='operators.npz':
        raise ValueError('original finite-space budget and numeric artifact required')
    path=manifest.parent/record['artifact']
    if path.stat().st_size>controls['maximum_bytes']:
        raise MemoryError('portable factors exceed the original workspace limit')
    if _sha(path)!=record['artifact_sha256']:
        raise ValueError('portable numeric artifact checksum differs')
    with np.load(path,allow_pickle=False) as archive:
        data={name:archive[name] for name in archive.files}
    if any(a.dtype.kind not in 'biufc' or not np.isfinite(a).all() for a in data.values()):
        raise ValueError('finite numerical portable factors required')
    def sparse(name,kind=csr_matrix):
        return kind(tuple(data[name+'_'+k] for k in ('data','indices','indptr')),
            shape=tuple(record['structures'][name]))
    mixed=[(data[f'mixed_{i}_active'],sparse(f'mixed_{i}_bath'))
           for i in range(record['mixed_count'])]
    operator=CoupledDVRThermalOperator(sparse('bath'),data['final'],
        record['electronic_count'],mixed_terms=mixed,
        **{k:controls[k] for k in ('maximum_states','maximum_bytes')})
    sources=sparse('sources',csc_matrix); grid=data['grid']
    if not np.array_equal(grid,np.asarray(controls['grid_cm'],float)):
        raise ValueError('original quadrature grid differs')
    if _source_identity(operator,sources,grid,controls,
            record['operator_parent_sha256'])!=record['recurrence_identity']:
        raise ValueError('original spectral recurrence identity differs')
    return operator,sources,grid,record


def run_portable_thermal_quadrature(configuration, *, checkpoint_directory=None,
                                     status_callback=None):
    """KeyMaker export or source-exact partial-channel execution."""
    if configuration['schema']!='matrix.sati.portable_thermal_task.v1':
        raise ValueError('identified portable execution task required')
    if configuration['action']=='export':
        return export_thermal_quadrature(configuration['configuration'],
            configuration['budget'],configuration['source_checkpoints'],configuration['directory'])
    if configuration['action']!='run':
        raise ValueError('portable task action must be export or run')
    operator,sources,grid,record=load_thermal_quadrature(
        configuration['manifest'],configuration['manifest_sha256'])
    control=record['configuration']['controls']
    profile,quadrature=gaussian_lanczos_profile(operator,
        np.zeros((operator.ne,3)),grid,source_vectors=sources,reduce_components=False,
        channel_indices=configuration['channels'],checkpoint_directory=checkpoint_directory,
        checkpoint_operator_sha256=record['operator_parent_sha256'],
        status_callback=status_callback,**{k:control[k] for k in (
            'sigma_cm','maximum_steps','checkpoint_steps','relative_l1_tolerance')})
    return vibronic_json_value(dict(schema='matrix.sati.portable_thermal_task_result.v1',
        status='partial_optical_channels_only',full_spectrum_qualified=False,
        configuration_sha256=record['configuration_sha256'],budget=record['budget'],
        selected_optical_channels=configuration['channels'],quadrature=quadrature,
        partition_ratio=record['partition_ratio'],wavenumbers_cm=grid,
        density_au2_per_cm=profile/record['partition_ratio'],
        recurrence_identity=record['recurrence_identity'],
        checkpoint_operator_sha256=record['operator_parent_sha256']))

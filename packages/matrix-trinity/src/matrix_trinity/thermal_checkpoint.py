"""Atomic numeric checkpoints for unchanged SATI thermal recurrences."""
import hashlib
import json
from pathlib import Path
import numpy as np


def checkpoint_identity(parent, metadata, arrays=()):
    if not isinstance(parent,str) or len(parent)!=64 or any(c not in '0123456789abcdef' for c in parent):
        raise ValueError('identified operator SHA-256 required for thermal checkpoints')
    digest=hashlib.sha256(parent.encode()+json.dumps(metadata,sort_keys=True,allow_nan=False).encode())
    for value in arrays:
        a=np.ascontiguousarray(value)
        digest.update(str((a.shape,a.dtype.str)).encode());digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def save_checkpoint(directory,name,identity,arrays,metadata):
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    target=root/(name+'.npz');temporary=root/(name+'.npz.tmp')
    # Recurrence vectors are not compressed: compression of large dense
    # vectors would add serial work at every numerical checkpoint.
    with temporary.open('wb') as stream:np.savez(stream,**arrays)
    temporary.replace(target)
    with target.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    record=dict(identity=identity,artifact_sha256=digest,metadata=metadata)
    temporary=root/(name+'.json.tmp');temporary.write_text(json.dumps(record,allow_nan=False)+'\n')
    temporary.replace(root/(name+'.json'))


def load_checkpoint(directory,name,identity):
    root=Path(directory);path=root/(name+'.json');artifact=root/(name+'.npz')
    if not path.exists() or not artifact.exists():return None
    record=json.loads(path.read_text())
    with artifact.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if record['identity']!=identity or digest!=record['artifact_sha256']:
        raise ValueError('thermal recurrence checkpoint or input differs')
    with np.load(artifact,allow_pickle=False) as archive:arrays={k:archive[k].copy() for k in archive.files}
    if any(a.dtype.kind not in 'biufc' or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('invalid numeric thermal checkpoint')
    return arrays,record['metadata']


def publish_completed_channel(source_directory,target_directory,channel,identity):
    """Publish a verified completed channel during an external single-writer handoff.

    This is numeric checkpoint reuse, not a spectral merge. The owner still
    checks every original channel and coefficient-space refinement. The caller
    must exclude a simultaneous writer to the destination channel.
    """
    if isinstance(channel,bool) or not isinstance(channel,int) or channel<0:
        raise ValueError('nonnegative integer channel required')
    name=f'channel_{channel}_complete'
    source=load_checkpoint(source_directory,name,identity)
    if source is None:raise ValueError('completed source channel is absent')
    arrays,metadata=source
    if metadata.get('channel')!=channel or not metadata.get('numerical_convergence_observed'):
        raise ValueError('completed channel label or convergence record differs')
    existing=load_checkpoint(target_directory,name,identity)
    if existing is not None:
        if existing[1].get('channel')!=channel:raise ValueError('destination channel label differs')
        return dict(status='REUSED_EXISTING_COMPLETED_CHANNEL',channel=channel,identity=identity)
    save_checkpoint(target_directory,name,identity,arrays,metadata)
    return dict(status='PUBLISHED_COMPLETED_CHANNEL',channel=channel,identity=identity)


def initial_request_checkpoint_identity(request,budget):
    """Reproduce the full thermal owner's initial-packet binding exactly."""
    from .thermofield_lvc import _counts,KB_CM_K
    initial=request['initial'];controls=request['controls'];n=len(initial['dvr_hamiltonian_cm'])
    f=np.asarray(initial['frequencies_cm'],float);g=np.asarray(initial['linear_cm'],float)
    q=np.asarray(initial['dvr_mixed_potential_cm'],float).reshape(len(f),n,n)
    h=np.asarray(initial['dvr_hamiltonian_cm'])-np.einsum('k,kij->ij',g/f,q)
    e,u=np.linalg.eigh(h);weights=np.exp(-(e-e[0])/(KB_CM_K*request['temperature_K']));weights/=weights.sum()
    count=int(_counts(np.asarray(controls['weights'],np.int64),budget)[0,budget])
    shape=(count*n*n,count*n*n);seed=np.zeros(shape[0]);seed[:n*n]=((u*np.sqrt(weights))@u.T).ravel()
    parent=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    operator=hashlib.sha256((parent+f':{budget}').encode()).hexdigest()
    identity=checkpoint_identity(operator,dict(shape=shape,temperature_K=request['temperature_K'],
        **{k:controls[k] for k in ('purification_steps','purification_check_steps','purification_tolerance')}),[seed])
    return identity


def reuse_initial_thermal_checkpoint(source_request,target_request,budget,source_directory,target_directory):
    """Rebind a verified Gibbs packet only when its complete H0 is identical.

    Final electronic/nuclear and optical fields may differ. The initial
    Hamiltonian, coefficient subspace, temperature, reference and purification
    controls must match exactly; no tolerance is relaxed or identity forged.
    """
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    if (canonical(source_request['initial'])!=canonical(target_request['initial'])
            or source_request['temperature_K']!=target_request['temperature_K']
            or any(source_request['reference'][k]!=target_request['reference'][k]
                   for k in ('coordinate_basis_id','geometry_id'))
            or any(source_request['controls'][k]!=target_request['controls'][k] for k in
                   ('weights','purification_steps','purification_check_steps','purification_tolerance'))
            or any(budget not in r['controls']['budgets'] for r in (source_request,target_request))):
        raise ValueError('initial checkpoint requires identical Hamiltonian, basis, reference and controls')
    source_identity=initial_request_checkpoint_identity(source_request,budget)
    target_identity=initial_request_checkpoint_identity(target_request,budget)
    source=load_checkpoint(source_directory,'initial_packet',source_identity)
    if source is None:return dict(status='NO_COMPLETED_INITIAL_CHECKPOINT')
    arrays,metadata=source
    if (not metadata.get('converged') or metadata.get('relative_action_change') is not None
            and metadata['relative_action_change']>target_request['controls']['purification_tolerance']):
        raise ValueError('source Gibbs packet is not qualified at the original tolerance')
    existing=load_checkpoint(target_directory,'initial_packet',target_identity)
    if existing is None:
        metadata=dict(metadata,initial_reference_reuse=dict(source_identity=source_identity,
            identical_initial_hamiltonian=True,budget=budget))
        save_checkpoint(target_directory,'initial_packet',target_identity,arrays,metadata)
    return dict(status='REUSED_IDENTICAL_INITIAL_CHECKPOINT',source_identity=source_identity,
        target_identity=target_identity,budget=budget)

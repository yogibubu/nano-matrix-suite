"""Freeze a positive mixture guided by the FGR matrix gradient of a pilot.

The gradient's absolute row sums majorize its quadratic form. A uniform floor
keeps all reference products sampled. Final rates still use the full nonlinear
FGR of the sampled Hamiltonian, not a linearized observable.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_pdvci.sampled_replicas import spectral_source_gradient


def run(root,directory,power):
    path=directory/f'p{power}-pooled.npz'
    with np.load(path) as p:energies,vectors=p['energies'],p['vectors'];configurations=p['original_configurations']
    with np.load(directory/'prepared.npz') as p:identity=str(p['identity'])
    with np.load(directory/'coupled-source-t1-modal-cap3-p20-doorways.npz') as p:
        a,initial=p['amplitudes'],p['initial_energies_cm']
        if str(p['preparation_identity'])!=identity:raise ValueError('source doorway and pilot basis differ')
    meta=json.loads((root/'preparation.json').read_text())
    report=json.loads(path.with_suffix('.json').read_text())
    if report['field_hashes']!=meta['field_hashes'] or report['preparation_identity']!=identity:raise ValueError('pilot field or preparation changed')
    ref=json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    sigma=ref['gaussian_sigma_cm'];gradient=np.zeros(vectors.shape,dtype=np.result_type(vectors,a))
    for column in range(a.shape[1]):
        x=energies-initial[column]+ref['gap_final_minus_initial_cm']
        f=np.exp(-.5*(x/sigma)**2)/(sigma*np.sqrt(2*np.pi));d=-x/sigma**2*f
        gradient+=spectral_source_gradient(energies,vectors,a[:,column],f,d,maximum_workspace_bytes=4*1024**3)/a.shape[1]
    majorizer=np.sum(abs(gradient),axis=1)
    if not np.isfinite(majorizer.sum()) or majorizer.sum()<=0:raise ValueError('nonzero finite pilot influence required')
    floor=.2;weights=floor/len(majorizer)+(1-floor)*majorizer/majorizer.sum()
    out=root/'acceptor-focused-mixture';out.mkdir(exist_ok=True)
    destination=out/f'{directory.name}-p{power}.npz'
    if destination.exists():raise FileExistsError('preserve frozen proposal; choose a new pilot')
    np.savez_compressed(destination,weights=weights,original_configurations=configurations,
                        preparation_identity=identity,field_hashes=json.dumps(meta['field_hashes'],sort_keys=True))
    result=dict(host=socket.getfqdn(),pilot_eigensystem=str(path),pilot_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
        preparation_identity=identity,field_hashes=meta['field_hashes'],uniform_floor=floor,
        effective_components=float(1/np.sum(weights**2)),products=len(weights),
        minimum_weight=float(weights.min()),maximum_weight=float(weights.max()),
        physical_Hamiltonian_changed=False,final_observable_linearized=False,production_qualified=False)
    destination.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--power',type=int,default=20);args=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle compute host required')
    if not 16<=args.power<=21:raise ValueError('bounded saved pilot required')
    with threadpool_limits(16):run(args.root,args.directory,args.power)

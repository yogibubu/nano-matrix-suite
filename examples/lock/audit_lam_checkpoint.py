#!/usr/bin/env python3
"""Audit or continue any saved general LAM fit without rebuilding its model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
from threadpoolctl import threadpool_limits
from matrix_rovib import fit_lam_assigned_spectrum, read_lam_rotation_surface
from matrix_rovib.general_lam_operator import normalize_general_lam_operator_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('surface','request','checkpoint','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--max-nfev',type=int,default=1)
    parser.add_argument('--method',choices=('trf','dogbox','gauss_newton','trust_region'))
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    checkpoint = json.loads(args.checkpoint.read_text())
    manifest = request.get('operator_manifest')
    digest = None if manifest is None else normalize_general_lam_operator_manifest(manifest).digest
    if digest != checkpoint.get('operator_manifest_digest'):
        raise ValueError('checkpoint operator manifest differs from the request')
    protected = {p.resolve() for p in (args.surface,args.request,args.checkpoint)}
    outputs = [args.output] + [args.output.with_suffix(s) for s in ('.checkpoint.json','.request.json','.linearization.npz')]
    if protected.intersection(p.resolve() for p in outputs):
        raise ValueError('audit outputs must not replace the input artifacts')
    surface = read_lam_rotation_surface(args.surface)
    if list(surface.grid_shape) != checkpoint['grid_shape']:
        raise ValueError('checkpoint grid differs from the input surface')
    request['lam_states'] = checkpoint['lam_states']
    values = {row['path']:row['value'] for row in checkpoint['variables']}
    if set(values) != {row['path'] for row in request['variables']}:
        raise ValueError('checkpoint parameter registry differs from the request')
    for variable in request['variables']:
        variable['initial'] = values[variable['path']]
    state = checkpoint.get('optimizer_state')
    if state is not None:
        if state.get('parameter_paths') != [v['path'] for v in request['variables']]:
            raise ValueError('checkpoint optimizer parameter registry differs from the request')
        for variable, scale in zip(request['variables'], state['scales'], strict=True):
            variable.setdefault('scale', scale)
        request['options']['optimizer_state'] = state
    else:
        request['options'].pop('optimizer_state', None)
    request['observations'] = checkpoint['observations']
    request['options'].update(
        max_nfev=args.max_nfev, verbose=0,
        convergence=dict(mode='statistical',joint_tolerance=.1,line_tolerance=.01),
        checkpoint_path=str(args.output.with_suffix('.checkpoint.json')),
        linearization_path=str(args.output.with_suffix('.linearization.npz')),
        iteration_trace_path=str(args.output.with_suffix('.iterations.json')),
    )
    if args.method is not None:
        request['options']['method'] = args.method
    for key in ('primitive_basis','fourier_cutoffs'):
        if checkpoint.get(key) is not None:
            request['options'][key] = checkpoint[key]
    if checkpoint.get('k_contraction_states') is not None:
        request['options']['k_contraction_states'] = checkpoint['k_contraction_states']
        request['options']['k_contraction_reference_values'] = checkpoint['k_contraction_reference_values']
    provenance = {name:dict(path=str(getattr(args,name)),sha256=hashlib.sha256(getattr(args,name).read_bytes()).hexdigest()) for name in ('surface','request','checkpoint')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.request.json').write_text(json.dumps(request,indent=2)+'\n')
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        result=fit_lam_assigned_spectrum(surface,request).to_dict()
    result['provenance']=provenance
    result['wall_seconds']=time.perf_counter()-started
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','optimizer','convergence','metrics','wall_seconds')},indent=2),flush=True)


if __name__=='__main__': main()

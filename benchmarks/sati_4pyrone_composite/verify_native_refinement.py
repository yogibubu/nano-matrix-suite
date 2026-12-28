#!/usr/bin/env python3
"""Oracle qualification of cached basis refinement and exact faster archives."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import socket
import sys
import tempfile
import time

import numpy as np
from scipy.sparse import load_npz,save_npz
from threadpoolctl import threadpool_limits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    sys.path[:0]=[str(args.sources),str(args.campaign/'benchmarks/sati_4pyrone_composite')]
    sys.path[:0]=[str(p) for p in (args.campaign/'packages').glob('*/src')]
    hashes={}
    for package,stem in [('matrix_core','sparse_archive'),('matrix_trinity','native_pes_extension')]:
        path=args.sources/(stem+'.py');name=package+'.'+stem
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        hashes['packages/'+package.replace('_','-')+'/src/'+package+'/'+stem+'.py']=hashlib.sha256(path.read_bytes()).hexdigest()
    for stem in ('run_native_mode_increment','run_native_basis_refinement','run_native_basis_followup'):
        path=args.sources/(stem+'.py');ast.parse(path.read_text())
        hashes['benchmarks/sati_4pyrone_composite/'+path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    # Import the actual numerical entry points, without starting their main().
    from matrix_core.sparse_archive import save_sparse_archive
    import pytest
    tests=[args.sources/name for name in ('test_native_pes_extension.py',
        'test_native_basis_followup.py','test_sparse_archive.py')]
    tests += [args.campaign/'verification/block-spectrum'/name for name in
        ('test_block_gaussian_spectrum.py','test_spectral_qualification_backend.py')]
    tests += [args.campaign/'verification'/name for name in
        ('test_native_mode_queue.py','test_native_energy_plan.py','test_gaussian_moment_gram.py')]
    with threadpool_limits(limits=4):
        if pytest.main(['-q','-p','no:cacheprovider',*map(str,tests)]):raise RuntimeError('Numerical contracts failed')
        matrix=load_npz(args.campaign/'controls/S0-E50000/matrix.npz')[:2048,:2048].tocsr()
        timings=dict(default=[],fast=[]);sizes={}
        with tempfile.TemporaryDirectory(prefix='sparse-archive-',dir=args.sources) as directory:
            for order in (('default','fast'),('fast','default'),('default','fast')):
                for label in order:
                    path=Path(directory)/(label+'.npz');start=time.perf_counter()
                    if label=='default':save_npz(path,matrix)
                    else:save_sparse_archive(path,matrix)
                    timings[label].append(time.perf_counter()-start);sizes[label]=path.stat().st_size
                    restored=load_npz(path)
                    for name in ('data','indices','indptr'):
                        np.testing.assert_array_equal(getattr(matrix,name),getattr(restored,name))
    source_proofs=[]
    keys=('schema','parent_sha256','potential_identifier','maximum_extra_quanta','extra_frequency_cm',
        'extra_coordinate_identifier','maximum_harmonic_energy_cm','quadrature_points_per_axis',
        'basis_size','quadrature_point_count','workspace_guard_bytes','quadrature_orthogonality_errors',
        'complete_native_functions','polynomial_reexpansion_used','coupling_pruning_used','full_molecular_convergence_certified')
    with np.load(args.campaign/'mode-convergence-fast/shared/S0-core-potential.npz') as data:values=data['potential_cm']
    for mode in (21,17):
        source=args.campaign/'mode-convergence-fast'/f'S0-mode{mode:02d}'
        diagnostics=json.loads((source/'hamiltonian.json').read_text())
        checkpoint=json.loads((source/'residual-cache/acquisition.json').read_text())
        digest=hashlib.sha256();digest.update(json.dumps({k:diagnostics[k] for k in keys},sort_keys=True).encode())
        digest.update(np.ascontiguousarray(values).tobytes())
        if digest.hexdigest()!=checkpoint['cache_key'] or digest.hexdigest()!=diagnostics['residual_cache_key']:
            raise ValueError('Actual frozen refinement checkpoint identity failed')
        if checkpoint['acquired_points']!=checkpoint['total_points']:raise ValueError('Incomplete source potential')
        source_proofs.append(dict(mode_1based=mode,cache_key=digest.hexdigest(),points=checkpoint['acquired_points']))
    report=dict(passed=True,execution_host=socket.gethostname(),memory_gib=128,threads=4,
        unit_contracts=67,source_sha256=hashes,verified_refinement_sources=source_proofs,
        archive_timings=timings,archive_bytes=sizes,
        archive_median_speedup=float(np.median(timings['default'])/np.median(timings['fast'])),
        archive_compression_levels=dict(default=6,fast=0),
        archive_scope='Standard NPZ writes of a 2048-row S0 principal submatrix; exact array roundtrips, not total FGR throughput',
        fields_refitted=False,new_electronic_structure_points=False,all_mode_rate_converged=False)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

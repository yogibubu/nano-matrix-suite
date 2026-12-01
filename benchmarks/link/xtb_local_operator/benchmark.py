"""Reproducible local SH diagnostics; does not certify asymptotic end-to-end scaling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
for source in ROOT.glob('packages/*/src'):
    sys.path.insert(0, str(source))


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2)+'\n')


def snapshot():
    paths = [p for p in ROOT.glob('packages/*/src/**/*.py') if p.is_file()]
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(str(p.relative_to(ROOT)).encode())
        digest.update(p.read_bytes())
    return {'python_sources_sha256': digest.hexdigest(),
            'benchmark_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()}


def optimizations(args):
    environment = os.environ.copy()
    coordinate_workers = int(getattr(args, 'coordinate_workers', 1))
    backend_workers = int(getattr(args, 'backend_workers', 1))
    if not 1 <= backend_workers <= 8:
        raise ValueError('backend_workers must be between 1 and 8')
    environment['PYTHONPATH'] = os.pathsep.join(str(p) for p in ROOT.glob('packages/*/src'))
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
        environment[name] = str(backend_workers)
    for kind in args.kinds:
        run = args.output/kind
        command = [sys.executable, '-m', 'matrix_cli', 'link','optimize',str(args.input),
            '--run-dir',str(run),'--optimized-xyzin',str(run/'optimized.xyzin'),
            '--backend','tblite','--method','GFN2-xTB','--gradient-mode','analytic',
            '--coordinate-kind',kind,'--convergence','geometry-seed','--stationary-point','minimum',
            '--max-steps','80','--initial-hessian-model','lindh_swart_special',
            '--initial-hessian-pair-tolerance',str(args.tolerance), '--step-model','lbfgs',
            '--gdiis','--gdiis-start','5','--backend-workers',str(backend_workers),'--timeout','1200']
        command.extend(('--coordinate-workers',str(coordinate_workers)))
        started = perf_counter()
        code_at_start = snapshot()
        result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=1200)
        elapsed = perf_counter()-started
        (args.output/f'{kind}.log').write_text(result.stdout+'\n'+result.stderr)
        report = dict(command=command, process_seconds=elapsed, returncode=result.returncode,
                      code=code_at_start, code_at_end=snapshot(), threads=backend_workers,
                      coordinate_workers=coordinate_workers)
        dump(args.output/f'{kind}.timing.json', report)
        print(kind, result.returncode, elapsed, flush=True)


def scaling(args):
    import numpy as np
    code_at_start = snapshot()
    from matrix_chem.lindh_operator import simple_lindh_operator
    from matrix_oracle import build_initial_hessian
    from matrix_smith.sparse_simple_chart import SparseSimpleChart
    from matrix_link.sycart_matrix_free import build_matrix_free_sycart_runtime
    from matrix_link.xtb_preconditioner import xtb_davidson_preconditioner
    from types import SimpleNamespace
    rows = []
    for n in args.sizes:
        # Synthetic fixed-density chain: operator benchmark, not chemistry.
        t = np.arange(n, dtype=float)
        xyz = np.column_stack((1.5*t, .35*np.sin(1.3*t), .25*np.cos(.7*t)))
        path = args.output/f'chain{n}.xyz'
        path.write_text(str(n)+'\nSynthetic fixed-density operator benchmark\n'+
                        ''.join(f'C {x:.12f} {y:.12f} {z:.12f}\n' for x,y,z in xyz))
        row = {'atoms': n}
        start = perf_counter()
        raw = simple_lindh_operator(('C',)*n, xyz, pair_error_tolerance=args.tolerance)
        row.update(raw_seconds=perf_counter()-start, primitive_rows=raw.b_matrix.shape[0],
                   primitive_nnz=raw.b_matrix.nnz, pair_nnz=raw.pair_hessian.nnz, raw_audit=raw.audit)
        vector = np.random.default_rng(17).normal(size=xyz.size)
        start = perf_counter()
        for _ in range(20):
            raw.cartesian_action(vector)
        row['raw_action_seconds'] = (perf_counter()-start)/20
        try:
            start = perf_counter()
            conditioned = build_initial_hessian(path, pair_error_tolerance=args.tolerance)
            row.update(raw_plus_anc_seconds=perf_counter()-start, conditioned_audit=conditioned.audit)
            projector = build_matrix_free_sycart_runtime(SimpleNamespace(point_group='C1', operations=()), xyz)
            start = perf_counter()
            inverse, audit = xtb_davidson_preconditioner(conditioned, projector)
            row.update(davidson_seconds=perf_counter()-start, davidson_audit=audit)
            start = perf_counter()
            chart = SparseSimpleChart(path, projector, pair_error_tolerance=args.tolerance)
            row['chart_including_anc_seconds'] = perf_counter()-start
            start = perf_counter()
            chart.adjoint(vector, xyz)
            row['adjoint_seconds'] = perf_counter()-start
            row['adjoint_audit'] = chart.last_inverse_audit
            row['status'] = 'completed'
        except Exception as exc:
            row.update(status='budget_or_residual_failure', error=repr(exc))
        rows.append(row)
        dump(args.output/'scaling.json', {'code': code_at_start, 'code_at_end': snapshot(), 'tolerance': args.tolerance,
            'scope': 'synthetic fixed-density kernels; not end-to-end chemistry scaling', 'rows': rows})
        print(n, row['status'], row['raw_seconds'], row.get('error',''), flush=True)


def audit(args):
    from matrix_link.optimizer import coordinate_model_from_xyzin, GeometryEvaluationService, OptimizerSettings
    from matrix_smith.hessian_locality_audit import audit_conditioned_hessian
    rows = []
    for kind in ('sycart', 'simple_redundant', 'simple_delocalized', 'hessian_modes', 'sonic'):
        if kind == 'sycart':
            model = coordinate_model_from_xyzin(args.input, kind='simple_redundant', task_regime='MINIMUM')
            j = model.simple_chart_runtime.tangent
        else:
            model = coordinate_model_from_xyzin(args.input, kind=kind, task_regime='MINIMUM')
            if model.simple_chart_runtime is not None:
                j = model.simple_chart_runtime.maps(model.simple_chart_runtime.reference)[0]
            else:
                service = GeometryEvaluationService(xyzin_path=args.input, run_dir=args.output/kind,
                    coordinate_model=model, settings=OptimizerSettings(step_model='dense_rfo'), engine_command='true')
                j = service.coordinate_directions().T
        row = audit_conditioned_hessian(args.input, j, pair_tolerance=args.tolerance)
        row['coordinates'] = kind
        rows.append(row)
        print(kind, row['measured_active_relative_spectral_error'], row['passed'], flush=True)
    dump(args.output/'audit.json', dict(code=snapshot(), input=str(args.input), rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['optimize','scaling','audit'])
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tolerance', type=float, default=1.e-4)
    parser.add_argument('--sizes', type=int, nargs='+', default=[32,64,128,256])
    parser.add_argument('--kinds', nargs='+', default=['simple-redundant','simple-delocalized','hessian-modes','sycart','sonic'])
    parser.add_argument('--backend-workers', type=int, default=8)
    parser.add_argument('--coordinate-workers', type=int, default=8)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    {'optimize': optimizations, 'scaling': scaling, 'audit': audit}[args.task](args)

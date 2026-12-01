"""Matched small-molecule qualification of the committed local-coordinate routes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from benchmark import ROOT, optimizations, snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--coordinate-workers',type=int,default=8)
    parser.add_argument('--backend-workers',type=int,default=8)
    parser.add_argument('--case',action='append')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    # Include a genuinely larger, flexible molecule so the iteration/time
    # crossover is not inferred only from small rigid examples.
    cases = args.case or ['artemisinine','testosterone_lcb26','androsterone','benzylpenicillin','corrin','uracil_water_12w']
    manuscript = Path.home()/'Documents/git/manuscripts/LINK_FAST'
    spec = importlib.util.spec_from_file_location('comparison_helpers',manuscript/'benchmarks/tblite_coordinate_comparison/run_benchmark.py')
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    environment = helpers._matrix_environment(ROOT)
    # Invoke the CLI module through the campaign environment so the checked
    # out ORACLE/SMITH/LINK sources, rather than an editable installation from
    # another worktree, are guaranteed to be used.
    executable = [sys.executable, '-m', 'matrix_cli']
    xtb = shutil.which('xtb')
    if xtb is None:
        raise RuntimeError('native xTB is required before starting this campaign')
    if not 1 <= args.coordinate_workers <= 8:
        raise ValueError('--coordinate-workers must be between 1 and 8')
    if not 1 <= args.backend_workers <= 8:
        raise ValueError('--backend-workers must be between 1 and 8')
    environment['MATRIX_COORDINATE_THREADS'] = str(args.coordinate_workers)
    protocol = dict(code=snapshot(),cases=cases,
        threads_per_calculation=args.backend_workers,
        coordinate_workers=args.coordinate_workers,jobs=args.jobs,
        link_models=['simple-redundant','simple-delocalized','hessian-modes','sycart','sonic'],
        link_step_model='lbfgs',raw_pair_tolerance=1.e-4,
        convergence='geometry-seed: abs(deltaE)<=5e-6 Eh; active gradient L2<=1e-3 Eh/bohr; rise<=1e-10 Eh',
        native_reference='xTB internal GFN2 / ANCopt --opt normal',
        standalone_delocalized='full symmetry/TR-qualified DLC audit runtime')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def run_case(name):
        case = args.output/name
        case.mkdir()
        source = ROOT/f'packages/matrix-oracle/src/matrix_oracle/data/examples/{name}.xyz'
        large_sources = {
            'artemisinine': ROOT/'data/lcb26/l1_geometries/records/00500_artemisinine_dpcs3_22787af267.xyz',
            'testosterone_lcb26': ROOT/'data/lcb26/l1_geometries/records/00416_testosterone_da01976268.xyz',
            'androsterone': ROOT/'data/lcb26/l1_geometries/records/00638_hormone_androsterone_a1_3_c10_gp_eebac41d51.xyz',
            'benzylpenicillin': ROOT/'data/lcb26/l1_geometries/records/00478_benzylpenicillin_cis_rdsd_a42d9ce241.xyz',
            'corrin': ROOT/'data/lcb26/l1_geometries/records/00527_corrin_9019589b00.xyz',
            'uracil_water_12w': ROOT/'benchmarks/zaff_cpcm/uracil_water/uracil_12w_initial.xyz',
            'tmqm__GOPPEG': manuscript/'data/aiopt_gfn2_xtb_minima/pilot_v1/tmqm__GOPPEG.xyz',
            'tmqm__QIQGOM': manuscript/'data/aiopt_gfn2_xtb_minima/pilot_v1/tmqm__QIQGOM.xyz',
        }
        if not source.is_file() and name in large_sources:
            source = large_sources[name]
        start = case/'start.xyz'
        helpers._extract_xyz_block(source,start)
        prepared = case/'prepared.xyzin'
        record = {'case':name,'link':{}}
        def run(command,cwd,log):
            t = perf_counter()
            result = subprocess.run(command,cwd=cwd,env=environment,capture_output=True,text=True,timeout=1200)
            log.write_text(result.stdout+'\n'+result.stderr)
            return result,perf_counter()-t
        perceive,_ = run([*executable,'oracle','analyze',str(start),'-o',str(prepared),
            '--source-kind','xyz','--cartesian-symmetrization','retain','--bond-order-model','tblite',
            '--freeze-onic-contract','--stationary-point','minimum','--json'],ROOT,case/'oracle.log')
        if perceive.returncode == 0:
            smith,_ = run([*executable,'smith','build',str(prepared),'--oracle-contract','--symmetrize',
                '--sycart','--stationary-point','minimum','--no-diagnostics'],ROOT,case/'smith.log')
            record['smith_returncode'] = smith.returncode
            output = case/'link'
            output.mkdir()
            optimizations(SimpleNamespace(input=prepared,output=output,tolerance=1.e-4,
                kinds=protocol['link_models'],coordinate_workers=args.coordinate_workers,
                backend_workers=args.backend_workers))
            for kind in protocol['link_models']:
                timing = json.loads((output/f'{kind}.timing.json').read_text())
                summary = output/kind/'optimizer_summary.json'
                row = {'returncode':timing['returncode'],'process_seconds':timing['process_seconds']}
                if summary.is_file():
                    data = json.loads(summary.read_text())
                    row.update(converged=data['converged'],iterations=len(data['iterations']),
                        energy_evaluations=data['energy_evaluations'],timing=data['timing'],
                        initial_hessian_source=data['initial_hessian_source'])
                record['link'][kind] = row
        else:
            record['perception_failed'] = True
        native = case/'xtb_native'
        native.mkdir()
        result,elapsed = run([xtb,str(start),'--gfn','2','--opt','normal'],native,native/'run.log')
        try:
            record['xtb_native'] = helpers._native_record(native,result.stdout+'\n'+result.stderr,elapsed)
        except Exception as exc:
            record['xtb_native'] = dict(returncode=result.returncode,process_seconds=elapsed,error=str(exc))
        (case/'result.json').write_text(json.dumps(record,indent=2)+'\n')
        return record
    records = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_case,name):name for name in cases}
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as exc:
                record = {'case':futures[future],'error':repr(exc)}
            records.append(record)
            temporary = args.output/'summary.json.tmp'
            temporary.write_text(json.dumps({'complete':len(records)==len(cases),'records':records},indent=2)+'\n')
            os.replace(temporary,args.output/'summary.json')
            print('CASE_FINISHED',record['case'],record.get('error',''),flush=True)


if __name__ == '__main__':
    main()

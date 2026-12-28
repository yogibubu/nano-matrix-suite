"""Prepare a finite same-geometry MC-PDFT reference repair; never launch it.

Completed inputs, roles and checkpoints are retained. The new native endpoint
owner qualifies internal SCF stability before constructing energies/gradients.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def prepare(output, results):
    from qualify_rigid_water import verify_host, save
    from matrix_core import CalculationResources, sha256_file
    from matrix_gui.calculation_gateway import prepare_gateway_command
    from matrix_pyscf import mcpdft_points, lagrange_response, reference_state, reference_stability

    host = verify_host()
    output = Path(output).resolve()
    sources, jobs = [], []
    for result in map(Path, results):
        record = json.loads(result.read_text())
        job = record['input']
        checkpoint = result.with_name('reference.chk')
        if job['operation'] != 'mcpdft-endpoints' or not checkpoint.is_file():
            raise ValueError('completed MC-PDFT point and its checkpoint required')
        jobs.append(job)
        sources.append(dict(result=str(result.resolve()), result_sha256=sha256_file(result),
            checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256_file(checkpoint)))
    if not jobs or len(set(j['id'] for j in jobs)) != len(jobs):
        raise ValueError('nonempty finite list of distinct point identifiers required')
    output.mkdir(parents=True, exist_ok=True)
    for job, source in zip(jobs, sources):
        target = output/'results'/job['id']/'reference.chk'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source['checkpoint'], target)
    driver = Path(__file__).with_name('acquire_electronic_points.py').resolve()
    implementations = [driver] + [Path(m.__file__) for m in
        (mcpdft_points, lagrange_response, reference_state, reference_stability)]
    request = dict(schema='matrix.vrc.electronic-acquisition.v1', host=host['fqdn'],
        purpose='same-geometry endpoint repair with symmetry-preserving internal SCF stability qualification',
        new_geometries=0, new_high_level_points=0, new_optimization_jobs=0,
        new_displaced_hessians=0, electronic_job_count=len(jobs), jobs=jobs,
        source_records=sources,
        implementation_sha256={str(p): sha256_file(p) for p in implementations})
    input_path = output/'request.json'
    save(input_path, request)
    prepared = prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable, str(driver), str(input_path)),
        backend='PySCF: internally stable MC-PDFT references', input_path=input_path,
        resources=CalculationResources(1, 4, 16., concurrent_jobs=2),
        host=host['fqdn'], workdir=output)
    save(output/'launch_plan.json', prepared.launch_plan.to_dict())
    return dict(jobs=len(jobs), plan_sha256=prepared.launch_plan.sha256,
                resources=prepared.launch_plan.resources.to_dict(), host=host)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--result', type=Path, action='append', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.result), indent=2))

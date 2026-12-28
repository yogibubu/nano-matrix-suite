"""Prepare finite same-geometry endpoint repairs using completed references.

No electronic point is launched. Pairs explicitly identify endpoint/reference
records in the parent acquisition; their geometries and roles are retained.
"""
import argparse
import json
from pathlib import Path
import sys


def prepare(root, output, pairs):
    import numpy as np
    from qualify_rigid_water import verify_host, save
    from matrix_core import CalculationResources, sha256_file
    from matrix_gui.calculation_gateway import prepare_gateway_command
    from matrix_pyscf import mcpdft_points, lagrange_response, reference_state

    host = verify_host()
    parent_path = root/'request.json'
    parent = json.loads(parent_path.read_text())
    catalog = {job['id']: job for job in parent['jobs']}
    jobs = []
    for endpoint_id, reference_id in pairs:
        endpoint, reference = catalog[endpoint_id], catalog[reference_id]
        if (endpoint['operation'] != 'mcpdft-endpoints'
                or any(endpoint[k] != reference[k] for k in ('atoms', 'charge', 'multiplicity'))
                or not np.allclose(endpoint['coordinates_angstrom'], reference['coordinates_angstrom'], atol=1.e-12, rtol=0)):
            raise ValueError('endpoint and completed reference must describe the same physical geometry and state')
        source = root/'results'/reference_id/'reference.chk'
        if not (root/'results'/reference_id/'result.json').is_file() or not source.is_file():
            raise ValueError('a completed reference and checkpoint are required')
        jobs.append(dict(endpoint, electronic_reference_checkpoint=str(source.resolve()),
                         electronic_reference_sha256=sha256_file(source)))
    if not jobs or len(set(job['id'] for job in jobs)) != len(jobs):
        raise ValueError('a nonempty finite list of distinct endpoint repairs is required')
    output.mkdir(parents=True, exist_ok=True)
    driver = Path(__file__).with_name('acquire_electronic_points.py').resolve()
    implementations = [driver, Path(mcpdft_points.__file__), Path(lagrange_response.__file__),
                       Path(reference_state.__file__)]
    request = dict(schema='matrix.vrc.electronic-acquisition.v1', host=host['fqdn'],
        parent_request_sha256=sha256_file(parent_path),
        implementation_sha256={str(path.resolve()): sha256_file(path) for path in implementations},
        purpose='same-geometry endpoint repair with the symmetry sector of the completed high-level reference',
        new_geometries=0, new_high_level_points=0, new_optimization_jobs=0,
        new_displaced_hessians=0, electronic_job_count=len(jobs), jobs=jobs)
    input_path = output/'request.json'
    save(input_path, request)
    prepared = prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable, str(driver), str(input_path.resolve())),
        backend='PySCF: state-consistent MC-PDFT endpoints', input_path=input_path,
        resources=CalculationResources(1, 4, 16., concurrent_jobs=2),
        host=host['fqdn'], workdir=output)
    save(output/'launch_plan.json', prepared.launch_plan.to_dict())
    return dict(jobs=len(jobs), plan_sha256=prepared.launch_plan.sha256,
                resources=prepared.launch_plan.resources.to_dict(), host=host)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pair', action='append', required=True, help='endpoint_id=completed_reference_id')
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output, [item.split('=', 1) for item in args.pair]), indent=2))

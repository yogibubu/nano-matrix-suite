"""Execute one finite, exact-authorized PySCF acquisition list with restart.

This driver performs only the explicitly listed electronic points. It has no
adaptive acquisition and never repeats a completed point with the same hash.
Electronic methods remain owned by PySCF and matrix-pyscf.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def point(task):
    job, root, threads, memory = task
    from matrix_core import atomic_json_write
    target = Path(root)/job['id']
    target.mkdir(parents=True, exist_ok=True)
    result_path = target/'result.json'
    identity = digest(job)
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if saved['input_sha256'] != identity:
            raise ValueError('completed electronic point has a different input')
        return dict(id=job['id'], reused=True)
    input_record = target/'input.json'
    if input_record.exists() and digest(json.loads(input_record.read_text())) != identity:
        raise ValueError('incomplete checkpoint belongs to a different electronic point')
    atomic_json_write(input_record, job, allow_nan=False)
    with (target/'electronic.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        from pyscf import gto, lib, scf, cc, dft
        import numpy as np
        lib.num_threads(threads)
        if job['operation'] == 'mcpdft-endpoints':
            from matrix_pyscf.mcpdft_points import mcpdft_endpoint_point
            result = mcpdft_endpoint_point(job['atoms'], job['coordinates_angstrom'],
                basis=job['basis'], charge=job['charge'], multiplicity=job['multiplicity'],
                active_orbitals=job['active_orbitals'], active_electrons=job['active_electrons'],
                ontop_functional=job['ontop_functional'], processors=threads,
                memory_mb=memory, grids_level=job['grids_level'], checkpoint=target/'reference.chk',
                symmetry_subgroup=job.get('symmetry_subgroup'),
                electronic_reference_checkpoint=job.get('electronic_reference_checkpoint'),
                electronic_reference_sha256=job.get('electronic_reference_sha256'))
        else:
            mol = gto.Mole()
            mol.stdout = sys.stdout
            mol.build(atom=list(zip(job['atoms'], job['coordinates_angstrom'])),
                basis=job['basis'], charge=job['charge'], spin=job['multiplicity']-1,
                unit='Angstrom', symmetry=True, symmetry_subgroup=job.get('symmetry_subgroup'),
                max_memory=memory, verbose=4)
            if job['operation'] == 'uccsd-t':
                mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
            elif job['operation'] == 'dft-hessian':
                mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
                mf.xc = job['method']; mf.grids.level = job['grids_level']
            else:
                raise ValueError('unsupported explicitly requested electronic operation')
            if (target/'reference.chk').exists():
                mf.init_guess = 'chkfile'
            mf.chkfile = str(target/'reference.chk'); mf.kernel()
            if not mf.converged:
                raise RuntimeError('electronic reference SCF did not converge')
            result = dict(scf_converged=True, energy_scf_hartree=float(mf.e_tot),
                          detected_symmetry=mol.topgroup, calculation_symmetry=mol.groupname)
            if job['operation'] == 'uccsd-t':
                coupled = cc.CCSD(mf, frozen=job['frozen_core_orbitals']).run()
                if not coupled.converged:
                    raise RuntimeError('coupled cluster amplitudes did not converge')
                triples = float(coupled.ccsd_t())
                result.update(energy_hartree=float(coupled.e_tot)+triples,
                              triples_hartree=triples, correlation_hartree=float(coupled.e_corr),
                              coupled_cluster_converged=True,
                              singles_amplitude_norm=float(np.sqrt(sum(np.linalg.norm(v)**2 for v in coupled.t1))) if isinstance(coupled.t1, tuple) else float(np.linalg.norm(coupled.t1)))
            else:
                tensor = np.asarray(mf.Hessian().kernel())
                hessian = tensor.transpose(0, 2, 1, 3).reshape(3*mol.natm, 3*mol.natm)
                result.update(energy_hartree=float(mf.e_tot),
                              gradient_hartree_per_bohr=np.asarray(mf.nuc_grad_method().kernel()).tolist(),
                              hessian_hartree_per_bohr2=((hessian+hessian.T)/2).tolist())
            result['pyscf_version'] = __import__('pyscf').__version__
    atomic_json_write(result_path, dict(input_sha256=identity, input=job, result=result), allow_nan=False)
    return dict(id=job['id'], reused=False)


def main():
    from qualify_rigid_water import verify_host
    from matrix_core import authorized_parent_plan_from_environment, sha256_file, atomic_json_write
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    args = parser.parse_args()
    host = verify_host()
    request_path = args.request.resolve(); request = json.loads(request_path.read_text())
    plan = authorized_parent_plan_from_environment()
    if (plan is None or Path(plan.input_path) != request_path
            or plan.input_sha256 != sha256_file(request_path)
            or tuple(plan.command) != (sys.executable, str(Path(__file__).resolve()), str(request_path))):
        raise PermissionError('exact KeyMaker authorization for this immutable list is required')
    if plan.host != request['host']:
        raise ValueError('authorized and requested compute hosts differ')
    for path, expected in request['implementation_sha256'].items():
        if sha256_file(path) != expected:
            raise ValueError('electronic implementation changed after preparation')
    from matrix_architect.capture_generation import require_qualified_zaff_selection
    require_qualified_zaff_selection(request, request_path.parent)
    jobs = request['jobs']; workers = plan.resources.concurrent_jobs
    if len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('unique electronic point identifiers required')
    root = request_path.parent/'results'
    tasks = [(job, str(root), plan.resources.threads_per_job,
              int(plan.resources.memory_per_job_gb*1000)) for job in jobs]
    # Qualify the first listed endpoint operation before scheduling the more
    # expensive points. It belongs to the immutable list, not an extra pilot.
    records = [point(tasks[0])]
    print(json.dumps(records[0]), flush=True)
    atomic_json_write(request_path.parent/'progress.json',
        dict(host=host, completed=records, total=len(jobs)), allow_nan=False)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for item in pool.map(point, tasks[1:]):
            records.append(item); print(json.dumps(item), flush=True)
            atomic_json_write(request_path.parent/'progress.json',
                dict(host=host, completed=records, total=len(jobs)), allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

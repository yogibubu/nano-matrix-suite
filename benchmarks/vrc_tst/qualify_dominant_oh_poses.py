"""Qualify ten frozen O-H pilot poses against the original electronic protocol."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np

from fit_contact_windows import archive_poses
from pilot_regularity_flux_case import prepare_context
from two_molecular_reactions import host_identity


def load(path):
    return json.loads(Path(path).read_text())


def prepare(root, integration, archive, out):
    from matrix_core import atomic_json_write, sha256_file

    host = host_identity()
    stratified = root/'archived_stratified_4A'
    pilot = stratified/'selection_pilot'
    saved = load(pilot/'identity.json')
    context = prepare_context(root, integration, root/'archived_extended_ch_windows/model.json',
                              False, pilot, pilot_power=saved['power'],
                              stratified_surfaces=saved['stratified_surfaces'])
    i = saved['radii_angstrom'].index(4.)
    t = saved['temperatures_kelvin'].index(200.)
    xyz, owners, _, reference, _ = archive_poses(context, pilot, i)
    facet_groups = load(root/'archived_separate_channels/fit.json')['channel_facets']
    indices = np.flatnonzero(np.asarray(facet_groups)[owners] == 0)
    selected = indices[np.argsort(-reference[indices, t], kind='stable')[:10]]
    if len(selected) != 10 or np.min(reference[selected, t]) <= 0:
        raise ValueError('Ten positive O-H quadrature contributions are required')
    source = archive/'angular-acquisition'
    archived = load(source/'request.json')
    chart = context['reference'].parent.chart
    lengths = context['reference'].parent.residual.lengths
    seeds = []
    for job in archived['jobs']:
        packet = source/'jobs'/job['id']/'qualified/result.json'
        checkpoint = packet.parent/'reference.chk'
        if packet.is_file() and checkpoint.is_file():
            geometry = np.array(load(packet)['input']['coordinates_angstrom'])
            seeds.append((job, checkpoint, geometry))
    if not seeds:
        raise RuntimeError('No frozen qualified orbital seed found')
    seed_features = chart.features(np.array([s[2] for s in seeds]))/lengths
    pose_features = chart.features(xyz[selected])/lengths
    fragment = np.asarray(context['binding'].fragment_atoms[0])-1
    jobs = []
    for rank, (idx, descriptor) in enumerate(zip(selected, pose_features, strict=True), 1):
        template, checkpoint, geom = seeds[np.argmin(np.linalg.norm(seed_features-descriptor, axis=1))]
        fields = ('atoms','basis','charge','multiplicity','active_orbitals','active_electrons',
                  'ontop_functional','grids_level')
        # Rigidly align the frozen pose to the archived orbital seed frame.
        a, b = xyz[idx, fragment], geom[fragment]
        u, _, vt = np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
        proper = np.diag([1., 1., np.linalg.det(u@vt)])
        aligned = (xyz[idx]-a.mean(0))@(u@proper@vt)+b.mean(0)
        jobs.append(dict({k: template[k] for k in fields}, id=f'oh4a_200k_{rank:02d}',
                         coordinates_angstrom=aligned.tolist(), pilot_geometry=xyz[idx].tolist(),
                         pilot_row=int(idx), source_checkpoint=str(checkpoint),
                         source_checkpoint_sha256=sha256_file(checkpoint),
                         pilot_reference_flux=float(reference[idx,t])))
    request = dict(host=host, frozen_pilot_sha256=sha256_file(pilot/'identity.json'),
                   pilot_flux_sha256=sha256_file(pilot/f'surface_{i:02d}.npz'),
                   reference_sha256=context['info']['reference_sha256'],
                   degenerate_fragment_reference=archived['degenerate_fragment_reference'],
                   new_geometries=10, jobs=jobs, selected_fraction=float(
                       reference[selected,t].sum()/reference[indices,t].sum()))
    out.mkdir(parents=True, exist_ok=True)
    target = out/'request.json'
    if target.exists() and load(target) != request:
        raise ValueError('Existing ten-pose request has changed')
    atomic_json_write(target, request, allow_nan=False)
    print(json.dumps({k:v for k,v in request.items() if k != 'jobs'}), flush=True)


def electronic(task):
    """Use the archived same-method initialisation and native root/force gate."""
    from contextlib import redirect_stdout, redirect_stderr
    from matrix_architect.reference_gate import run_single_hole_reference_protocol
    from matrix_core import atomic_json_write, sha256_file
    from matrix_pyscf.mcpdft_points import prepare_mcpdft_reference
    from pyscf import lib

    out, request, job = task
    host = host_identity()
    if host != request['host']:
        raise RuntimeError('Electronic request host changed')
    work = out/job['id']
    initial = work/'initial'
    initial.mkdir(parents=True, exist_ok=True)
    checkpoint = initial/'reference.chk'
    packet_path = initial/'result.json'
    reference = Path(job['source_checkpoint'])
    if sha256_file(reference) != job['source_checkpoint_sha256']:
        raise ValueError('Archived orbital seed changed')
    if (work/'complete.json').exists():
        return job['id']
    with (work/'electronic.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
        lib.num_threads(3)
        if not packet_path.exists():
            if not checkpoint.exists():
                shutil.copy2(reference, checkpoint)
            mc, metadata = prepare_mcpdft_reference(
                job['atoms'], job['coordinates_angstrom'], basis=job['basis'], charge=job['charge'],
                multiplicity=job['multiplicity'], active_orbitals=job['active_orbitals'],
                active_electrons=job['active_electrons'], ontop_functional=job['ontop_functional'],
                processors=3, memory_mb=12000, grids_level=job['grids_level'], checkpoint=checkpoint)
            mc.chkfile = str(checkpoint)
            mc.max_cycle_macro = 80
            mc.kernel(mo_coeff=mc._scf.mo_coeff)
            if not mc.converged:
                raise RuntimeError('Initial CASSCF reference did not converge')
            mf = mc._scf
            lib.chkfile.save(str(checkpoint), 'scf', dict(e_tot=mf.e_tot, mo_coeff=np.asarray(mf.mo_coeff),
                mo_occ=np.asarray(mf.mo_occ), mo_energy=np.asarray(mf.mo_energy)))
            for key, value in dict(ncore=mc.ncore, ncas=mc.ncas, nelecas=mc.nelecas,
                mo_coeff=np.asarray(mc.mo_coeff), ci=np.asarray(mc.ci),
                casdm1=mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas)).items():
                lib.chkfile.save(str(checkpoint), 'mcscf/'+key, value)
            lib.chkfile.save(str(checkpoint), 'pdft/e_mcscf', float(mc.e_mcscf))
            lib.chkfile.save(str(checkpoint), 'pdft/mo_coeff', np.asarray(mc.mo_coeff))
            atomic_json_write(packet_path, dict(input=job, result=dict(metadata,
                energy_pdft_hartree=float(mc.e_tot), energy_casscf_hartree=float(mc.e_mcscf),
                scf_converged=bool(mf.converged), casscf_converged=bool(mc.converged),
                initialization_only=True, gradient_response_converged=False)), allow_nan=False)
        elif load(packet_path)['input'] != job:
            raise ValueError('Initial checkpoint input differs from frozen pose')
        qualification = work/'qualification_request.json'
        record = dict(schema='matrix.architect.single_hole_reference_request.v1',
            compute_host=host['fqdn'], processors=3, output_directory=str(work/'qualified'),
            job=dict(id=job['id'], role='retained', source_result=str(packet_path),
                source_checkpoint=str(checkpoint), result_sha256=sha256_file(packet_path),
                checkpoint_sha256=sha256_file(checkpoint),
                degenerate_fragment_reference=request['degenerate_fragment_reference'],
                single_hole_multistart=dict(angles=[float(np.pi/4), float(np.pi/2), float(3*np.pi/4)],
                                            maximum_cycles=80)))
        if qualification.exists() and load(qualification) != record:
            raise ValueError('Qualification inputs changed')
        atomic_json_write(qualification, record, allow_nan=False)
        evidence = run_single_hole_reference_protocol(qualification)
        atomic_json_write(work/'complete.json', evidence, allow_nan=False)
    return job['id']


def run(out):
    request = load(out/'request.json')
    if request['new_geometries'] != 10 or len(request['jobs']) != 10:
        raise ValueError('This request authorizes exactly ten nuclear geometries')
    tasks = [(out, request, job) for job in request['jobs']]
    errors = []
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context('spawn')) as pool:
        queued = {pool.submit(electronic, task):task[2]['id'] for task in tasks}
        for future in as_completed(queued):
            try:
                print('QUALIFIED', future.result(), flush=True)
            except Exception as exc:
                errors.append((queued[future], str(exc)))
                print('FAILED', errors[-1], flush=True)
    if errors:
        raise RuntimeError(f'{len(errors)} points require recovery before comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--integration', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    prepare(args.root.resolve(), args.integration.resolve(), args.archive.resolve(), args.output.resolve())
    if not args.prepare_only:
        run(args.output.resolve())

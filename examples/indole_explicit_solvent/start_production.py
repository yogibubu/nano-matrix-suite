"""Start a separate KEYMAKER production segment from completed equilibration."""
from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
from matrix_mifune import RigidBodyState, validate_rigid_body_restart
from matrix_mifune.monitoring import analyze_checkpoint_ensemble
from matrix_cypher.solvent import (
    homothetic_density_profile, solute_solvent_distance_descriptors,
    solute_solvent_hydrogen_bond_fingerprints,
)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
from keymaker_engine import build_engine
from prepare import sha, atomic_json


def verify_host():
    host = platform.node()
    if platform.system() == 'Darwin':
        model = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
        if model != 'Mac15,14':
            raise RuntimeError('Production is restricted to the verified Mac Studio')
    elif host != 'oracle.sns.it':
        raise RuntimeError('Production is restricted to Oracle or Mac Studio')
    return host


def prepare(source, output, production_ps, *, acceptors=(), donors=((0,9),)):
    """Record existing-owner diagnostics and copy the complete restart once."""
    evidence = dict(schema='matrix.indole.production_handoff.v1',
                    status='EQUILIBRATION_SEGMENT_AND_DIAGNOSTICS_COMPLETE',
                    source_directory=str(source), production_ps_per_replica=production_ps,
                    solute_acceptor_sites=list(acceptors), solute_donor_pairs=[list(p) for p in donors],
                    diagnostics_owners=dict(thermal=inspect.getsourcefile(analyze_checkpoint_ensemble),
                        solvent=inspect.getsourcefile(solute_solvent_distance_descriptors)), replicas=[])
    source_jobs = json.loads((source/'jobs.json').read_text())
    for job in source_jobs['jobs']:
        replica = job['replica']; src = source/f'replica_{replica}'
        folder = output/f'replica_{replica}'; folder.mkdir(exist_ok=False)
        request = json.loads((src/'request.json').read_text())
        assert request['phase'] == 'equilibration'
        checkpoint = src/'mifune-checkpoint.json'; before = sha(checkpoint)
        saved = json.loads(checkpoint.read_text()); start = saved['completed_steps']
        assert start == request['parameters']['steps'] == 200000
        assert saved['state']['step'] == start
        config = json.loads((src/'engines.json').read_text())
        settings = config['engines']['MIFUNE']['settings']
        factory = config['engines']['MIFUNE'].get('factory', 'keymaker_engine:build_engine')
        module, function = factory.split(':')
        engine = getattr(importlib.import_module(module), function)(settings)
        state = RigidBodyState.from_state_dict(saved['state'])
        # Validate, but retain the original cached force and every state bit.
        validate_rigid_body_restart(state, engine)
        assert not state.mobile_bodies[0]
        np.testing.assert_array_equal(state.angular_momenta_atomic[0], np.zeros(3))
        np.testing.assert_array_equal(state.linear_velocities_bohr_per_atomic_time[0], np.zeros(3))
        trajectory = src/'mifune-trajectory.npz'
        with np.load(trajectory, allow_pickle=False) as data:
            assert str(data['schema']) == 'matrix.keymaker.mifune_rigid_trajectory.v1'
            steps = data['sample_steps']; assert len(steps) == 1000 and steps[-1] == start
            np.testing.assert_array_equal(steps, np.arange(200, start+1, 200))
            xyz = data['frames_bohr']/ANGSTROM_TO_BOHR
            energy = data['potential_energy_hartree'].copy()
        n = settings['water_count']; ncore = len(state.atomic_coordinates_bohr())-3*n
        assert xyz.shape == (1000, ncore+3*n, 3)
        fixed = state.atomic_coordinates_bohr()[:ncore]/ANGSTROM_TO_BOHR
        np.testing.assert_array_equal(xyz[:,:ncore], np.broadcast_to(fixed, xyz[:,:ncore].shape))
        water = xyz[:,ncore:].reshape(len(xyz), n, 3, 3)
        axes = np.array(settings['axes_angstrom'])
        radius = float(np.max(np.linalg.norm(water/axes, axis=-1)))
        assert radius < 1.
        # Default indole sites are unchanged; pyridine uses N(0) as an acceptor.
        descriptors = solute_solvent_distance_descriptors(fixed, water, solute_sites=[0])
        hbond = solute_solvent_hydrogen_bond_fingerprints(fixed, water,
            solute_acceptor_sites=tuple(acceptors), solute_donor_pairs=tuple(donors))
        rho, density = homothetic_density_profile(water[:,:,0], axes)
        records = [json.loads(line.split(' ',1)[1]) for line in (src/'run.log').read_text().splitlines()
                   if line.startswith('MATRIX_PROGRESS')]
        records = [r for r in records if r['current'] <= start]
        unique = {r['current']:r for r in records}
        records = [unique[k] for k in sorted(unique)]
        temperature = np.array([r['temperature_kelvin'] for r in records])
        sample_energy = np.array([r['potential_energy'] for r in records])*627.5094740631/n
        monitor_input = folder/'equilibration_monitor_input.npz'
        np.savez_compressed(monitor_input, sample_temperature_kelvin=temperature,
                            sample_energy_kcal_per_mol=sample_energy)
        # Energies have already been normalized per water for unequal bath sizes.
        diagnostics = analyze_checkpoint_ensemble([monitor_input],
            target_temperature_kelvin=300., particle_count=1).to_dict()
        np.savez_compressed(folder/'equilibration_solvent_diagnostics.npz',
            nearest_oxygen_to_N_angstrom=descriptors,
            **{('donated_hbonds' if not acceptors else 'solute_hbonds'):hbond.counts},
            homothetic_rho=rho, oxygen_density_angstrom3=density)
        delta_steps_float = production_ps*1000/request['parameters']['timestep_femtosecond']
        delta_steps = round(delta_steps_float)
        assert delta_steps > 0 and abs(delta_steps-delta_steps_float) < 1.e-8
        assert delta_steps % request['parameters']['sample_every'] == 0
        request = deepcopy(request)
        request.update(phase='production', production_start_step=start,
            production_steps=delta_steps, production_ps_per_replica=production_ps,
            equilibration_evidence_file=str(output/'equilibration_evidence.json'))
        request['parameters']['steps'] = start+delta_steps
        for name in ['solute.xyz','water.xyz']:
            shutil.copy2(src/name, folder/name)
        for molecule, name in zip(request['molecules'], ['solute.xyz','water.xyz']):
            molecule['xyz_path'] = str(folder/name)
        assert sha(checkpoint) == before
        shutil.copy2(checkpoint, folder/'mifune-checkpoint.json')
        assert sha(folder/'mifune-checkpoint.json') == before
        np.savez_compressed(folder/'mifune-trajectory.npz',
            schema=np.asarray('matrix.keymaker.mifune_rigid_trajectory.v1'),
            boundary_signature=np.asarray(saved['boundary_signature']),
            frames_bohr=np.empty((0,ncore+3*n,3)), potential_energy_hartree=np.empty(0),
            sample_steps=np.empty(0,dtype=np.int64))
        atomic_json(folder/'engines.json', config)
        atomic_json(folder/'request.json', request)
        evidence['replicas'].append(dict(replica=replica, checkpoint=str(checkpoint),
            checkpoint_sha256=before, trajectory=str(trajectory), trajectory_sha256=sha(trajectory),
            completed_equilibration_ps=100., production_start_step=start, water_count=n,
            boundary_signature=saved['boundary_signature'], qualification_sha256=request['qualification_sha256'],
            temperature_mean_last_50_ps_K=float(np.mean([r['temperature_kelvin'] for r in records if r['current']>100000])),
            energy_quarter_means_kcal_mol_per_water=[float(np.mean(z)*627.5094740631/n) for z in np.array_split(energy,4)],
            N_oxygen_distance_quarter_means_angstrom=[np.mean(z,axis=0).tolist() for z in np.array_split(descriptors,4)],
            **{('NH_donated_hbond_quarter_means' if not acceptors else 'solute_hbond_quarter_means'):
               [np.mean(z,axis=0).tolist() for z in np.array_split(hbond.counts,4)]},
            maximum_water_scaled_radius=radius, normalized_energy_monitoring=diagnostics,
            solute_fixed=True, restart_validated=True, full_state_copied_byte_for_byte=True))
    atomic_json(output/'equilibration_evidence.json', evidence)
    for record in evidence['replicas']:
        path = output/f"replica_{record['replica']}"/'request.json'
        request = json.loads(path.read_text())
        request['equilibration_evidence_sha256'] = sha(output/'equilibration_evidence.json')
        atomic_json(path, request)
    return evidence


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--production-ps',type=float,default=100.);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--solute-acceptors',type=int,nargs='*',default=[])
    p.add_argument('--solute-donors',nargs='*',default=['0:9'],help='donor:hydrogen pairs; empty for pyridine')
    p.add_argument('--launch',action='store_true');a=p.parse_args();host=verify_host()
    acceptors=tuple(a.solute_acceptors);donors=tuple(tuple(map(int,pair.split(':'))) for pair in a.solute_donors)
    source=a.source.resolve();output=a.output.resolve()
    if not output.exists():
        output.mkdir(parents=True);evidence=prepare(source,output,a.production_ps,acceptors=acceptors,donors=donors)
    else:
        evidence=json.loads((output/'equilibration_evidence.json').read_text())
        assert evidence['source_directory']==str(source)
        assert evidence['production_ps_per_replica']==a.production_ps
        assert evidence.get('solute_acceptor_sites',[])==list(acceptors)
        assert evidence.get('solute_donor_pairs',[[0,9]])==[list(p) for p in donors]
    if not a.launch:
        print(json.dumps(evidence,indent=2));return
    if (output/'jobs.json').exists():raise RuntimeError('Production already launched; inspect existing jobs')
    jobs=[]
    for r in evidence['replicas']:
        folder=output/f"replica_{r['replica']}";request=json.loads((folder/'request.json').read_text())
        assert request['equilibration_evidence_sha256']==sha(output/'equilibration_evidence.json')
        assert sha(folder/'mifune-checkpoint.json')==r['checkpoint_sha256']
        env=dict(os.environ,MATRIX_KEYMAKER_ENGINE_CONFIG=str(folder/'engines.json'),
                 OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        cmd=[sys.executable,'-m','matrix_gui.owner_engines.owner_bridge','mifune',str(folder/'request.json')]
        with (folder/'run.log').open('ab') as log:
            job=subprocess.Popen(cmd,env=env,cwd=Path(__file__).resolve().parent,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(replica=r['replica'],pid=job.pid,command=cmd,log=str(folder/'run.log')))
    atomic_json(output/'jobs.json',dict(status='PRODUCTION_LAUNCHED_NOT_COMPLETED',host=host,
        phase='production',production_ps_per_replica=a.production_ps,source=str(source),
        source_evidence_sha256=sha(output/'equilibration_evidence.json'),launcher_sha256=sha(__file__),jobs=jobs))
    print(output/'jobs.json')


if __name__=='__main__':main()

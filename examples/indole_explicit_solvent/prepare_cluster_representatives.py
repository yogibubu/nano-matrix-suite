"""KEYMAKER local-hydration clustering and sampled indole reference export."""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

import numpy as np
from matrix_cypher.solvent import (
    FastClusteringConfig, estimate_phase_space_threshold, cluster_replica_convergence,
    solute_solvent_distance_descriptors, solute_solvent_radial_shell_membership,
    solute_solvent_hydrogen_bond_fingerprints,
)
from matrix_seraph.solution_protocol import run_solution_protocol
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters
from prepare import sha, atomic_json


def xyz_file(path, elements, coordinates, title):
    with path.open('w') as stream:
        stream.write(f'{len(elements)}\n{title}\n')
        for element, row in zip(elements, coordinates, strict=True):
            stream.write(f'{element:2s} {row[0]: .12f} {row[1]: .12f} {row[2]: .12f}\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('runtime',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    assert platform.system()=='Darwin' and subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    runtime=a.runtime.resolve();out=a.output.resolve();out.mkdir(exist_ok=True,parents=True)
    if (out/'representatives.json').exists():raise RuntimeError('Completed preparation exists; inspect and reuse it')
    prod=runtime/'keymaker_production_20261224';prep=json.loads((runtime/'final_prepared/prepared.json').read_text())
    params=json.loads((runtime/'parameter_audit.json').read_text());elements=[x['element'] for x in params['solute_atoms']]
    heavy=[i for i,e in enumerate(elements) if e!='H'];axes=np.array(prep['ellipsoid_semiaxes_angstrom'])
    batches={};descriptor=[];hb=[];qn=[];frame_ids=[];frame_map=[];sources=[];memberships={};offset=0;fixed=None
    for replica in range(1,5):
        folder=prod/f'replica_{replica}';path=folder/'mifune-trajectory.npz';request=json.loads((folder/'request.json').read_text())
        assert request['phase']=='production';start=request['production_start_step'];end=request['parameters']['steps']
        assert json.loads((folder/'mifune-checkpoint.json').read_text())['completed_steps']==end
        digest=sha(path)
        with np.load(path,allow_pickle=False) as data:
            steps=data['sample_steps'].copy();x=data['frames_bohr']/ANGSTROM_TO_BOHR
        assert len(x)==1000;np.testing.assert_array_equal(steps,np.arange(start+200,end+1,200))
        if fixed is None:fixed=x[0,:16].copy()
        np.testing.assert_array_equal(x[:,:16],np.broadcast_to(fixed,x[:,:16].shape))
        water=x[:,16:].reshape(len(x),-1,3,3)
        d=solute_solvent_distance_descriptors(fixed,water,solute_sites=tuple(range(16)),neighbors_per_site=6)
        h=solute_solvent_hydrogen_bond_fingerprints(fixed,water,solute_acceptor_sites=(),solute_donor_pairs=((0,9),)).counts
        q=solute_solvent_radial_shell_membership(fixed,water,maximum_distance_angstrom=3.5,
                                                solute_sites=heavy,solvent_sites=(0,))
        assert np.isfinite(d).all() and q.any(axis=1).all()
        batches[replica]=x;memberships[replica]=q;descriptor.append(d);hb.append(h);qn.append(q.sum(axis=1))
        for i,step in enumerate(steps):
            fid=f'replica-{replica}:step-{int(step)}';frame_ids.append(fid)
            frame_map.append(dict(frame_id=fid,replica=replica,local_index=i,global_step=int(step)))
        sources.append(dict(replica=replica,trajectory=str(path),trajectory_sha256=digest,frames=len(x),
                            production_start_step=start,end_step=end,water_count=water.shape[1],offset=offset))
        offset+=len(x)
    descriptor=np.concatenate(descriptor);hb=np.concatenate(hb);qn=np.concatenate(qn)
    policy=FastClusteringConfig();estimate=estimate_phase_space_threshold(descriptor,config=policy)
    atomic_json(out/'threshold.json',estimate)
    source_digest=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    environment=dict(ellipsoid_semiaxes_angstrom=axes.tolist(),ellipsoid_center_angstrom=[0.,0.,0.],
        ellipsoid_orientation=np.eye(3).tolist(),first_shell_quantum=True,solvent='TIP3P-FB',
        quantum_shell_rule='water oxygen <=3.5 angstrom from any indole heavy atom',
        quantum_region_signature_policy='First shell chosen on each sampled representative; no within-group QM/PMM assembly',reference_scope='electronic_solvent_shift_only')
    payload=dict(schema='matrix.cypher.solution_spectroscopy_request.v1',stage='prepare',scenario='rigid_water',
        temperature_K=300.,environment=environment,clustering=dict(rms_threshold=estimate['threshold'],seed=policy.random_seed),
        conformers=[dict(id='indole_fixed',probability=1.,descriptors=descriptor.tolist(),frame_ids=frame_ids,
            conditional_frame_probabilities=np.full(len(descriptor),1./len(descriptor)).tolist(),
            hydrogen_bond_signatures=hb.tolist(),quantum_region_signatures=['representative_first_shell_3p5A']*len(qn),quantum_water_counts_per_frame=qn.tolist(),
            sampling=dict(sampler='MD',source_sha256=source_digest,temperature_K=300.,source_replicas=sources))])
    request=dict(schema='matrix.seraph.solution_protocol_request.v1',stage='prepare',payload=payload)
    # User-requested coarse graining: preserve HB classes and find 5--7
    # geometric groups using the SAME CYPHER threshold clustering owner.
    # The QM shell is selected on the representative after clustering.
    trace=[];threshold=float(estimate['threshold']);low=None;high=None;result=None
    for attempt in range(24):
        request['payload']['clustering']['rms_threshold']=threshold
        candidate=run_solution_protocol(request);count=len(candidate['result']['groups'])
        trace.append(dict(threshold_angstrom=threshold,cluster_count=count))
        if 5<=count<=7:
            result=candidate;break
        if count>7:low=threshold
        else:high=threshold
        if low is not None and high is not None:threshold=.5*(low+high)
        elif high is None:threshold*=2**.5
        else:threshold/=2**.5
    atomic_json(out/'threshold_search.json',dict(target_cluster_range=[5,7],trace=trace,
        rule='Increase descriptor RMS cutoff; bracket/bisect a cutoff yielding the user-requested coarse cluster budget',
        reference_scope='Electronic solvent shifts; no common within-group QM basis or PMM operator is asserted'))
    if result is None:raise RuntimeError('No 5--7 group cutoff found in the declared search')
    atomic_json(out/'keymaker_request.json',request)
    atomic_json(out/'keymaker_result.json',result)
    plan=result['result'];index={fid:i for i,fid in enumerate(frame_ids)};labels=np.full(len(descriptor),-1,dtype=int)
    records=[];dest=out/'representatives';dest.mkdir(exist_ok=True)
    xyz_file(out/'vacuum_indole.xyz',elements,fixed,'Common fixed indole geometry; vacuum counterpart of every representative')
    common_qm_count=max(int(qn[index[g['representative_frame_id']]]) for g in plan['groups'])
    environment['quantum_shell_rule']=f'{common_qm_count} nearest whole waters ranked by oxygen distance to indole heavy atoms'
    environment['quantum_water_count']=common_qm_count
    for number,group in enumerate(plan['groups'],1):
        member=np.array([index[fid] for fid in group['frame_ids']]);assert np.all(labels[member]<0);labels[member]=number-1
        rep=index[group['representative_frame_id']];row=frame_map[rep];replica=row['replica'];local=row['local_index']
        # Recheck the scientific owner's nearest-to-centroid snapshot choice.
        center=np.mean(descriptor[member],axis=0);distance=np.mean((descriptor[member]-center)**2,axis=1)
        assert rep==member[int(np.argmin(distance))]
        assert len(np.unique(hb[member],axis=0))==1
        assert abs(group['probability']-len(member)/len(descriptor))<1e-14
        x=batches[replica][local];water=x[16:].reshape(-1,3,3);radial_mask=memberships[replica][local]
        distances=np.linalg.norm(water[:,0,None,:]-fixed[None,heavy,:],axis=2).min(axis=1)
        qmask=np.zeros(len(water),dtype=bool)
        qmask[np.argsort(distances,kind='stable')[:common_qm_count]]=True
        assert np.all(qmask[radial_mask])
        qwaters=np.flatnonzero(qmask);outer=np.flatnonzero(~qmask);qm=np.vstack([fixed,water[qmask].reshape(-1,3)])
        atom_map=list(range(16))+[16+3*int(w)+site for w in qwaters for site in range(3)]
        tag=f'C{number:03d}';folder=dest/tag;folder.mkdir(exist_ok=False)
        xyz_file(folder/'full_environment.xyz',elements+['O','H','H']*len(water),x,f'{tag}; source {group["representative_frame_id"]}')
        xyz_file(folder/'qm_region.xyz',elements+['O','H','H']*len(qwaters),qm,f'{tag}; indole plus complete first-shell waters')
        charges=np.tile(tip3p_fb_parameters().charges_e,len(outer));coords=water[outer].reshape(-1,3)
        with (folder/'outer_charges.pc').open('w') as stream:
            stream.write(f'{len(charges)}\n')
            for charge,c in zip(charges,coords,strict=True):stream.write(f'{charge:.14f} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}\n')
        assert abs(charges.sum())<1.e-10
        record=dict(id=tag,group_id=group['id'],probability=group['probability'],member_count=len(member),
            representative_frame=group['representative_frame_id'],replica=replica,local_index=local,global_step=row['global_step'],
            qm_water_count=int(qmask.sum()),member_radial_3p5A_water_count_range=[int(qn[member].min()),int(qn[member].max())],NH_donated_hbonds=int(hb[rep,0]),qm_water_indices_zero_based=qwaters.tolist(),
            qm_atom_indices_in_full_frame_zero_based=atom_map,outer_water_indices_zero_based=outer.tolist(),
            population_by_replica=[int(sum(frame_map[j]['replica']==r for j in member)) for r in range(1,5)],
            files=dict(full=str(folder/'full_environment.xyz'),qm=str(folder/'qm_region.xyz'),charges=str(folder/'outer_charges.pc')),
            boundary=environment,source_trajectory_sha256=sources[replica-1]['trajectory_sha256'],
            electronic_status='PREPARED_GEOMETRY_AND_EMBEDDING_NOT_CALCULATED')
        atomic_json(folder/'reference.json',record);records.append(record)
    assert np.all(labels>=0) and sum(r['member_count'] for r in records)==4000
    assert abs(sum(r['probability'] for r in records)-1.)<1.e-12
    np.savez_compressed(out/'cluster_data.npz',descriptors=descriptor,frame_labels=labels,representative_indices=[index[r['representative_frame']] for r in records],
        radial_3p5A_water_counts=qn,common_QM_water_count=common_qm_count,hydrogen_bond_counts=hb,frame_ids=np.array(frame_ids),**{f'radial_3p5A_membership_replica_{r}':q for r,q in memberships.items()})
    convergence=cluster_replica_convergence(SimpleNamespace(frame_labels=labels),[r['replica'] for r in frame_map])
    atomic_json(out/'replica_populations.json',convergence)
    with (out/'populations.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['cluster','population','frames','replica','global_step','QM_waters','NH_hbonds'])
        for r in records:writer.writerow([r['id'],r['probability'],r['member_count'],r['replica'],r['global_step'],r['qm_water_count'],r['NH_donated_hbonds']])
    for s in sources:assert sha(s['trajectory'])==s['trajectory_sha256']
    atomic_json(out/'representatives.json',dict(status='PREPARED_NOT_ELECTRONICALLY_CALCULATED',protocol_id=plan['protocol_id'],
        groups=records,frame_count=4000,descriptor_dimension=descriptor.shape[1],threshold=dict(automatic_start=estimate,selected_descriptor_rms_angstrom=threshold,target_cluster_range=[5,7]),
        keymaker_plan_sha256=plan['plan_sha256'],sources=sources,
        coordinate_unit='angstrom',charge_unit='elementary_charge',charge_model='Unchanged native TIP3P-FB point charges',
        producers=dict(keymaker=sha(inspect.getsourcefile(run_solution_protocol)),cypher=sha(inspect.getsourcefile(estimate_phase_space_threshold))),
        sampling_weights='Equal frames, equal-length replicas; population is member count / 4000',
        scientific_checks=dict(all_frames_assigned_once=True,weights_sum_to_one=True,real_sampled_representatives=True,
            representative_nearest_descriptor_mean=True,hard_HB_partitions=True,QM_region_selected_on_each_representative=True,equal_QM_water_counts=True,QM_outer_charge_regions_disjoint=True)))
    atomic_json(out/'solvent_shift_handoff.json',dict(status='GEOMETRY_AND_EMBEDDING_PREPARED_NO_QM_LAUNCH',
        centroid_count=len(records),shared_vacuum_geometry=str(out/'vacuum_indole.xyz'),
        model='Accurate MC-DFT vacuum excitation plus matched lower-level explicit-solvent-minus-vacuum increment',
        observables=['Lb vertical energy','La vertical energy','La-Lb separation'],
        solute_policy='Fixed common indole geometry; no solute optimization',
        environment=environment,static_dielectric=78.4,optical_dielectric=1.78,
        requirements=['One declared electronic model and basis for both sides of each shift',
            'Solute-character state assignment; root energy order is not state identity',
            'First-shell QM water charges removed from the MM embedding',
            'Nonequilibrium outer response with the recorded ellipsoid; no second PCM shift added',
            'Electronic acquisition settings and finite calculation budget approved before launch'],
        existing_EPOC_JSON_owner_scope='The registered prototype caps TD/SCF at 80 AOs and degree two; these indole clusters require a separately qualified production producer',
        representative_records=[str(dest/r['id']/'reference.json') for r in records]))
    print(json.dumps(dict(status='PASS',frames=4000,clusters=len(records),threshold_angstrom=threshold,
        qm_water_range=[int(qn.min()),int(qn.max())],largest_populations=[r['probability'] for r in records[:10]])),flush=True)


if __name__=='__main__':main()

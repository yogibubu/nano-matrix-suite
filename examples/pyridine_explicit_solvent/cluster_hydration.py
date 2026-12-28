"""Reduce completed pyridine MD with the established KeyMaker/CYPHER owner.

This structural stage exports sampled references without selecting a QM region
or launching electronic calculations.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
from types import SimpleNamespace

import numpy as np
from matrix_cypher.solvent import (
    FastClusteringConfig, estimate_phase_space_threshold, cluster_phase_space,
    cluster_replica_convergence, solute_solvent_distance_descriptors,
    solute_solvent_hydrogen_bond_fingerprints, solute_solvent_hydrogen_bond_membership,
    solute_solvent_radial_shell_membership,
)
from matrix_seraph.solution_protocol import run_solution_protocol
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def write_xyz(path, elements, coordinates, title):
    rows=[str(len(elements)),title]
    rows.extend(f'{e:2s} {x[0]: .12f} {x[1]: .12f} {x[2]: .12f}'
                for e,x in zip(elements,coordinates,strict=True))
    path.write_text('\n'.join(rows)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--indole-reference',type=Path,required=True)
    parser.add_argument('--hb-classes-4',action='store_true',
        help='user-approved classes 0, 1, 2 and at least 3 nitrogen hydrogen bonds')
    parser.add_argument('--previous-clusters',type=Path,
        help='preserved seven-cluster analysis to replay before applying the four-class rule')
    a=parser.parse_args()
    if platform.system()!='Darwin' or subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()!='Mac15,14':
        raise RuntimeError('Clustering must run on the verified Mac Studio')
    root=a.runtime.resolve();out=a.output.resolve()
    if out.exists():raise RuntimeError('Preserve existing analysis; do not overwrite it')
    out.mkdir(parents=True)
    # Replay the demonstrated KeyMaker procedure before applying its unchanged
    # clustering kernel to the complementary N-acceptor solute.
    old=a.indole_reference.resolve()
    replay=run_solution_protocol(json.loads((old/'keymaker_request.json').read_text()))
    previous=json.loads((old/'keymaker_result.json').read_text())
    if replay!=previous:raise RuntimeError('Established indole protocol replay differs')
    write_json(out/'indole_reference_replay.json',dict(status='PASS',
        request_sha256=sha(old/'keymaker_request.json'),result_sha256=sha(old/'keymaker_result.json'),
        complete_owner_result_identical=True))
    prep=json.loads((root/'prepared/prepared.json').read_text())
    parameters=json.loads((root/'parameters.json').read_text())
    elements=[row['element'] for row in parameters['solute_atoms']]
    ncore=len(elements)
    if ncore!=11 or elements[0]!='N':raise ValueError('Published physical pyridine atom ordering required')
    heavy=[i for i,e in enumerate(elements) if e!='H']
    axes=np.asarray(prep['ellipsoid_semiaxes_angstrom'])
    batches={};descriptors=[];signatures=[];radial_counts=[];frames=[];sources=[];fixed=None
    for replica in range(1,5):
        folder=root/'keymaker_production'/f'replica_{replica}'
        request=json.loads((folder/'request.json').read_text())
        checkpoint=json.loads((folder/'mifune-checkpoint.json').read_text())
        start=request['production_start_step'];end=request['parameters']['steps']
        assert request['phase']=='production' and checkpoint['completed_steps']==end==400000
        path=folder/'mifune-trajectory.npz';digest=sha(path)
        with np.load(path,allow_pickle=False) as data:
            assert str(data['schema'])=='matrix.keymaker.mifune_rigid_trajectory.v1'
            xyz=data['frames_bohr']/ANGSTROM_TO_BOHR;steps=data['sample_steps'].copy()
        assert len(xyz)==1000
        np.testing.assert_array_equal(steps,np.arange(start+200,end+1,200))
        if fixed is None:fixed=xyz[0,:ncore].copy()
        np.testing.assert_array_equal(xyz[:,:ncore],np.broadcast_to(fixed,xyz[:,:ncore].shape))
        water=xyz[:,ncore:].reshape(len(xyz),-1,3,3)
        assert water.shape[1]==prep['replicas'][replica-1]['water_count']
        assert np.max(np.sum((water/axes)**2,axis=-1))<=1+1e-8
        distances=np.linalg.norm(water[:,:,1:]-water[:,:,:1],axis=-1)
        np.testing.assert_allclose(distances,np.full_like(distances,distances[0,0,0]),atol=1e-8,rtol=0)
        d=solute_solvent_distance_descriptors(fixed,water,
            solute_sites=tuple(range(ncore)),neighbors_per_site=6)
        h=solute_solvent_hydrogen_bond_fingerprints(fixed,water,
            solute_acceptor_sites=(0,),solute_donor_pairs=()).counts
        radial=solute_solvent_radial_shell_membership(fixed,water,
            maximum_distance_angstrom=3.5,solute_sites=heavy,solvent_sites=(0,))
        batches[replica]=xyz;descriptors.append(d);signatures.append(h);radial_counts.append(radial.sum(axis=1))
        frames.extend(dict(id=f'replica-{replica}:step-{int(s)}',replica=replica,local_index=i,global_step=int(s))
                      for i,s in enumerate(steps))
        sources.append(dict(replica=replica,path=str(path),sha256=digest,frames=len(xyz),
                            water_count=water.shape[1],production_start_step=start,end_step=end))
    descriptor=np.concatenate(descriptors);hb=np.concatenate(signatures);radial=np.concatenate(radial_counts)
    assert descriptor.shape==(4000,66) and hb.shape==(4000,1)
    policy=FastClusteringConfig();estimate=estimate_phase_space_threshold(descriptor,config=policy)
    if a.hb_classes_4:
        if a.previous_clusters is None:raise ValueError('Replay the preserved seven-cluster reference first')
        previous_root=a.previous_clusters.resolve()
        old_report=json.loads((previous_root/'representatives.json').read_text())
        with np.load(previous_root/'cluster_data.npz',allow_pickle=False) as data:
            np.testing.assert_array_equal(descriptor,data['descriptors'])
            np.testing.assert_array_equal(hb,data['hydrogen_bond_counts'])
            old_result=cluster_phase_space(descriptor,partition_signatures=hb,
                geometric_rms_threshold=old_report['threshold_angstrom'],config=policy)
            np.testing.assert_array_equal(old_result.frame_labels,data['frame_labels'])
            np.testing.assert_array_equal(old_result.representative_frame_indices,data['representative_indices'])
        write_json(out/'pyridine_reference_replay.json',dict(status='PASS',
            source_report_sha256=sha(previous_root/'representatives.json'),
            source_data_sha256=sha(previous_root/'cluster_data.npz'),
            descriptors_identical=True,original_labels_and_representatives_identical=True))
    partitions=np.minimum(hb,3) if a.hb_classes_4 else hb
    target=(4,4) if a.hb_classes_4 else (5,7)
    threshold=float(estimate['threshold']);low=None;high=None;trace=[];result=None
    for attempt in range(24):
        candidate=cluster_phase_space(descriptor,partition_signatures=partitions,
            geometric_rms_threshold=threshold,config=policy)
        count=len(candidate.representative_frame_indices)
        trace.append(dict(threshold_angstrom=threshold,clusters=count))
        if target[0]<=count<=target[1]:result=candidate;break
        if count>target[1]:low=threshold
        else:high=threshold
        if low is not None and high is not None:threshold=(low+high)/2
        elif high is None:threshold*=np.sqrt(2.)
        else:threshold/=np.sqrt(2.)
    write_json(out/'threshold_search.json',dict(automatic_start=estimate,trace=trace,target_range=list(target)))
    if result is None:raise RuntimeError('The declared coarse-graining search did not reach the requested group count')
    labels=np.asarray(result.frame_labels);representatives=np.asarray(result.representative_frame_indices)
    replay=cluster_phase_space(descriptor,partition_signatures=partitions,geometric_rms_threshold=threshold,config=policy)
    np.testing.assert_array_equal(labels,replay.frame_labels)
    np.testing.assert_array_equal(representatives,replay.representative_frame_indices)
    if a.hb_classes_4:
        # Stable semantic order: C001=0, C002=1, C003=2, C004=>=3 HB.
        classes=np.array([int(partitions[int(r),0]) for r in representatives])
        np.testing.assert_array_equal(np.sort(classes),np.arange(4))
        labels=classes[labels]
        representatives=representatives[np.argsort(classes)]
        np.testing.assert_array_equal(labels,partitions[:,0])
    records=[];dest=out/'representatives';dest.mkdir()
    for index,representative in enumerate(representatives):
        members=np.flatnonzero(labels==index);center=descriptor[members].mean(axis=0)
        nearest=members[np.argmin(np.mean((descriptor[members]-center)**2,axis=1))]
        assert representative==nearest and len(np.unique(partitions[members],axis=0))==1
        row=frames[int(representative)];xyz=batches[row['replica']][row['local_index']]
        water=xyz[ncore:].reshape(-1,3,3)
        contact=solute_solvent_hydrogen_bond_membership(fixed,water[None],
            solute_acceptor_sites=(0,),solute_donor_pairs=()).molecule_membership[0]
        assert int(contact.sum())==int(hb[representative,0])
        tag=f'C{index+1:03d}';folder=dest/tag;folder.mkdir()
        write_xyz(folder/'full_environment.xyz',elements+['O','H','H']*len(water),xyz,
                  f'{tag}; sampled reference {row["id"]}')
        write_xyz(folder/'solute.xyz',elements,fixed,'Fixed PCS2 pyridine; common to all solvent frames')
        write_xyz(folder/'N_hbond_waters.xyz',['O','H','H']*int(contact.sum()),
                  water[contact].reshape(-1,3),'Waters donating hydrogen bonds to pyridine N; structural selection only')
        charges=np.tile(tip3p_fb_parameters().charges_e,len(water))
        np.savetxt(folder/'all_water_charges.pc',np.column_stack((charges,water.reshape(-1,3))),
                   header=str(len(charges)),comments='',fmt='%.12f')
        assert abs(charges.sum())<1e-10
        record=dict(id=tag,probability=len(members)/4000,member_count=len(members),
            representative_frame=row['id'],global_index=int(representative),**{k:row[k] for k in ('replica','local_index','global_step')},
            N_accepted_hbonds=int(hb[representative,0]),N_hbond_water_indices= np.flatnonzero(contact).tolist(),
            radial_3p5A_water_count=int(radial[representative]),water_count=len(water),
            population_by_replica=[sum(frames[int(j)]['replica']==r for j in members) for r in range(1,5)],
            source_trajectory_sha256=sources[row['replica']-1]['sha256'],
            electronic_partition='not selected',electronic_calculations_launched=False)
        if a.hb_classes_4:
            record.update(HB_class='>=3' if index==3 else str(index),
                member_N_HB_count_range=[int(hb[members].min()),int(hb[members].max())])
        write_json(folder/'reference.json',record);records.append(record)
    assert set(labels)==set(range(len(records))) and sum(x['member_count'] for x in records)==4000
    np.savez_compressed(out/'cluster_data.npz',descriptors=descriptor,frame_labels=labels,
        representative_indices=representatives,hydrogen_bond_counts=hb,
        hydrogen_bond_partition_signatures=partitions,
        radial_3p5A_water_counts=radial,frame_ids=np.array([f['id'] for f in frames]))
    write_json(out/'replica_populations.json',cluster_replica_convergence(
        SimpleNamespace(frame_labels=labels),[x['replica'] for x in frames]))
    with (out/'populations.csv').open('w',newline='') as stream:
        w=csv.writer(stream);w.writerow(['cluster','population','frames','replica','step','N_HB_waters']+(['HB_class'] if a.hb_classes_4 else []))
        for x in records:w.writerow([x['id'],x['probability'],x['member_count'],x['replica'],x['global_step'],x['N_accepted_hbonds']]+([x['HB_class']] if a.hb_classes_4 else []))
    for s in sources:assert sha(s['path'])==s['sha256']
    report=dict(status='PASS',frame_count=4000,groups=records,sources=sources,
        protocol_id='solution-anharmonic-ensemble-pmm.v1',stage='structural clustering before electronic partition selection',
        owner='matrix_cypher.solvent.cluster_phase_space',owner_sha256=sha(inspect.getsourcefile(cluster_phase_space)),
        policy=asdict(policy),threshold_angstrom=threshold,descriptor_dimension=66,
        HB_criterion=dict(acceptor='physical nitrogen atom 0',donors='water O-H',maximum_H_N_distance_angstrom=2.5,minimum_O_H_N_angle_degree=135),
        representative_rule='sampled frame nearest the arithmetic descriptor centroid; not a pairwise-distance medoid',
        physical_weights='member count / 4000; four equal-length production trajectories',
        quantum_region_selected=False,new_electronic_calculations=0,
        HB_partition_rule='0,1,2,>=3' if a.hb_classes_4 else 'exact nitrogen HB count',
        four_class_rule_user_authorized=bool(a.hb_classes_4),
        checks=dict(original_indole_protocol_replayed=True,clustering_replay_identical=True,
                    all_frames_assigned_once=True,hard_HB_partitions=True,real_sampled_references=True,
                    nearest_to_centroid_verified=True,unchanged_MD_sources=True))
    write_json(out/'representatives.json',report)
    write_json(out/'verification.json',dict(status='PASS',clusters=len(records),frames=4000,
        population_sum=sum(x['probability'] for x in records),**report['checks']))
    print(json.dumps(dict(status='PASS',clusters=len(records),groups=records),indent=2),flush=True)


if __name__=='__main__':main()

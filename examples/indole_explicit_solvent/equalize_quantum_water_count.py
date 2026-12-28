"""Give existing sampled representatives a common complete-water quantum region."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matrix_zaff.tip3p_fb import tip3p_fb_parameters
from prepare_cluster_representatives import xyz_file


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    root=args.directory.resolve()
    data=json.loads((root/'representatives.json').read_text())
    groups=data['groups']
    count=max(g['qm_water_count'] for g in groups)
    checks=[]
    for group in groups:
        folder=root/'representatives'/group['id']
        rows=[line.split() for line in (folder/'full_environment.xyz').read_text().splitlines()[2:]]
        elements=[row[0] for row in rows]
        x=np.array([[float(v) for v in row[1:4]] for row in rows])
        fixed=x[:16];water=x[16:].reshape(-1,3,3)
        heavy=[i for i,e in enumerate(elements[:16]) if e!='H']
        distance=np.linalg.norm(water[:,0,None,:]-fixed[None,heavy,:],axis=2).min(axis=1)
        selected=np.sort(np.argsort(distance,kind='stable')[:count])
        outer=np.setdiff1d(np.arange(len(water)),selected)
        assert set(group['qm_water_indices_zero_based'])<=set(selected)
        assert set(np.flatnonzero(distance<=3.5))<=set(selected)
        atom_map=list(range(16))+[16+3*int(w)+site for w in selected for site in range(3)]
        xyz_file(folder/'qm_region.xyz',[elements[i] for i in atom_map],x[atom_map],f"{group['id']}; indole plus {count} nearest complete waters")
        charges=np.tile(tip3p_fb_parameters().charges_e,len(outer))
        coords=water[outer].reshape(-1,3)
        with (folder/'outer_charges.pc').open('w') as stream:
            stream.write(f'{len(charges)}\n')
            for q,c in zip(charges,coords,strict=True):
                stream.write(f'{q:.14f} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}\n')
        if 'member_qm_water_count_range' in group:
            group['member_radial_3p5A_water_count_range']=group.pop('member_qm_water_count_range')
        group.update(qm_water_count=count,qm_water_indices_zero_based=selected.tolist(),
                     qm_atom_indices_in_full_frame_zero_based=atom_map,outer_water_indices_zero_based=outer.tolist())
        group['boundary'].update(quantum_shell_rule=f'{count} nearest whole waters ranked by oxygen distance to indole heavy atoms',quantum_water_count=count)
        group['files']={k:str(folder/name) for k,name in [('full','full_environment.xyz'),('qm','qm_region.xyz'),('charges','outer_charges.pc')]}
        (folder/'reference.json').write_text(json.dumps(group,indent=2)+'\n')
        # Read back exports independently of their in-memory construction.
        qm=np.loadtxt(folder/'qm_region.xyz',skiprows=2,usecols=(1,2,3))
        pc=np.loadtxt(folder/'outer_charges.pc',skiprows=1)
        np.testing.assert_allclose(qm,x[atom_map],rtol=0,atol=1e-11)
        np.testing.assert_allclose(pc[:,1:],coords,rtol=0,atol=1e-11)
        np.testing.assert_allclose(pc[:,0].reshape(-1,3),np.broadcast_to(tip3p_fb_parameters().charges_e,(len(outer),3)),rtol=0,atol=1e-13)
        assert len(qm)==16+3*count and abs(pc[:,0].sum())<1e-10
        assert not set(selected)&set(outer) and len(selected)+len(outer)==len(water)
        checks.append(dict(cluster=group['id'],QM_waters=count,QM_atoms=len(qm),outer_waters=len(outer),furthest_QM_oxygen_distance_angstrom=float(distance[selected].max())))
    archive=root/'cluster_data.npz'
    if archive.exists():
        with np.load(archive,allow_pickle=False) as stored:
            arrays={key:stored[key].copy() for key in stored.files}
        if 'quantum_water_counts' in arrays:
            arrays['radial_3p5A_water_counts']=arrays.pop('quantum_water_counts')
        for key in list(arrays):
            if key.startswith('qm_membership_replica_'):
                arrays[key.replace('qm_membership_','radial_3p5A_membership_')]=arrays.pop(key)
        arrays['common_QM_water_count']=np.array(count)
        np.savez_compressed(archive,**arrays)
    data['scientific_checks'].update(equal_QM_water_counts=True,all_original_first_shell_waters_retained=True)
    (root/'representatives.json').write_text(json.dumps(data,indent=2)+'\n')
    handoff=json.loads((root/'solvent_shift_handoff.json').read_text())
    handoff['environment'].update(quantum_shell_rule=groups[0]['boundary']['quantum_shell_rule'],quantum_water_count=count)
    (root/'solvent_shift_handoff.json').write_text(json.dumps(handoff,indent=2)+'\n')
    with (root/'populations.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['cluster','population','frames','replica','global_step','QM_waters','NH_hbonds'])
        for g in groups:writer.writerow([g['id'],g['probability'],g['member_count'],g['replica'],g['global_step'],count,g['NH_donated_hbonds']])
    verification=json.loads((root/'verification.json').read_text())
    verification.update(equal_QM_water_counts=True,QM_waters_per_cluster=count,all_original_first_shell_waters_retained=True,export_checks=checks)
    (root/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',quantum_water_count=count,clusters=len(groups))))


if __name__=='__main__':main()

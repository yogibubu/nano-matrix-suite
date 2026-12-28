"""Matched all-water fixed-charge controls of sampled QM15 representatives."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from matrix_zaff.tip3p_fb import tip3p_fb_parameters


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    data=copy.deepcopy(json.loads((source/'representatives.json').read_text()))
    for name in ['vacuum_indole.xyz','matched_jun_basis.json']:shutil.copy2(source/name,out/name)
    checks=[]
    for group in data['groups']:
        tag=group['id'];original=source/'representatives'/tag;folder=out/'representatives'/tag;folder.mkdir(parents=True)
        shutil.copy2(original/'full_environment.xyz',folder/'full_environment.xyz')
        rows=(folder/'full_environment.xyz').read_text().splitlines();natoms=int(rows[0]);nw=(natoms-16)//3
        assert natoms==16+3*nw
        xyz=np.array([[float(v) for v in row.split()[1:4]] for row in rows[2:]])
        (folder/'qm_region.xyz').write_text('16\n'+tag+'; isolated indole QM in complete sampled TIP3P-FB charge bath\n'+'\n'.join(rows[2:18])+'\n')
        charges=np.tile(tip3p_fb_parameters().charges_e,nw)
        with (folder/'outer_charges.pc').open('w') as stream:
            stream.write(f'{len(charges)}\n')
            for q,x in zip(charges,xyz[16:],strict=True):stream.write(f'{q:.14f} {x[0]:.12f} {x[1]:.12f} {x[2]:.12f}\n')
        group.update(qm_water_count=0,qm_water_indices_zero_based=[],qm_atom_indices_in_full_frame_zero_based=list(range(16)),outer_water_indices_zero_based=list(range(nw)))
        group['boundary'].update(first_shell_quantum=False,quantum_water_count=0,quantum_shell_rule='No quantum waters; all sampled waters retain native fixed TIP3P-FB charges')
        group['files']=dict(full=str(folder/'full_environment.xyz'),qm=str(folder/'qm_region.xyz'),charges=str(folder/'outer_charges.pc'))
        (folder/'reference.json').write_text(json.dumps(group,indent=2)+'\n')
        exported=np.loadtxt(folder/'outer_charges.pc',skiprows=1)
        np.testing.assert_allclose(exported[:,1:],xyz[16:],rtol=0,atol=1e-11)
        np.testing.assert_allclose(exported[:,0],charges,rtol=0,atol=1e-13)
        assert abs(charges.sum())<1e-10
        checks.append(dict(cluster=tag,waters=nw,QM_waters=0,QM_atoms=16,charges=len(charges),population=group['probability']))
    data['environment_control']='All sampled waters as unchanged fixed TIP3P-FB charges; no induced dipoles and no continuum'
    data['source_QM15_representatives_sha256']=hashlib.sha256((source/'representatives.json').read_bytes()).hexdigest()
    data['scientific_checks'].update(all_original_configurations_and_populations_retained=True,equal_QM_water_counts=True)
    (out/'representatives.json').write_text(json.dumps(data,indent=2)+'\n')
    result=dict(status='PASS',scope='Matched all-water fixed-charge control; no new sampling or electronic calculations',clusters=checks,population_sum=sum(g['probability'] for g in data['groups']))
    (out/'preparation_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

"""Reuse a saved native LAM basis and inspect lowest exchange-sector branches.

Recontracts rotation only: the completed J=0 nuclear calculation is reused.
Native approximate Ka/Kc labels are reported, but do not select a different
rovibrational state at a label crossing. This does not assign spin species.
"""
import argparse
from dataclasses import asdict
import hashlib,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('surface','states','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_rovib.lam_rotation import read_lam_rotation_surface,LAMBasis,solve_lam_rotation
    surface=read_lam_rotation_surface(a.surface);z=np.load(a.states)
    sectors=tuple(map(int,z['symmetry_sectors']));counts={};sector_indices=[]
    for sector in sectors:
        sector_indices.append(counts.get(sector,0));counts[sector]=counts.get(sector,0)+1
    basis=LAMBasis(z['energies_MHz'],z['vectors'],(),None,'saved_basis',sectors,tuple(sector_indices))
    result=solve_lam_rotation(surface,j_values=range(6),lam_state_count=len(basis.energies_MHz),
        lam_basis=basis,primitive_basis='fourier',workers=1)
    chosen={};rows=[]
    for J,block in result.blocks.items():
        for sector in sorted(set(basis.symmetry_sectors)):
            candidates=[l for l in block.levels if l.symmetry_sector==sector]
            if not candidates:raise ValueError('Missing exchange sector')
            chosen[J,sector]=min(candidates,key=lambda l:l.energy_MHz)
            rows.append(asdict(chosen[J,sector]))
    sectors=sorted(set(basis.symmetry_sectors));transitions=[]
    if len(sectors)!=2:raise ValueError('Two exchange sectors required for doublet comparison')
    for J in range(1,6):
        nu=[chosen[J,s].energy_MHz-chosen[J-1,s].energy_MHz for s in sectors]
        transitions.append(dict(J_upper=J,sector_frequencies_MHz=nu,sector_difference_MHz=nu[0]-nu[1],
            minimum_parent_purity=min(chosen[J,s].parent_purity for s in sectors),
            native_labels=[[chosen[J,s].Ka,chosen[J,s].Kc] for s in sectors]))
    a.output.mkdir(parents=True,exist_ok=True)
    report=dict(new_QM=0,reused_zero_J_basis=True,diagnostic_only=True,final_DeltaVib_ready=False,
        selection='Lowest energy at each J within each exchange sector; native Ka/Kc labels do not select states',
        selected_levels=rows,transitions=transitions,
        source_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in [('surface',a.surface),('states',a.states),('driver',Path(__file__))]})
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'all_levels.json').write_text(json.dumps([asdict(l) for block in result.blocks.values() for l in block.levels],indent=2)+'\n')
    print(json.dumps(transitions),flush=True)


if __name__=='__main__':main()

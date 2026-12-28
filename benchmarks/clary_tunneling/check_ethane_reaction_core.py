"""Second-molecule finite-domain control, not recomputed complete ethane rates.

The existing 210 SAM anchors and followed LAM ground state are held fixed.
Its energy asymmetry is explicitly that of the archived finite leads, not
claimed to be a new separated-product thermochemical determination.
"""
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore,PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
import compute_reference_lam_rates as existing
from qualify_hch4_switch import thermal_flux


def run():
    source=Path('ethane');meta=json.loads((source/'path_fields/fields.json').read_text())
    root=Path('ethane_root');target=root/Path(meta['nodes'][0]['file']).parent
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to((source/'path_fields').resolve(),target_is_directory=True)
    existing.ROOT=root;existing.T=np.array([200.,250.,300.])
    packet=np.load(source/'frozen_WL_measure.npz');states=packet['states'];measure=packet['weights'].mean(axis=0)
    p,values,summary=existing.source_path('H_C2H6',states,fields_directory=source/'path_fields')
    prep=json.loads((source/'reference_preparation.json').read_text())
    lam0=prep['TS_torsion']['ground_energy_cm'];base_values=values+lam0
    old=np.load(source/'wagner_request.npz')
    if max(np.max(abs(base_values[0]-old['left'])),np.max(abs(base_values[-1]-old['right'])))>1e-6:
        raise ValueError('ethane reconstructed path does not match archived finite leads')
    levels=np.load(source/'path_levels_b121_g4096.npz')['levels_cm'];center=np.argmin(abs(p.arc_bohr_sqrt_amu))
    values+=levels[:,0,None];delta=levels[center,0]-lam0
    p=replace(p,adiabatic_potential_cm=values[:,0],allow_endpoint_maximum=True)
    x=constant_mass_coordinate(p);R0=float(old['R0']);reaction_energy=float(values[-1,0]-values[0,0])
    nodes,weights=np.polynomial.legendre.leggauss(256);nodes,weights=(nodes+1)/2,weights/2
    beta=existing.HC_OVER_KB_CM_K/existing.T;flux=np.zeros((3,len(beta)))
    for j in range(len(states)):
        abc=[float(old[key][j]) for key in ['A','B','C']];abc[0]+=delta
        c=ReactionAsymmetricCore(*abc,reaction_energy_cm=reaction_energy)
        path=replace(p,adiabatic_potential_cm=values[:,j])
        cores=[ActionEquivalentEckartCore(*abc),c,PathLengthShearedCore.from_reaction_path(c,path)]
        for k,core in enumerate(cores):
            m=SwitchedPathContinuation(path,core)
            edges=np.unique(np.r_[x,0.,-np.array(m.windows[0]),m.windows[1]])
            grid=np.unique(np.r_[edges[-1],(edges[:-1,None]+np.diff(edges)[:,None]*np.arange(8)/8).ravel()])
            flux[k]+=measure[j]*thermal_flux(grid,m.potential(grid),nodes,weights,beta,R0,np.sqrt(2/kinetic_scale_cm()))
    result=dict(temperatures_K=existing.T.tolist(),methods=['archived_symmetric','reaction_energy','equal_energy_IRC'],
                finite_flux=flux.tolist(),relative_to_baseline=(flux/flux[0]).tolist(),finite_lead_reaction_energy_cm=reaction_energy,
                SAM_states=len(states),LAM='followed ground state only',
                scope='Finite-domain second-molecule diagnostic; no all-occupation completion or excited LAM sum, no absolute rates',new_source_calls=0)
    Path('results/ethane_core_control.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':run()

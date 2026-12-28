"""Molecular GA/MC/rigid-MD reuse on one frozen capture potential.

Exploration is never substituted for normalized flux integration. Rigid bodies
and their atom order come from the existing ORACLE/SMITH surface binding.
"""
import argparse,json
from pathlib import Path
import numpy as np
from qualify_rigid_water import verify_host,save


def run(a):
    host=verify_host()
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces,run_exploration
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from qualify_oh_ch3oh_stationary import MASS
    from matrix_mifune.rigid import RigidBodyState,RigidBodyVelocityVerlet
    from matrix_mifune.cartesian import AnalyticEvaluation,AMU_TO_ELECTRON_MASS
    f=json.loads(a.fit.read_text());model=InterfragmentInversePower(tuple(map(tuple,f['pairs'])),tuple(f['pair_groups']),
        f['coefficients_hartree'],powers=tuple(f['powers']),provenance=f['source_id'])
    binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(a.coordinates),
        read_gic_definition_from_xyzin(a.coordinates),MASS,[5.5])
    engine=binding.engine(model,potential_id=model.potential_id,rotationally_invariant=True)
    def realize(values):
        center,rotation,_,_=engine.surface_geometry(binding.surfaces[0],0,np.asarray(values)[None])
        return np.concatenate((engine.a.coordinates_angstrom,
            engine.b.coordinates_angstrom@rotation[0].T+center[0]))
    def original_energy(batch):return model(binding.original_atom_order(batch))
    a.output.mkdir(parents=True,exist_ok=True)
    exploration={}
    for strategy,cycles in [('ga',4),('mc',32)]:
        config=dict(strategy=strategy,bounds=[[0.,.999999]]*5,seed=741,population_size=32,
            generations=4,walkers=4,steps=32,temperature_kelvin=300.)
        result=run_exploration(config,[.5]*5,realize,original_energy,cycles=cycles,
            checkpoint_path=a.output/(strategy+'.json'),potential_id=model.potential_id,coordinate_id=binding.coordinate_id)
        exploration[strategy]=dict(points=len(result['records']),minimum_energy_hartree=min(x['energy_hartree']for x in result['records']))
    order=np.array(binding.fragment_atoms[0]+binding.fragment_atoms[1])-1
    class Evaluator:
        def energy_gradient(self,coordinates_bohr):
            original=binding.original_atom_order((np.asarray(coordinates_bohr)*.529177210903)[None])[0]
            energy,gradient,_=model.cartesian_jet(original)
            return AnalyticEvaluation(energy,gradient.reshape(-1,3)[order])
    xyz=realize([.3,.3,.5,.5,.5])/.529177210903
    size=len(engine.a.masses_amu)
    state=RigidBodyState.from_body_geometries((xyz[:size],xyz[size:]),
        (engine.a.masses_amu*AMU_TO_ELECTRON_MASS,engine.b.masses_amu*AMU_TO_ELECTRON_MASS))
    energies=[];integrator=RigidBodyVelocityVerlet.from_femtoseconds(.25)
    for step in range(200):
        state,diagnostic=integrator.step(state,Evaluator());energies.append(diagnostic.total_energy_hartree)
        if step==99:
            save(a.output/'MD_checkpoint.json',state.state_dict())
            state=RigidBodyState.from_state_dict(json.loads((a.output/'MD_checkpoint.json').read_text()))
    deviation=(max(energies)-min(energies))*219474.6313705
    report=dict(host=host,coordinate_id=binding.coordinate_id,potential_id=model.potential_id,
        exploration=exploration,rigid_MD=dict(steps=200,time_step_fs=.25,maximum_energy_drift_cm=deviation,
            restart_at_step=100,maximum_intramolecular_constraint_error_bohr=diagnostic.maximum_constraint_error_bohr),
        qualified=deviation<.01,new_electronic_jobs=0,source_surface_evaluations=0,
        scope='exploration, analytic-force propagation and restart; not a recrossing or transmission coefficient')
    save(a.output/'summary.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','coordinates','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())

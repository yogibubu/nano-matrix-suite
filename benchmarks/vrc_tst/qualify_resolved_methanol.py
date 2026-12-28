"""Molecular E,total-J capture on the independently qualified analytic field."""
import argparse,json
from pathlib import Path
import numpy as np
from qualify_rigid_water import verify_host,save


def run(a):
    host=verify_host()
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_resolved import variational_resolved_flux,thermal_resolved_rate
    from qualify_oh_ch3oh_stationary import MASS
    f=json.loads(a.fit.read_text());m=InterfragmentInversePower(tuple(map(tuple,f['pairs'])),
        tuple(f['pair_groups']),f['coefficients_hartree'],powers=tuple(f['powers']),provenance=f['source_id'])
    radii=[2.5,3.,3.5,4.,4.5,5.,5.5,6.,7.,8.,10.,12.,16.,24.]
    binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(a.coordinates),
        read_gic_definition_from_xyzin(a.coordinates),MASS,radii)
    engine=binding.engine(m,potential_id=m.potential_id,rotationally_invariant=True,batch_size=2048)
    energy=np.arange(0.,12000.+a.step,a.step);j=np.arange(a.jmax+1)
    a.output.mkdir(parents=True,exist_ok=True)
    result=variational_resolved_flux(engine,binding.surfaces,energy,j,reference='OH+CH3OH:rigid-separation-zero',
        seed=19636,power=a.power,replicates=4,shell_order=3,include_separated_asymptote=True)
    temperature=[200.,300.,500.];rates=thermal_resolved_rate(result,*binding.fragments,temperature)
    np.savez_compressed(a.output/'resolved_flux.npz',energy_cm=energy,j=j,crp=result.crp,
        standard_error=result.standard_error,selected=np.array(result.provenance['selected_surface_indices']))
    report=dict(host=host,temperatures_K=temperature,rates_cm3_molecule_s=rates.tolist(),
        provenance=result.provenance,energy_step_cm=a.step,Jmax=a.jmax,
        new_electronic_jobs=0,source_surface_evaluations=0,fit_rate_target=False,
        scope='semiclassical total mechanical angular momentum; rigid-fragment entrance capture')
    save(a.output/'summary.json',report);print(json.dumps({k:v for k,v in report.items()if k!='provenance'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','coordinates','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--power',type=int,default=10);p.add_argument('--step',type=float,default=20.)
    p.add_argument('--jmax',type=int,default=120)
    run(p.parse_args())

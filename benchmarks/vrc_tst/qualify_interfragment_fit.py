"""Independent molecular flux qualification of a frozen interfragment fit.

No reference rate is a fitting target. Reuses ORACLE/SMITH records and the
resident VRC integrator. Source observations are evaluated only on the host.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from qualify_rigid_water import verify_host, save


def run(a):
    host=verify_host()
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from qualify_oh_ch3oh_stationary import Surface, MASS
    from dataclasses import asdict
    f=json.loads(a.fit.read_text())
    model=InterfragmentInversePower(tuple(map(tuple,f['pairs'])),tuple(f['pair_groups']),
        f['coefficients_hartree'],powers=tuple(f['powers']),
        reference_distance_angstrom=f['reference_distance_angstrom'],provenance=f['source_id'])
    binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(a.coordinates),
        read_gic_definition_from_xyzin(a.coordinates),MASS,[4.,4.5,5.,5.5,6.,7.,8.])
    source=Surface(a.source/'runtime/energy.dylib')
    far=np.array(json.loads((a.source/'input/RC.json').read_text())['xyz_A']);far[6:]+=[0,0,300]
    zero=source(far)
    evaluators={'source':lambda batch:np.array([source(x)-zero for x in batch]),'fit':model}
    a.output.mkdir(parents=True,exist_ok=True)
    results={}
    for label,evaluator in evaluators.items():
        engine=binding.engine(evaluator,potential_id=(f['source_id'] if label=='source' else model.potential_id)+':independent-'+label,
            rotationally_invariant=True,cache_directory=a.output/('cache_'+label),batch_size=2048)
        rows=[]
        for surface in binding.surfaces:
            result=engine.estimate(surface,[200.,300.,500.],seed=20261106,
                min_power=11,max_power=14,replicates=8,relative_tolerance=.01)
            rows.append(asdict(result))
            print(label,surface[0].radius_angstrom,result.rates_cm3_molecule_s,flush=True)
            save(a.output/(label+'.json'),rows)
        results[label]=rows
    reference=np.array([r['rates_cm3_molecule_s'] for r in results['source']]);pred=np.array([r['rates_cm3_molecule_s'] for r in results['fit']])
    indices=np.argmin(reference,axis=0);fitindices=np.argmin(pred,axis=0);columns=np.arange(reference.shape[1])
    relative=pred[fitindices,columns]/reference[indices,columns]-1
    report=dict(host=host,temperatures_K=[200.,300.,500.],radii_angstrom=[s[0].radius_angstrom for s in binding.surfaces],
        reference_minimum_indices=indices.tolist(),fit_minimum_indices=fitindices.tolist(),
        reference_rates=reference[indices,columns].tolist(),fit_rates=pred[fitindices,columns].tolist(),
        relative_difference=relative.tolist(),qualified_for_capture_flux=bool(np.max(abs(relative))<.02
            and all(results[label][i]['converged'] for label,ii in [('source',indices),('fit',fitindices)] for i in set(ii))),
        quadrature_converged_at_minima=all(results[label][i]['converged'] for label,ii in [('source',indices),('fit',fitindices)] for i in set(ii)),
        rate_tolerance_relative=.02,source_calls=source.calls,new_electronic_jobs=0,
        fitting_rates=False,fit_source=f['source_id'],scope='rigid-fragment canonical entrance flux, 200-500 K; not electronic accuracy or reactive branching')
    save(a.output/'summary.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','coordinates','source','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())

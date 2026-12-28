"""Resume the two exactly identified native physical fits, 500 nfev each."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run_case(name, frozen, output,*,source_override=None,warm_start_directory=None):
    host = host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.virtual_sites import mapped_site_jacobian
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_fit import PairFitParameterization,fit_pair_observations
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    source=(Path(source_override) if source_override is not None else
        Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans')
    old=Path('/Users/vincenzobarone/CodexRuns/bane-pivot-exppe-20261211')/name/'demonstrated_procedure'
    target=output/name;target.mkdir(parents=True,exist_ok=True)
    if (target/'result.json').exists():
        print(json.dumps(dict(case=name,completed_result_reused=True)),flush=True);return
    frozen_field=PairResidualInteraction.from_dict(json.loads((frozen/name/'selected_parent_field.json').read_text()))
    physical=frozen_field.pair.parent.pair.parent.pair
    matches=[p for p in old.glob('physical[01]_field.json') if json.loads(p.read_text())==physical.to_dict()]
    if len(matches)!=1:raise ValueError('exactly one original physical fit must match the frozen mean')
    original=matches[0];report_path=original.with_name(original.name.replace('_field',''))
    saved=json.loads(report_path.read_text())
    checkpoint_path=original.with_name(original.name.replace('_field.json','_checkpoint.json'))
    initial=np.asarray(json.loads(checkpoint_path.read_text())['parameters'],float)
    c=json.loads((source/'construction.json').read_text())
    case=json.loads((source.parent.parent/(name+'.json')).read_text())
    groups=[np.array(g)-1 for g in c['fragment_atoms']]
    oracle=read_oracle_sonic_contract(source/'complex.xyzin');smith=read_gic_definition_from_xyzin(source/'complex.xyzin')
    seed,old_parameters,_,_=automatic_pair_seed(c['atoms'],np.array(smith.reference_coordinates_angstrom),
        groups,oracle.primary_topology,c['electronic_pivot_seeds'],[f['charge'] for f in case['fragments']],
        radial_centers='atoms-and-electronic-pivots',radial_form='exppe')
    origins=np.eye(len(seed.model.atoms))
    for i,recipe in enumerate(seed.recipes):
        origins[len(seed.atoms)+i]=np.eye(len(seed.model.atoms))[int(recipe['origin'])]
    parameters=PairFitParameterization(seed.model,old_parameters.charge_groups,
        independent_groups=True,pivot_origin_weights=origins)
    replay=MappedExpPEGaussianModel(seed.atoms,seed.recipes,parameters.build(np.array(saved['parameters'])))
    if replay.to_dict()!=physical.to_dict():raise ValueError('native parameter reconstruction changed the physical field')
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    train=np.setdiff1d(np.arange(len(data['xyz'])),data['held'])
    ids=data['ids'][train].tolist()
    design=None
    if saved['training_ids']!=ids:
        design_path=source/'construction_split.json'
        if source_override is None or not design_path.exists():raise ValueError('unapproved observation-role change')
        design=json.loads(design_path.read_text())
        if set(ids)!=set(saved['training_ids'])|set(design['promoted_to_training_ids']):
            raise ValueError('training-role change differs from the declared geometric split')
    if warm_start_directory is not None:
        warm_start_directory=Path(warm_start_directory)
        initial=np.asarray(json.loads((warm_start_directory/'result.json').read_text())['parameters'],float)
        warm=MappedExpPEGaussianModel(seed.atoms,seed.recipes,parameters.build(initial))
        if warm.to_dict()!=json.loads((warm_start_directory/'physical_field.json').read_text()):
            raise ValueError('warm-start field does not match the native parameterization')
    augmented,jac=mapped_site_jacobian(data['xyz'][train],seed.recipes)
    frames=np.einsum('nka,nva->nkv',data['frames'][train],jac)
    y=np.column_stack((data['energies'][train,0],data['derivatives'][train,0]))
    request=dict(host=host,authorization='User approved 500 additional native physical-fit evaluations per system',
        observations_sha256=sha256_file(datafile),old_field_sha256=sha256_file(original),
        old_report_sha256=sha256_file(report_path),old_checkpoint_sha256=sha256_file(checkpoint_path),
        driver_sha256=sha256_file(__file__),additional_max_nfev=500,
        parameter_count=len(initial),original_parameterization_reproduced_exactly=True,
        prior_origin=parameters.initial.tolist(),lower=parameters.lower.tolist(),upper=parameters.upper.tolist(),
        original_objective=saved['objective'],original_optimality=saved['optimality'],
        controls_used=False,new_qm_points=0)
    if design is not None:
        request.update(authorization='User requested more existing points for construction and fewer posterior controls',
            construction_split=design,new_design_max_nfev=500)
    if warm_start_directory is not None:
        request.update(warm_start_report_sha256=sha256_file(warm_start_directory/'result.json'),
            warm_start_field_sha256=sha256_file(warm_start_directory/'physical_field.json'))
    manifest=target/'request.json'
    if manifest.exists():raise ValueError('a physical continuation was already started; inspect its live process and checkpoint before resuming')
    atomic_json_write(manifest,request,allow_nan=False)
    atomic_json_write(target/'initial_checkpoint.json',dict(parameters=initial.tolist()),allow_nan=False)
    checkpoint=target/'checkpoint.json'
    def save(vector,info):
        atomic_json_write(checkpoint,dict(parameters=vector.tolist(),**info),allow_nan=False)
    print(json.dumps(dict(case=name,stage='resume',parameter_count=len(initial),old_objective=saved['objective'])),flush=True)
    model,vector,report=fit_pair_observations(parameters,augmented,frames,y,
        source_ids=ids,source_roles=['qm_training']*len(train),initial=initial,max_nfev=500,
        prior_weight=1e-4,energy_tolerance=1e-4,gradient_tolerance=1e-4,checkpoint=save)
    mapped=MappedExpPEGaussianModel(seed.atoms,seed.recipes,model)
    atomic_json_write(target/'physical_field.json',mapped.to_dict(),allow_nan=False)
    report.update(parameters=vector.tolist(),additional_budget=500,original_parameterization_reproduced_exactly=True)
    atomic_json_write(target/'result.json',report,allow_nan=False)
    print(json.dumps(dict(case=name,stage='completed',objective=report['objective'],
        nfev=report['nfev'],optimizer_converged=report['optimizer_converged'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('frozen',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name:run_case(name,a.frozen.resolve(),a.output.resolve()),('h2s_oh','syn_vinyl_alcohol_cn')))
